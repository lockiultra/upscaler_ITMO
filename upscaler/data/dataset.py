from __future__ import annotations
import os
import hashlib
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import math
import random

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from dataclasses import astuple
from functools import lru_cache

from upscaler.data.align import BACKBONE_ATOMS
from upscaler.data.preparation import ATOM_NAME_MAP, PairStats, prepare_pair, input_chains
from upscaler.data.seq_align import read_chains
from upscaler.model.encoders import ATOM_TYPE_MAP, RESIDUE_TYPE_MAP

PREFILTER_VERSION = 3
logger = logging.getLogger(__name__)


BATCH_SIZE = 4
PAD_TOKEN = 0


def _get_residue_data(coords, atom_names, res_names, res_seqs,
                      chain_ids=None, icodes=None):
    """Группирует атомы по остаткам.

    Возвращает также массив ``res_chain`` (int per residue) — индекс цепи
    остатка. Это нужно loss-функциям, чтобы не считать переход между
    цепями за пептидную связь.
    """
    n = len(atom_names)
    if chain_ids is None:
        chain_ids = [""] * n
    if icodes is None:
        icodes = [""] * n

    residues: dict[int, dict] = {}
    last_res_key = None
    for i in range(n):
        res_key = (chain_ids[i], res_names[i], res_seqs[i], icodes[i])
        if res_key != last_res_key:
            res_id = len(residues)
            residues[res_id] = {'atoms': {}, 'indices': [], 'chain': chain_ids[i]}
            last_res_key = res_key
        residues[res_id]['atoms'][atom_names[i]] = coords[i]
        residues[res_id]['indices'].append(i)

    bb_coords_list = []
    res_chain_list: list[int] = []
    res_map = torch.full((len(coords),), -1, dtype=torch.long)
    atom_mask = torch.zeros(len(coords), dtype=torch.bool)

    # Маппинг chain_id -> int (стабильный внутри одной структуры)
    chain_to_idx: dict[str, int] = {}

    new_res_idx = 0
    for res_id in sorted(residues.keys()):
        res = residues[res_id]
        if BACKBONE_ATOMS <= res['atoms'].keys():
            n_coord = res['atoms']['N']
            ca_coord = res['atoms']['CA']
            c_coord = res['atoms']['C']
            bb_coords_list.append(np.stack([n_coord, ca_coord, c_coord]))

            chain_id = res['chain']
            if chain_id not in chain_to_idx:
                chain_to_idx[chain_id] = len(chain_to_idx)
            res_chain_list.append(chain_to_idx[chain_id])

            for atom_original_index in res['indices']:
                res_map[atom_original_index] = new_res_idx
                atom_mask[atom_original_index] = True
            new_res_idx += 1

    if not bb_coords_list:
        return None, None, None, None

    final_bb_coords = torch.from_numpy(np.stack(bb_coords_list, axis=0)).float()
    res_chain = torch.tensor(res_chain_list, dtype=torch.long)
    return final_bb_coords, res_map, atom_mask, res_chain


class ProteinUpscalingDataset(Dataset):
    def __init__(
        self,
        csv_file: str | os.PathLike,
        data_folder: str | os.PathLike,
        resolution_good: float = 2.0,
        resolution_bad: float = 3.5,
        prefilter_cache: str | None = None,
        max_atoms: int | None = 3000,
        coverage_min: float = 0.6,
        rmsd_max: float = 15.0,
        seq_identity_min: float = 0.8,
        max_residues: int | None = 384,
        resolution_bad_max: float = 6.0,
        chain_mode: bool = False,
    ) -> None:
        self.data_folder = Path(data_folder)
        self.chain_mode = chain_mode
        self.atom_type_map = ATOM_TYPE_MAP
        self.residue_type_map = RESIDUE_TYPE_MAP
        self.atom_name_map = ATOM_NAME_MAP
        self.max_residues = max_residues
        self.resolution_bad_max = resolution_bad_max
        df = pd.read_csv(csv_file, dtype={'pdb': str, 'uniprot_id': str})
        df['uniprot_id'] = df.uniprot_id.str.strip().str.upper()
        df = df[df.uniprot_id.notna() & (df.uniprot_id != '')]
        if (df.groupby(df.pdb.str.upper()).uniprot_id.nunique() > 1).any():
            raise ValueError('PDB assigned to multiple UniProt groups')
        self.split_uids = sorted(df.uniprot_id.unique())
        grouped = df.groupby('uniprot_id')
        self.candidates = self._create_pairs(grouped, resolution_good, resolution_bad)
        self.all_pairs = []

        self.prefilter_cache = Path(prefilter_cache) if prefilter_cache else None
        self.max_atoms = max_atoms
        self.coverage_min = coverage_min
        self.rmsd_max = rmsd_max
        self.seq_identity_min = seq_identity_min

        self.good_pair_indices: list[int] = []
        self.stats: dict[int, PairStats] = {}
        self._lengths_by_idx: dict[int, int] = {}
        self._rmsd_by_idx: dict[int, float] = {}
        self._coverage_by_idx: dict[int, float] = {}

        self.good_pair_indices = self._load_or_create_good_indices()
        logger.info(
            f"Dataset initialized with {len(self.good_pair_indices)} good pairs "
            f"from {len(self.candidates)} candidate PDB pairs "
            f"(coverage>={self.coverage_min}, rmsd<={self.rmsd_max}, "
            f"max_atoms={self.max_atoms})."
        )

    @staticmethod
    def _build_map(items: list[str]) -> dict[str, int]:
        return {'PAD': PAD_TOKEN, **{k: idx + 1 for idx, k in enumerate(items)}}

    def _create_pairs(
        self,
        grouped,
        resolution_good: float,
        resolution_bad: float,
    ) -> list[tuple[pd.Series, pd.Series]]:
        """Cartesian product good × bad внутри каждого uniprot_id.

        Порядок пар стабильный (по uniprot_id, затем по good_pdb/bad_pdb)
        вместо сортировки по resolution — иначе любой "первые N" split даёт
        систематический distribution shift.
        """
        pairs: list[tuple[pd.Series, pd.Series]] = []
        for _, group in grouped:
            good = group[group['resolution'] < resolution_good]
            bad = group[(group.resolution > resolution_bad) & (group.resolution <= self.resolution_bad_max)]
            pairs.extend((g, b) for _, g in good.iterrows() for _, b in bad.iterrows())
        return pairs

    def uniprot_id_for_pair(self, dataset_index: int) -> str | None:
        """Возвращает uniprot_id пары по dataset-индексу (после prefilter)."""
        actual_idx = self.good_pair_indices[dataset_index]
        good_row, bad_row = self.all_pairs[actual_idx]
        for row in (good_row, bad_row):
            uid = row.get('uniprot_id', None)
            if uid is not None and not pd.isna(uid) and str(uid).strip():
                return str(uid).strip()
        return None

    def _find_structure_file(self, pdb_id: str) -> Path:
        possible_suffixes = ['.pdb', '.cif', '.mmcif']
        for suffix in possible_suffixes:
            path = self.data_folder / f"{pdb_id}{suffix}"
            if path.exists():
                return path
        tried_paths = [str(self.data_folder / f"{pdb_id}{s}") for s in possible_suffixes]
        raise FileNotFoundError(f"Structure file for {pdb_id} not found. Tried: {tried_paths}")

    def _prepare(self, idx):
        good, bad = self.all_pairs[idx]
        return prepare_pair(self._find_structure_file(bad.pdb), self._find_structure_file(good.pdb),
                            self.seq_identity_min, chain_id=self.stats[idx].input_chain)

    def _pair_stats(self, idx, reader):
        good, bad = self.candidates[idx]
        try:
            low = self._find_structure_file(bad.pdb)
            high = self._find_structure_file(good.pdb)
            choices = input_chains(reader(low)) if self.chain_mode else [None]
            for chain in choices:
                try:
                    yield prepare_pair(low, high, self.seq_identity_min, reader=reader,
                                       stats_only=True, chain_id=chain)
                except ValueError as exc:
                    logger.debug('Rejected pair %d chain %s: %s', idx, chain, exc)
        except FileNotFoundError as exc:
            logger.warning('Rejected pair %d: %s', idx, exc)

    def _passes_thresholds(self, idx):
        stats = self.stats[idx]
        return ((self.max_atoms is None or stats.atoms <= self.max_atoms)
                and (self.max_residues is None or stats.residues <= self.max_residues)
                and min(stats.coverage_bad, stats.coverage_good) >= self.coverage_min
                and stats.rmsd <= self.rmsd_max)

    def _prefilter_key(self) -> str:
        pairs = [(str(good['pdb']), str(bad['pdb'])) for good, bad in self.candidates]
        files = {}
        for pdb_id in sorted({pdb_id for pair in pairs for pdb_id in pair}):
            try:
                path = self._find_structure_file(pdb_id)
                stat = path.stat()
                files[pdb_id] = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            except FileNotFoundError:
                files[pdb_id] = None
        payload = (PREFILTER_VERSION, self.chain_mode, str(self.data_folder.resolve()), self.seq_identity_min, pairs, files)
        return hashlib.sha256(json.dumps(payload).encode()).hexdigest()

    def _read_prefilter_cache(self, key: str) -> list | None:
        try:
            payload = json.loads(self.prefilter_cache.read_text())
            if payload["key"] != key:
                return None
            stats = payload["stats"]
            if not isinstance(stats, list):
                raise ValueError("Invalid pair stats")
            for idx, *values in stats:
                entry = PairStats(*values)
                if not (isinstance(idx, int) and 0 <= idx < len(self.candidates)
                        and isinstance(entry.atoms, int) and isinstance(entry.residues, int)
                        and 2 <= entry.matched <= entry.residues <= entry.atoms // 3
                        and math.isfinite(entry.rmsd) and entry.rmsd >= 0
                        and 0 <= entry.coverage_bad <= 1 and 0 <= entry.coverage_good <= 1):
                    raise ValueError('Invalid pair stats')
            return stats
        except FileNotFoundError:
            return None
        except (OSError, KeyError, TypeError, ValueError) as e:
            logger.warning("Rebuilding prefilter cache %s: %s", self.prefilter_cache, e)
            return None

    def _write_prefilter_cache(self, key: str, stats: list) -> None:
        temporary = None
        try:
            self.prefilter_cache.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", dir=self.prefilter_cache.parent, delete=False) as f:
                temporary = Path(f.name)
                json.dump({"key": key, "stats": stats}, f)
            temporary.replace(self.prefilter_cache)
        except OSError as e:
            logger.warning("Could not save prefilter cache %s: %s", self.prefilter_cache, e)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _load_or_create_good_indices(self) -> list[int]:
        """Применяет пороги к статистике пар для текущих файлов и настроек выравнивания."""
        key = self._prefilter_key() if self.prefilter_cache else None
        stats = self._read_prefilter_cache(key) if key else None
        if stats is None:
            logger.info("Computing pair stats (sequence alignment)...")
            stats = []
            reader = lru_cache(maxsize=8)(read_chains)
            for idx in tqdm(range(len(self.candidates))):
                for entry in self._pair_stats(idx, reader):
                    stats.append((idx, *astuple(entry)))
            reader.cache_clear()
            if key and key == self._prefilter_key():
                self._write_prefilter_cache(key, stats)
        else:
            logger.info("Loaded stats for %d pairs from %s", len(stats), self.prefilter_cache)
        for idx, (candidate, *values) in enumerate(stats):
            self.all_pairs.append(self.candidates[candidate])
            entry = self.stats[idx] = PairStats(*values)
            self._lengths_by_idx[idx] = entry.atoms
            self._rmsd_by_idx[idx] = entry.rmsd
            self._coverage_by_idx[idx] = min(entry.coverage_bad, entry.coverage_good)
        return [idx for idx in sorted(self._lengths_by_idx) if self._passes_thresholds(idx)]

    def __len__(self) -> int:
        return len(self.good_pair_indices)

    def get_num_atoms(self, dataset_index: int) -> int:
        actual_idx = self.good_pair_indices[dataset_index]
        return int(self._lengths_by_idx.get(actual_idx, 0))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # Индекс всегда обозначает ту же пару: подмена следующим образцом
        # может перенести белок из validation в training или наоборот.
        n = len(self)
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError('ProteinUpscalingDataset index out of range')

        actual_idx = self.good_pair_indices[idx]
        try:
            sample = self._prepare(actual_idx)
        except (ValueError, FileNotFoundError) as exc:
            raise ValueError(f'Invalid pair {actual_idx}: {exc}') from exc
        sample['pair_id'] = torch.tensor(actual_idx)
        return sample

    def get_num_residues(self, index):
        return self.stats[self.good_pair_indices[index]].residues


def collate_batch(batch):
    """Input masks define the graph. Target masks only restrict supervision."""
    if not batch:
        raise ValueError('Empty batch')
    labelled = 'coords_good' in batch[0]
    if any(('coords_good' in sample) != labelled for sample in batch):
        raise ValueError('Cannot mix labelled and inference samples')
    keys = ['coords_bad', 'atom_names', 'atom_types', 'residue_types', 'res_map',
            'rots_bad', 'trans_bad', 'res_chain']
    if labelled:
        keys += ['coords_good', 'rots_good', 'trans_good']
    out = {}
    for k in keys + ['peptide_bond_index', 'clash_exclusions']:
        pad = -1 if k in ('res_map', 'res_chain', 'peptide_bond_index', 'clash_exclusions') else 0
        values = [b[k] if k in b else torch.empty(0, 2, dtype=torch.long) for b in batch]
        if k in keys and any(k not in b for b in batch):
            raise KeyError(k)
        out[k] = pad_sequence(values, batch_first=True, padding_value=pad)
    if all('pair_id' in b for b in batch):
        out['pair_id'] = torch.stack([b['pair_id'] for b in batch])
    for key, length, tensor in [('mask', 'length', 'coords_bad'), ('res_mask', 'num_residues', 'rots_bad')]:
        lengths = torch.tensor([int(b[length]) for b in batch])
        if key == 'mask':
            out['lengths'] = lengths
        out[key] = torch.arange(out[tensor].shape[1])[None] < lengths[:, None]
        if labelled:
            target = 'target_' + key
            out[target] = pad_sequence([b.get(target, torch.ones(int(b[length]), dtype=torch.bool))
                                        for b in batch], batch_first=True) & out[key]
    return out


def budget_batches(indices, dataset, batch_size, pair_budget):
    """Bound every padded batch by B * max(R)^2, including the last one."""
    batch, longest = [], 0
    size = getattr(dataset, 'get_num_residues', None)
    for i in indices:
        residues = size(i) if size else 1
        if residues ** 2 > pair_budget:
            raise ValueError(f'Sample {i} exceeds pair budget {pair_budget}')
        if len(batch) == batch_size or (len(batch) + 1) * max(longest, residues) ** 2 > pair_budget:
            yield batch
            batch, longest = [], 0
        batch.append(i)
        longest = max(longest, residues)
    if batch:
        yield batch


class BucketBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, num_buckets=20, shuffle=True, indices=None,
                 seed=42, pair_budget=384 ** 2):
        if batch_size < 1 or pair_budget < 1 or num_buckets < 1:
            raise ValueError('Batch size, bucket count and pair budget must be positive')
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.pair_budget = pair_budget
        indices = range(len(dataset)) if indices is None else indices
        key = getattr(dataset, 'get_num_residues', dataset.get_num_atoms)
        ordered = sorted(indices, key=key)
        size = max(batch_size, math.ceil(len(ordered) / num_buckets))
        self.buckets = [ordered[i:i + size] for i in range(0, len(ordered), size)]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = []
        for bucket in self.buckets:
            indices.extend(rng.sample(bucket, len(bucket)) if self.shuffle else bucket)
        batches = list(budget_batches(indices, self.dataset, self.batch_size, self.pair_budget))
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return sum(1 for _ in self)


class CurriculumSampler(Sampler):
    def __init__(
        self,
        dataset: ProteinUpscalingDataset,
        batch_size: int,
        schedule_fn=None,
        shuffle_within_bucket: bool = True,
        indices: list[int] | None = None,
        seed=42,
        pair_budget=384 ** 2,
    ):
        self.dataset = dataset
        self.seed = seed
        self.pair_budget = pair_budget
        self.batch_size = batch_size
        self.shuffle_within_bucket = shuffle_within_bucket

        selected = range(len(dataset)) if indices is None else indices
        self.rmsd_by_index = {
            i: dataset._rmsd_by_idx.get(dataset.good_pair_indices[i], float('inf'))
            for i in selected
        }
        self.sorted_by_difficulty = sorted(self.rmsd_by_index, key=self.rmsd_by_index.__getitem__)
        self.max_rmsd = max((r for r in self.rmsd_by_index.values() if math.isfinite(r)), default=None)

        self.schedule_fn = schedule_fn or (lambda epoch, max_rmsd: max_rmsd * min(1.0, (epoch + 1) / 20.0))

    def __iter__(self):
        raise RuntimeError("CurriculumSampler requires calling get_epoch_iterator(epoch).")

    def get_epoch_iterator(self, epoch: int):
        if self.max_rmsd is None:
            allowed = list(self.sorted_by_difficulty)
        else:
            thr = self.schedule_fn(epoch, self.max_rmsd)
            allowed = [i for i in self.sorted_by_difficulty if self.rmsd_by_index[i] <= thr]
            if not allowed:
                # На очень ранних эпохах thr ещё ниже минимума → берём
                # первые 10% самых лёгких пар вместо нулевого батча.
                allowed = self.sorted_by_difficulty[: max(1, len(self.sorted_by_difficulty) // 10)]
        if self.shuffle_within_bucket:
            random.Random(self.seed + epoch).shuffle(allowed)
        yield from budget_batches(allowed, self.dataset, self.batch_size, self.pair_budget)

    def __len__(self):
        return math.ceil(len(self.sorted_by_difficulty) / self.batch_size)
