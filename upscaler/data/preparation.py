"""Construct model input from low alone. Targets never select graph nodes."""
from dataclasses import dataclass

import numpy as np
import torch

from upscaler.data.align import BACKBONE_ATOMS, kabsch_superimpose
from upscaler.data.seq_align import match_chains, read_chains
from upscaler.model.geometric import frames_from_bb_coords
from upscaler.model.encoders import ATOM_TYPE_MAP, RESIDUE_TYPE_MAP

ATOM_NAME_MAP = {name: i for i, name in enumerate(
    'PAD N CA C O CB CG CG1 CG2 CD CD1 CD2 CE CE1 CE2 CE3 CZ CZ2 CZ3 CH2 ND1 ND2 '
    'NE NE1 NE2 NH1 NH2 NZ OD1 OD2 OE1 OE2 OG OG1 OH SD SE SG OXT'.split())}


@dataclass(frozen=True)
class PairStats:
    atoms: int
    residues: int
    matched: int
    rmsd: float
    coverage_bad: float
    coverage_good: float
    input_chain: str | None
    target_chain: str | None


def _valid_residues(chains):
    ordered = [r for chain in sorted(chains) for r in chains[chain]]
    candidates = [(i, r) for i, r in enumerate(ordered)
                  if r.one_letter != 'X' and BACKBONE_ATOMS <= r.atoms.keys()]
    if not candidates:
        raise ValueError('No complete protein backbone')
    bb = torch.from_numpy(np.array([[r.atoms[k].coord for k in ('N', 'CA', 'C')]
                                    for _, r in candidates], dtype=np.float32))
    rot, trans, valid = frames_from_bb_coords(*bb.unbind(1), return_mask=True)
    return ([candidates[i] for i in valid.nonzero().flatten().tolist()], rot[valid], trans[valid])


def _successor(prev, cur):
    if prev.chain_id != cur.chain_id:
        return False
    if cur.resseq == prev.resseq + 1:
        return not cur.icode
    if cur.resseq != prev.resseq or not cur.icode:
        return False
    return cur.icode == ('A' if not prev.icode else chr(ord(prev.icode) + 1))


def _indices(pairs):
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


def _input(chains, valid):
    residues, rotations, translations = valid
    if not residues:
        raise ValueError('No nondegenerate input frames')
    chain_ids = {key: i for i, key in enumerate(sorted(chains))}
    atoms, mapping, names, types, elements = [], [], [], [], []
    peptides, excluded, sulfurs = [], [], []
    previous = None
    for i, (pos, r) in enumerate(residues):
        ids = {}
        for name, atom in r.atoms.items():
            if not np.isfinite(atom.coord).all():
                continue
            ids[name] = len(atoms)
            atoms.append(atom.coord)
            mapping.append(i)
            names.append(ATOM_NAME_MAP.get(name, 0))
            types.append(RESIDUE_TYPE_MAP[r.resname])
            elements.append(ATOM_TYPE_MAP.get(atom.element.strip().upper(), 0))
        if previous is not None:
            prev_pos, prev, old_ids = previous
            if pos == prev_pos + 1 and _successor(prev, r):
                c, n = old_ids['C'], ids['N']
                # Conservative input-only proxy: numbering alone cannot establish a bond.
                if .9 <= np.linalg.norm(atoms[c] - atoms[n]) <= 1.8:
                    peptides.append((c, n))
                    excluded.extend((old_ids[k], n) for k in ('CA', 'O') if k in old_ids)
                    excluded.extend((c, ids[k]) for k in ('CA', 'H', 'CD' if r.resname == 'PRO' else 'H1') if k in ids)
        if r.resname == 'CYS' and 'SG' in ids:
            for other in sulfurs:
                if 1.8 <= np.linalg.norm(atoms[other] - atoms[ids['SG']]) <= 2.3:
                    excluded.append((other, ids['SG']))
            sulfurs.append(ids['SG'])
        previous = pos, r, ids
    return dict(coords_bad=torch.tensor(np.array(atoms), dtype=torch.float32),
                rots_bad=rotations, trans_bad=translations,
                atom_names=torch.tensor(names), atom_types=torch.tensor(elements),
                residue_types=torch.tensor(types), res_map=torch.tensor(mapping),
                res_chain=torch.tensor([chain_ids[r.chain_id] for _, r in residues]),
                peptide_bond_index=_indices(peptides), clash_exclusions=_indices(excluded),
                length=torch.tensor(len(atoms)), num_residues=torch.tensor(len(residues)))


def input_chains(chains):
    """One deterministic low-only representative of each observed sequence."""
    seen = set()
    for key in sorted(chains):
        seq = ''.join(r.one_letter for r in chains[key])
        if seq not in seen and len(seq) >= 2 and seq.strip('X'):
            seen.add(seq)
            yield key


def prepare_input(path, chain_id=None):
    """Inference preprocessing. No target or correspondence is needed."""
    chains = read_chains(path)
    if chain_id is not None:
        chains = {chain_id: chains[chain_id]}
    return _input(chains, _valid_residues(chains))


def prepare_pair(low_path, high_path, identity_min, *, reader=read_chains, stats_only=False, chain_id=None):
    low, high = reader(low_path), reader(high_path)
    if chain_id is not None:
        low = {chain_id: low[chain_id]}
    aligned_pairs = match_chains(low, high, identity_min)
    if not aligned_pairs:
        raise ValueError('No sequence correspondence')
    target_chain = None
    if chain_id is not None:
        target_chain = aligned_pairs[0][1].chain_id
        high = {target_chain: high[target_chain]}
    low_valid = _valid_residues(low)
    residues, _, _ = low_valid
    high_residues, _, _ = _valid_residues(high)
    high_valid = {id(r) for _, r in high_residues}
    matches = {id(l): h for l, h in aligned_pairs if id(h) in high_valid}
    atom_indices, low_xyz, high_xyz, residue_indices, target_bb = [], [], [], [], []
    count = 0
    for i, (_, r) in enumerate(residues):
        target = matches.get(id(r))
        if target is not None:
            residue_indices.append(i)
            target_bb.append([target.atoms[k].coord for k in ('N', 'CA', 'C')])
        for name, atom in r.atoms.items():
            if not np.isfinite(atom.coord).all():
                continue
            if target and name in target.atoms and np.isfinite(target.atoms[name].coord).all():
                atom_indices.append(count)
                low_xyz.append(atom.coord)
                high_xyz.append(target.atoms[name].coord)
            count += 1
    matched = len(residue_indices)
    if matched < 2:
        raise ValueError('CA-FAPE needs at least two matched valid frames')
    aligned, rmsd, rot, trans = kabsch_superimpose(np.asarray(low_xyz, dtype=float), np.asarray(high_xyz, dtype=float))
    stats = PairStats(count, len(residues), matched, rmsd,
                      matched / sum(map(len, low.values())), matched / sum(map(len, high.values())),
                      chain_id, target_chain)
    if stats_only:
        return stats
    sample = _input(low, low_valid)
    sample['target_mask'] = torch.zeros(count, dtype=torch.bool)
    sample['target_mask'][atom_indices] = True
    sample['target_res_mask'] = torch.zeros(len(residues), dtype=torch.bool)
    sample['target_res_mask'][residue_indices] = True
    sample['coords_good'] = torch.zeros_like(sample['coords_bad'])
    sample['coords_good'][atom_indices] = torch.from_numpy(aligned).float()
    bb = torch.from_numpy(np.asarray(target_bb) @ rot.T + trans).float()
    rg, tg = frames_from_bb_coords(*bb.unbind(1))
    sample['rots_good'] = torch.zeros_like(sample['rots_bad'])
    sample['trans_good'] = torch.zeros_like(sample['trans_bad'])
    sample['rots_good'][residue_indices] = rg
    sample['trans_good'][residue_indices] = tg
    return sample
