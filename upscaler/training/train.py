from __future__ import annotations

import os
import logging
import json
import random
import math
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from upscaler.config import (
    CSV_FILE,
    DATA_FOLDER,
    DEVICE,
    RESOLUTION_GOOD,
    RESOLUTION_BAD,
    COVERAGE_MIN,
    PAIR_RMSD_MAX,
    SEQ_IDENTITY_MIN,
    MAX_ATOMS, MAX_RESIDUES, RESOLUTION_BAD_MAX, PAIR_BUDGET, CHAIN_MODE, SEED, ROOT,
    CLASH_WEIGHT, PHYSICS_WEIGHT, PHYSICS_TOLERANCE,
)
from upscaler.data.dataset import (
    ProteinUpscalingDataset, PREFILTER_VERSION,
    BucketBatchSampler,
    CurriculumSampler,
    collate_batch,
)
from upscaler.model.upscaler import ProteinUpscaler
from upscaler.loss.loss import ProteinUpscalingLoss
from upscaler.utils.metrics import QualityMetrics
from upscaler.training.pipeline import TrainingPipeline
from upscaler.training.split import split_indices_by_uniprot

logger = logging.getLogger(__name__)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def write_json(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as file:
        file.write(text + '\n')
    Path(file.name).replace(path)



def get_optimizer(model: nn.Module, lr: float = 1e-4) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)


def get_scheduler(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metric: float,
    checkpoint_dir: str,
    pipeline_state: dict | None = None,
    *, filename=None, experiment=None,
):
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, filename or f"checkpoint_epoch_{epoch}.pt")
    payload = {
        "epoch": epoch,
        "experiment": experiment,
        "rng": (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metric": float(metric),
    }
    if pipeline_state is not None:
        payload["pipeline_state"] = pipeline_state
    temporary = None
    try:
        with NamedTemporaryFile(dir=checkpoint_dir, delete=False) as f:
            temporary = Path(f.name)
            torch.save(payload, f)
        temporary.replace(checkpoint_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    logger.info(f"Saved checkpoint to {checkpoint_path}")


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint_path: str,
    pipeline: TrainingPipeline | None = None,
    *, experiment=None,
):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if experiment is not None and experiment != checkpoint.get('experiment'):
        raise ValueError('Checkpoint configuration or split manifest differs from current run')
    model.load_state_dict(checkpoint["model_state_dict"])
    if 'rng' in checkpoint:
        py, numpy, cpu, cuda = checkpoint['rng']
        random.setstate(py)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        if cuda is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = int(checkpoint.get("epoch", 0))
    metric = float(checkpoint.get("metric", 0.0))
    if pipeline is not None:
        state = dict(checkpoint.get("pipeline_state", {}))
        if "metric" in checkpoint:
            state.setdefault("best_val_metric", metric)
        pipeline.load_state_dict(state)
        if pipeline.scheduler is not None and "scheduler_state_dict" not in state:
            logger.warning("Checkpoint does not contain scheduler history: %s", checkpoint_path)
    logger.info(f"Loaded checkpoint {checkpoint_path} (epoch {epoch}, metric {metric:.4f})")
    return epoch, metric


def build_dataloaders(
    dataset: ProteinUpscalingDataset,
    batch_size: int,
    device: torch.device,
    use_bucket: bool = True,
    num_workers: int = 4,
    use_curriculum: bool = False,
    pin_memory: bool | None = None,
    val_fraction: float = 0.2,
    seed: int = 42,
    pair_budget: int = PAIR_BUDGET,
):
    """Build train/val DataLoaders.

    Split идёт по ``uniprot_id``. Bucket-режим использует
    ``BucketBatchSampler`` (есть shuffle между эпохами).

    Returns
    -------
    (train_loader, val_loader, train_subset, val_subset)
        В curriculum-режиме ``train_loader is None``: caller обязан
        самостоятельно передать индексы ``train_subset`` в ``CurriculumSampler``.
    """
    if pin_memory is None:
        pin_memory = device.type == "cuda"

    train_indices, val_indices = split_indices_by_uniprot(
        dataset, val_fraction=val_fraction, seed=seed
    )
    if not train_indices or not val_indices:
        raise ValueError('Split needs distinct uniprot_id values in train and validation after filters; '
                         f'got {len(train_indices)} train / {len(val_indices)} validation pairs')
    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)

    def loader(subset, workers, training):
        generator = torch.Generator().manual_seed(seed + int(not training))
        kwargs = dict(collate_fn=collate_batch, num_workers=workers, pin_memory=pin_memory,
                      worker_init_fn=seed_worker, generator=generator)
        if training and not use_bucket:
            # Non-bucketed random batches must be safe even in the worst case.
            if hasattr(dataset, 'get_num_residues'):
                longest = max(map(dataset.get_num_residues, subset.indices))
                if longest ** 2 > pair_budget:
                    raise ValueError('A training example exceeds pair budget')
                size = min(batch_size, pair_budget // longest ** 2)
            else:
                size = batch_size
            return DataLoader(subset, batch_size=size, shuffle=True, **kwargs)
        sampler = BucketBatchSampler(dataset, batch_size, indices=subset.indices, seed=seed,
                                     shuffle=training, pair_budget=pair_budget)
        return DataLoader(dataset, batch_sampler=sampler, **kwargs)

    train_loader = None if use_curriculum else loader(train_subset, num_workers, True)
    val_loader = loader(val_subset, num_workers // 2, False)
    return train_loader, val_loader, train_subset, val_subset


def train_model(
    csv_file: str,
    data_folder: str,
    checkpoint_dir: str = 'checkpoints',
    num_epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1e-4,
    device: torch.device = DEVICE,
    resume_from_checkpoint: str | None = None,
    use_amp: bool = False,
    use_bucket: bool = True,
    use_curriculum: bool = False,
    prefilter_cache: str | None = str(ROOT / 'artifacts' / 'p0_prefilter.json'),
    seed: int = SEED,
    num_workers: int = 0,
    pair_budget: int = PAIR_BUDGET,
    chain_mode: bool = CHAIN_MODE,
    clash_weight: float = CLASH_WEIGHT,
    physics_weight: float = PHYSICS_WEIGHT,
    physics_tolerance: float = PHYSICS_TOLERANCE,
):
    """Train with a fixed CSV-level split. Resume only at epoch boundaries."""
    seed_everything(seed)
    root = Path(checkpoint_dir)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'experiment.json').exists() and not resume_from_checkpoint:
        raise FileExistsError('Use an empty run directory or resume_from_checkpoint')
    if pair_budget < 1 or batch_size < 1 or num_epochs < 1:
        raise ValueError('pair_budget, batch_size, num_epochs must be positive')
    filters = dict(resolution_good=RESOLUTION_GOOD, resolution_bad=RESOLUTION_BAD,
                   resolution_bad_max=RESOLUTION_BAD_MAX, coverage_min=COVERAGE_MIN,
                   rmsd_max=PAIR_RMSD_MAX, seq_identity_min=SEQ_IDENTITY_MIN,
                   max_atoms=MAX_ATOMS, max_residues=min(MAX_RESIDUES, math.isqrt(pair_budget)),
                   chain_mode=chain_mode)
    dataset = ProteinUpscalingDataset(csv_file, data_folder, prefilter_cache=prefilter_cache, **filters)
    train_loader, val_loader, train_subset, val_subset = build_dataloaders(
        dataset, batch_size, device, use_bucket=use_bucket, seed=seed,
        num_workers=num_workers, use_curriculum=use_curriculum, pair_budget=pair_budget,
    )
    curriculum_sampler = (
        CurriculumSampler(dataset, batch_size=batch_size, indices=train_subset.indices,
                          seed=seed, pair_budget=pair_budget) if use_curriculum else None
    )
    manifest = []
    for split, subset in [('train', train_subset), ('val', val_subset)]:
        for index in subset.indices:
            idx = dataset.good_pair_indices[index]
            good, bad = dataset.all_pairs[idx]
            manifest.append(dict(split=split, pair_id=idx, uniprot_id=dataset.uniprot_id_for_pair(index),
                                 bad_pdb=bad.pdb, good_pdb=good.pdb, **asdict(dataset.stats[idx])))
    experiment = dict(seed=seed, filters=filters, preprocessing=PREFILTER_VERSION,
                      data_key=dataset._prefilter_key(), manifest=manifest, batch_size=batch_size,
                      pair_budget=pair_budget, use_amp=use_amp, use_bucket=use_bucket,
                      use_curriculum=use_curriculum, lr=lr, torch_version=str(torch.__version__),
                      model=dict(num_iterations=3, pair_dim=32),
                      loss=dict(clash_weight=clash_weight, physics_weight=physics_weight,
                                physics_tolerance=physics_tolerance, clamp_dist=30.))
    model = ProteinUpscaler(**experiment['model']).to(device)
    loss_fn = ProteinUpscalingLoss(**experiment['loss'])
    optimizer = get_optimizer(model, lr=lr)
    scheduler = get_scheduler(optimizer)
    pipeline = TrainingPipeline(model, loss_fn, optimizer, device, clip_grad_norm=1.,
                                metrics_calculator=QualityMetrics(device=device),
                                scheduler=scheduler, use_amp=use_amp)
    start_epoch = 0
    if resume_from_checkpoint:
        start_epoch, _ = load_checkpoint(model, optimizer, resume_from_checkpoint,
                                         pipeline=pipeline, experiment=experiment)
        start_epoch += 1
    write_json(root / 'experiment.json', experiment)
    baseline = pipeline.validate(val_loader, baseline=True, detailed=True)
    write_json(root / 'baseline.json', dict(metrics=baseline, samples=pipeline.validation_rows))
    logger.info('Identity baseline: %s', baseline)
    for epoch in range(start_epoch, num_epochs):
        if curriculum_sampler is not None:
            train_batches = (collate_batch([dataset[i] for i in indices])
                             for indices in curriculum_sampler.get_epoch_iterator(epoch))
        else:
            train_loader.generator.manual_seed(seed + epoch)
            if use_bucket:
                train_loader.batch_sampler.set_epoch(epoch)
            train_batches = train_loader
        train_metrics = pipeline.train_epoch(train_batches)
        val_metrics = pipeline.validate(val_loader, detailed=True)
        val_rmsd = val_metrics['val_rmsd']
        val_metrics['delta_rmsd'] = baseline['val_rmsd'] - val_rmsd
        val_metrics['delta_lddt'] = val_metrics['val_lddt'] - baseline['val_lddt']
        record = dict(epoch=epoch, step=pipeline.global_step, lr=optimizer.param_groups[0]['lr'],
                      train=train_metrics, validation=val_metrics, samples=pipeline.validation_rows)
        write_json(root / f'epoch_{epoch:04d}.json', record)
        logger.info('Epoch %d/%d train %s val %s', epoch + 1, num_epochs, train_metrics, val_metrics)
        scheduler.step(val_rmsd)
        improved = val_rmsd < pipeline.best_val_metric
        pipeline.best_val_metric = min(val_rmsd, pipeline.best_val_metric)
        filenames = ['last.pt']
        if improved:
            filenames.append('best.pt')
        if (epoch + 1) % 10 == 0:
            filenames.append(f'checkpoint_epoch_{epoch}.pt')
        for name in filenames:
            save_checkpoint(model, optimizer, epoch, val_rmsd, root, pipeline.state_dict(),
                            filename=name, experiment=experiment)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    run_dir = ROOT / 'checkpoints' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    train_model(CSV_FILE, DATA_FOLDER, checkpoint_dir=str(run_dir))
