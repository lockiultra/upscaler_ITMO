from __future__ import annotations

import os
import logging
import warnings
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
    MAX_ATOMS,
)
from upscaler.data.dataset import (
    ProteinUpscalingDataset,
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
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")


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
):
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pt")
    payload = {
        "epoch": epoch,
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
):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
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
        raise ValueError('Train/validation split requires at least two distinct uniprot_id values')
    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)

    if use_curriculum:
        train_loader = None
    elif use_bucket:
        bucket_sampler = BucketBatchSampler(
            dataset,
            batch_size=batch_size,
            num_buckets=20,
            shuffle=True,
            indices=train_indices,
        )
        train_loader = DataLoader(
            dataset,
            batch_sampler=bucket_sampler,
            collate_fn=collate_batch,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )
    else:
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_batch,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=max(0, num_workers // 2),
        pin_memory=pin_memory,
        persistent_workers=(num_workers // 2 > 0),
    )

    return train_loader, val_loader, train_subset, val_subset


def train_model(
    csv_file: str,
    data_folder: str,
    checkpoint_dir: str = "checkpoints",
    num_epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1e-4,
    device: torch.device = DEVICE,
    resume_from_checkpoint: str | None = None,
    use_amp: bool = True,
    use_bucket: bool = True,
    use_curriculum: bool = False,
    prefilter_cache: str | None = "prefilter_cache.txt",
):
    """
    High-level training loop. Uses TrainingPipeline internally.
    Saves best model according to validation RMSD.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    logger.info("Loading dataset...")
    dataset = ProteinUpscalingDataset(
        csv_file, data_folder,
        resolution_good=RESOLUTION_GOOD,
        resolution_bad=RESOLUTION_BAD,
        prefilter_cache=prefilter_cache,
        coverage_min=COVERAGE_MIN,
        rmsd_max=PAIR_RMSD_MAX,
        seq_identity_min=SEQ_IDENTITY_MIN,
        max_atoms=MAX_ATOMS,
    )

    # build loaders (split по uniprot_id внутри build_dataloaders)
    train_loader, val_loader, train_subset, _ = build_dataloaders(
        dataset, batch_size, device, use_bucket=use_bucket,
        use_curriculum=use_curriculum,
    )
    curriculum_sampler = (
        CurriculumSampler(dataset, batch_size=batch_size, indices=train_subset.indices)
        if use_curriculum else None
    )

    # init model
    logger.info("Initializing model...")
    model = ProteinUpscaler(num_iterations=3)
    model.to(device)

    loss_fn = ProteinUpscalingLoss()
    optimizer = get_optimizer(model, lr=lr)
    scheduler = get_scheduler(optimizer)
    metrics_calculator = QualityMetrics(device=device)

    pipeline = TrainingPipeline(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        clip_grad_norm=1.0,
        metrics_calculator=metrics_calculator,
        scheduler=scheduler,
        use_amp=use_amp,
    )

    start_epoch = 0
    if resume_from_checkpoint:
        start_epoch, _ = load_checkpoint(model, optimizer, resume_from_checkpoint, pipeline=pipeline)
        start_epoch += 1

    logger.info("Starting training...")

    for epoch in range(start_epoch, num_epochs):
        if curriculum_sampler is not None:
            logger.info(f"Epoch {epoch+1}/{num_epochs} (Curriculum mode)")
            train_batches = (
                collate_batch([dataset[i] for i in batch_indices])
                for batch_indices in curriculum_sampler.get_epoch_iterator(epoch)
            )
        else:
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
            train_batches = train_loader

        train_metrics = pipeline.train_epoch(train_batches)
        logger.info(f"Train metrics: {train_metrics}")

        val_metrics = pipeline.validate(val_loader)
        logger.info(f"Val metrics: {val_metrics}")

        val_rmsd = val_metrics["val_rmsd"]
        scheduler.step(val_rmsd)
        improved = val_rmsd < pipeline.best_val_metric
        if improved:
            pipeline.best_val_metric = val_rmsd
        if improved or (epoch + 1) % 10 == 0:
            save_checkpoint(model, optimizer, epoch, val_rmsd, checkpoint_dir, pipeline.state_dict())
        if improved:
            logger.info(f"New best model saved (val_rmsd={val_rmsd:.4f})")

    logger.info("Training finished.")


if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    train_model(
        csv_file=CSV_FILE,
        data_folder=DATA_FOLDER,
        checkpoint_dir="checkpoints",
        num_epochs=50,
        batch_size=4,
        lr=1e-4,
        device=DEVICE,
        resume_from_checkpoint=None,
        use_amp=True,
        use_bucket=True,
        use_curriculum=False,
    )
