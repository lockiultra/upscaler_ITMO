from __future__ import annotations

import logging
import math
from collections import defaultdict

from upscaler.utils.metrics import QualityMetrics
from collections.abc import Iterable, Sized
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _make_grad_scaler(enabled: bool):
    """Backwards-compatible GradScaler factory.
    """
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled)
    except (AttributeError, TypeError):  # pragma: no cover
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast(enabled: bool):
    """torch.amp.autocast с fallback на torch.cuda.amp для старых версий."""
    try:
        return torch.amp.autocast('cuda', enabled=enabled)
    except (AttributeError, TypeError):  # pragma: no cover
        return torch.cuda.amp.autocast(enabled=enabled)


def true_data(batch):
    target = {key: batch[key + '_good'] for key in ('coords', 'rots', 'trans')}
    for key in ('atom_types', 'atom_names', 'res_map', 'res_chain', 'target_mask',
                'target_res_mask', 'peptide_bond_index', 'clash_exclusions'):
        if key in batch:
            target[key] = batch[key]
    return target


class TrainingPipeline:
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        clip_grad_norm: float | None = 1.0,
        metrics_calculator=None,
        scheduler: Any | None = None,
        use_amp: bool = False,
        log_every: int = 10,
    ):
        """
        Args:
            model, loss_fn, optimizer: usual PyTorch objects.
            device: torch.device
            clip_grad_norm: if not None, will clip gradients to this norm.
            metrics_calculator: object with compute_rmsd/compute_lddt/compute_clash_score methods.
            scheduler: learning rate scheduler (can be stepped externally).
            use_amp: enable mixed precision (only effective on CUDA).
            log_every: how often (in batches) to emit info logs.
        """
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device
        self.clip_grad_norm = clip_grad_norm
        self.metrics_calculator = metrics_calculator or QualityMetrics(device)
        self.global_step = 0
        self.scheduler = scheduler
        self.best_val_metric = float("inf")
        self.use_amp = use_amp and (self.device.type == "cuda")
        self.log_every = log_every

        # Ensure model on device
        self.model.to(self.device)

        # GradScaler for AMP
        self.scaler = _make_grad_scaler(enabled=self.use_amp)

    def train_epoch(self, dataloader: Iterable) -> dict[str, float]:
        """
        Train one epoch by repeatedly calling train_one_batch().
        Returns averaged metrics over the dataloader.
        """
        self.model.train()

        total_loss = 0.0
        total_metrics = {
            "fape": 0.0,
            "clash": 0.0,
            "physics": 0.0,
            "total": 0.0,
            "grad_norm": 0.0,
        }

        expected_batches = len(dataloader) if isinstance(dataloader, Sized) else "?"
        num_batches = 0
        for batch_idx, batch in enumerate(dataloader):
            loss, metrics = self.train_one_batch(batch)
            batch_loss = float(loss)
            total_loss += batch_loss
            for key in total_metrics:
                if key in metrics:
                    total_metrics[key] += float(metrics[key])
            num_batches += 1

            if (batch_idx % self.log_every) == 0:
                logger.info(f"Train Batch {batch_idx}/{expected_batches} — loss {batch_loss:.4f}")

        if not num_batches:
            raise ValueError("Training epoch contained no batches")
        total_metrics["loss"] = total_loss
        return {key: value / num_batches for key, value in total_metrics.items()}

    def train_one_batch(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Train on a single batch and return ``(loss, metrics)``."""
        batch = {
            k: (v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
        self.optimizer.zero_grad(set_to_none=True)
        with _autocast(self.use_amp):
            pred_data = self.model(batch)
        loss, metrics = self.loss_fn(pred_data, true_data(batch))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss for pairs {batch.get('pair_id')}")
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(),
                                            self.clip_grad_norm if self.clip_grad_norm is not None else float('inf'))
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient for pairs {batch.get('pair_id')}")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.global_step += 1
        metrics['grad_norm'] = grad_norm
        metrics['total'] = loss.detach()
        return loss.detach(), {k: v.detach() for k, v in metrics.items()}

    @torch.no_grad()
    def validate(self, dataloader: Iterable, *, baseline=False, detailed=False):
        """Average structures, not batches. Missing bond metrics are not zeros."""
        self.model.eval()
        values = defaultdict(list)
        self.validation_rows = []
        for batch in dataloader:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            with _autocast(self.use_amp):
                pred = batch['coords_bad'] if baseline else self.model(batch)['coords']
            for i in range(len(pred)):
                sample = {k: v[i:i+1] for k, v in batch.items()}
                mask = sample.get('target_mask', sample.get('mask'))
                if mask is not None and not mask.any():
                    continue
                if not torch.isfinite(pred[i]).all():
                    raise FloatingPointError(f"Non-finite prediction for {sample.get('pair_id')}")
                metrics = self.metrics_calculator.evaluate(pred[i:i+1].float(), sample)
                if not all(math.isfinite(v) for v in metrics.values()):
                    raise FloatingPointError(f"Non-finite metrics for {sample.get('pair_id')}")
                for key, value in metrics.items():
                    if detailed or key in ('rmsd', 'lddt', 'clash'):
                        values['val_' + key].append(value)
                if 'pair_id' in sample:
                    metrics['pair_id'] = int(sample['pair_id'].item())
                self.validation_rows.append(metrics)
        if not values:
            raise ValueError('Validation contained no structures')
        return {key: sum(rows) / len(rows) for key, rows in values.items()}

    def state_dict(self) -> dict:
        """Return the scaler, scheduler and best validation metric."""
        state = {'global_step': self.global_step}
        if self.best_val_metric < float("inf"):
            state["best_val_metric"] = self.best_val_metric
        if self.scheduler is not None:
            state["scheduler_state_dict"] = self.scheduler.state_dict()
        if hasattr(self, "scaler") and self.scaler is not None:
            try:
                state["scaler_state_dict"] = self.scaler.state_dict()
            except Exception:
                state["scaler_state_dict"] = None
        return state

    def load_state_dict(self, state: dict):
        """Restore the available pipeline state."""
        self.global_step = state.get("global_step", 0)
        if "best_val_metric" in state:
            self.best_val_metric = float(state["best_val_metric"])
        if self.scheduler is not None and "scheduler_state_dict" in state:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])
        if "scaler_state_dict" in state and state["scaler_state_dict"] is not None:
            try:
                self.scaler.load_state_dict(state["scaler_state_dict"])
            except Exception:
                logger.warning("Failed to load scaler state_dict into TrainingPipeline.")
