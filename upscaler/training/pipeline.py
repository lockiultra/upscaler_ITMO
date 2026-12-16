from __future__ import annotations

import logging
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
    """Аналогично — новый torch.amp.autocast, fallback на старый."""
    try:
        return torch.amp.autocast('cuda', enabled=enabled)
    except (AttributeError, TypeError):  # pragma: no cover
        return torch.cuda.amp.autocast(enabled=enabled)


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
        use_amp: bool = True,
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
        self.metrics_calculator = metrics_calculator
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
        coords_good = batch["coords_good"]
        atom_types = batch["atom_types"]
        atom_names = batch["atom_names"]
        res_map = batch["res_map"]

        self.optimizer.zero_grad(set_to_none=True)

        with _autocast(self.use_amp):
            pred_data = self.model(batch)

            true_data = {
                'rots': batch["rots_good"],
                'trans': batch["trans_good"],
                'coords': coords_good,
                'atom_types': atom_types,
                'atom_names': atom_names,
                'res_map': res_map,
                'res_chain': batch.get("res_chain"),
            }
            loss, metrics = self.loss_fn(pred_data, true_data)

        if self.use_amp:
            self.scaler.scale(loss).backward()
            if self.clip_grad_norm is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
            self.optimizer.step()

        metrics['total'] = loss.detach()
        return loss.detach(), {k: v.detach() for k, v in metrics.items()}

    @torch.no_grad()
    def validate(self, dataloader: Iterable) -> dict[str, float]:
        """
        Run validation loop. Returns averaged metrics dict:
        { 'val_rmsd', 'val_lddt', 'val_clash' }
        """
        self.model.eval()
        total_rmsd = 0.0
        total_lddt = 0.0
        total_clash = 0.0
        num_structures = 0

        num_batches = len(dataloader) if isinstance(dataloader, Sized) else "?"
        for batch_idx, batch in enumerate(dataloader):
            # Переносим данные на устройство
            batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            with _autocast(self.use_amp):
                # Вызываем модель с батчем в виде словаря
                pred_data = self.model(batch)
                pred_coords = pred_data['coords']

            # compute metrics
            coords_good = batch["coords_good"]
            atom_types = batch["atom_types"]
            mask = batch.get("mask", None)
            if mask is not None:
                mask = mask.bool()
                valid = mask.any(dim=-1)
                if not valid.all():
                    pred_coords = pred_coords[valid]
                    coords_good = coords_good[valid]
                    atom_types = atom_types[valid]
                    mask = mask[valid]

            batch_size = coords_good.shape[0]
            if not batch_size:
                continue

            if self.metrics_calculator is not None:
                # Kabsch RMSD infers a padding mask by default. Use an
                # explicit mask so every evaluated structure has equal weight.
                if mask is None:
                    mask = torch.ones_like(atom_types, dtype=torch.bool)
                rmsd = self.metrics_calculator.compute_rmsd(pred_coords, coords_good, mask=mask)
                lddt = self.metrics_calculator.compute_lddt(pred_coords, coords_good, mask=mask)
                clash = self.metrics_calculator.compute_clash_score(pred_coords, atom_types, mask=mask)
            else:
                squared_error = (pred_coords - coords_good).square().sum(dim=-1)
                if mask is None:
                    mse = squared_error.mean(dim=-1)
                else:
                    mse = squared_error.masked_fill(~mask, 0).sum(dim=-1) / mask.sum(dim=-1)
                rmsd = mse.sqrt().mean()
                lddt = torch.tensor(0.0, device=self.device)
                clash = torch.tensor(0.0, device=self.device)

            total_rmsd += float(rmsd) * batch_size
            total_lddt += float(lddt) * batch_size
            total_clash += float(clash) * batch_size
            num_structures += batch_size

            if (batch_idx % self.log_every) == 0:
                logger.info(f"Val Batch {batch_idx}/{num_batches}")

        if not num_structures:
            raise ValueError("Validation contained no structures")
        return {
            "val_rmsd": total_rmsd / num_structures,
            "val_lddt": total_lddt / num_structures,
            "val_clash": total_clash / num_structures,
        }


    def _model_accepts_mask(self) -> bool:
        return True

    def state_dict(self) -> dict:
        """Return the scaler, scheduler and best validation metric."""
        state = {}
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
        if "best_val_metric" in state:
            self.best_val_metric = float(state["best_val_metric"])
        if self.scheduler is not None and "scheduler_state_dict" in state:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])
        if "scaler_state_dict" in state and state["scaler_state_dict"] is not None:
            try:
                self.scaler.load_state_dict(state["scaler_state_dict"])
            except Exception:
                logger.warning("Failed to load scaler state_dict into TrainingPipeline.")
