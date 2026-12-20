import torch
import torch.nn as nn
import torch.nn.functional as F

from upscaler.data.preparation import ATOM_NAME_MAP
from upscaler.model.encoders import ATOM_TYPE_MAP
from upscaler.utils.contacts import (VDW_RADII_TENSOR, clash_per_structure, distances,
                                     pair_chunks, peptide_lengths)


class FAPELoss(nn.Module):
    """
    Frame-Aligned Point Error (FAPE) Loss.
    """
    def __init__(self, clash_weight=0.05, physics_weight=0.0, clamp_dist=30.0,
                 physics_tolerance=0.03):
        super().__init__()
        self.clash_weight = clash_weight
        self.physics_weight = physics_weight
        self.clamp_dist = clamp_dist
        self.physics_tolerance = physics_tolerance
        # Вспомогательные компоненты.
        self.clash_loss_fn = ClashLoss()
        self.physics_loss_fn = PhysicsLoss()

    def forward(self, pred_data, true_data):
        """
        Args:
            pred_data (dict): 'rots', 'trans', 'coords', 'mask', 'res_mask'
            true_data (dict): 'rots', 'trans', 'coords', 'atom_types',
                              'atom_names', 'res_map', 'res_chain'
        """
        valid = pred_data.get('res_mask')
        target = true_data.get('target_res_mask')
        if target is not None:
            valid = target if valid is None else valid & target
        fape_loss = self.compute_fape(
            (pred_data['rots'], pred_data['trans']),
            (true_data['rots'], true_data['trans']),
            res_mask=valid,
        )

        clash_loss = self.clash_loss_fn(
            pred_data['coords'],
            true_data['atom_types'],
            res_map=true_data.get('res_map'),
            res_chain=true_data.get('res_chain'),
            mask=pred_data.get('mask'),
            peptide_bond_index=true_data.get('peptide_bond_index'),
            clash_exclusions=true_data.get('clash_exclusions'),
        ) if self.clash_weight else fape_loss.new_zeros(())
        # Физический компонент можно отключить нулевым весом; тогда расчёт
        # пропускается, чтобы 0 * NaN не загрязнял loss.
        physics_loss = pred_data['coords'].new_zeros(())
        if self.physics_weight != 0.0:
            physics_loss = self.physics_loss_fn(
                pred_data['coords'],
                true_data['atom_types'],
                atom_names=true_data.get('atom_names'),
                res_map=true_data.get('res_map'),
                res_chain=true_data.get('res_chain'),
                mask=pred_data.get('mask'),
                peptide_bond_index=true_data.get('peptide_bond_index'),
                expected_length=true_data.get('peptide_bond_length', 1.33),
                tolerance=self.physics_tolerance,
                reference_coords=true_data.get('coords'),
                reference_mask=true_data.get('target_mask'),
            )

        total_loss = fape_loss + \
                     self.clash_weight * clash_loss + \
                     self.physics_weight * physics_loss

        metrics = {
            'fape': fape_loss.detach(),
            'clash': clash_loss.detach(),
            'physics': physics_loss.detach(),
            'total': total_loss.detach()
        }
        
        return total_loss, metrics

    def compute_fape(self, pred_frames, true_frames, res_mask=None, eps=1e-8):
        """CA-FAPE: ошибка предсказанных позиций CA-атомов (= translations
        фреймов) в локальных системах координат каждого residue.

        Тензор-память: ``[B, N_res, N_res, 3]`` вместо ``[B, N_res, N_atoms, 3]``.
        Для N_atoms ≫ N_res это разница в десятки раз: на длинных белках
        полная all-atom версия упирается в OOM.
        """
        def local(frames):
            rot, pos = frames
            diff = pos[:, None] - pos[:, :, None]
            return torch.einsum('bijc,bick->bijk', diff, rot)

        delta = local(pred_frames) - local(true_frames)
        error = (delta.square().sum(-1) + eps).sqrt().clamp_max(self.clamp_dist)
        if res_mask is None:
            return error.mean()
        pairs = res_mask[:, :, None].bool() & res_mask[:, None, :].bool()
        numerator = error.masked_fill(~pairs, 0.).sum((1, 2))
        return (numerator / pairs.sum((1, 2)).clamp_min(1)).mean()


class ClashLoss(nn.Module):
    def forward(self, coords, atom_types, vdw_radii=VDW_RADII_TENSOR, res_map=None,
                res_chain=None, mask=None, eps=1e-8, chunk_size=256, *,
                peptide_bond_index=None, clash_exclusions=None):
        return clash_per_structure(coords, atom_types, mask=mask, res_map=res_map,
                                   peptide_bond_index=peptide_bond_index,
                                   clash_exclusions=clash_exclusions, radii=vdw_radii,
                                   chunk_size=chunk_size).mean()


class PhysicsLoss(nn.Module):
    def forward(self, coords, atom_types, atom_names=None, res_map=None, res_chain=None,
                mask=None, expected_length=1.33, tolerance=.03, eps=1e-8, *,
                peptide_bond_index=None, reference_coords=None, reference_mask=None):
        if peptide_bond_index is None:
            return coords.new_zeros(())
        length, valid = peptide_lengths(coords, peptide_bond_index, mask)
        if tolerance <= 0:
            raise ValueError('tolerance must be positive')
        if not valid.any():
            return coords.new_zeros(())
        # Supervise the bond length against the high-resolution reference when
        # available.  Canonical 1.33 Å remains the inference/no-target fallback.
        target_length = torch.full_like(length, float(expected_length))
        if reference_coords is not None:
            target_length, target_valid = peptide_lengths(reference_coords, peptide_bond_index,
                                                          reference_mask)
            valid = valid & target_valid
            if not valid.any():
                return coords.new_zeros(())
        # Smooth-L1: гладкий градиент без мёртвой зоны relu(abs(error) - tolerance).
        penalty = F.smooth_l1_loss(
            length,
            target_length.detach(),
            beta=tolerance,
            reduction='none',
        ).clamp_max(10.)
        count = valid.sum(-1)
        per_sample = penalty.masked_fill(~valid, 0.).sum(-1) / count.clamp_min(1)
        return per_sample.sum() / (count > 0).sum().clamp_min(1)


class LddtLoss(nn.Module):
    """Differentiable, piecewise linear proxy. Use QualityMetrics for exact thresholds."""
    def forward(self, pred_coords, true_coords, cutoff=15., eps=1e-8, mask=None,
                res_map=None, width=.1):
        if width <= 0:
            raise ValueError('width must be positive')
        if mask is None:
            mask = torch.ones_like(pred_coords[..., 0], dtype=torch.bool)
        loss = pred_coords.new_zeros(len(mask))
        counts = loss.clone()
        for rows, valid in pair_chunks(mask, res_map):
            ref = distances(true_coords[:, rows], true_coords)
            valid &= ref < cutoff
            diff = (distances(pred_coords[:, rows], pred_coords) - ref).abs()
            penalty = sum(((diff - tol) / width + .5).clamp(0, 1)
                          for tol in (.5, 1., 2., 4.)) / 4
            loss = loss + penalty.masked_fill(~valid, 0).sum((1, 2))
            counts += valid.sum((1, 2))
        return (loss / counts.clamp_min(1)).mean()


class RmsdLoss(nn.Module):
    """Unaligned coordinate RMSD with equal weight per structure."""
    def forward(self, pred_coords, true_coords, mask=None):
        diff = pred_coords - true_coords
        if mask is None:
            mask = torch.ones_like(diff[..., 0], dtype=torch.bool)
        norm = diff.masked_fill(~mask[..., None], 0.).flatten(1).norm(dim=1)
        return (norm / mask.sum(1).clamp_min(1).sqrt()).mean()


ProteinUpscalingLoss = FAPELoss
