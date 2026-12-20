import torch

from upscaler.data.align import kabsch_superimpose
from upscaler.data.preparation import ATOM_NAME_MAP
from upscaler.utils.contacts import (VDW_RADII_TENSOR, clash_per_structure, distances,
                                     pair_chunks, peptide_lengths)


class QualityMetrics:
    def __init__(self, device='cpu'):
        self.device = device
        self.vdw_radii = VDW_RADII_TENSOR.to(device)

    @staticmethod
    def compute_rmsd(pred_coords, true_coords, eps=1e-8, mask=None):
        """Kabsch per structure. The origin is not a padding sentinel."""
        if mask is None:
            mask = torch.ones_like(pred_coords[..., 0], dtype=torch.bool)
        values = []
        for pred, true, valid in zip(pred_coords, true_coords, mask.bool()):
            if valid.any():
                _, rmsd, _, _ = kabsch_superimpose(true[valid].detach().double().cpu().numpy(),
                                                  pred[valid].detach().double().cpu().numpy())
                values.append(rmsd)
        return pred_coords.new_tensor(values or [0.]).mean()

    @staticmethod
    def compute_lddt(pred_coords, true_coords, cutoff=15., eps=1e-8, mask=None, res_map=None):
        """Matched-atom proxy. Pass res_map to exclude intra-residue distances."""
        if mask is None:
            mask = torch.ones_like(pred_coords[..., 0], dtype=torch.bool)
        scores = pred_coords.new_zeros(len(mask))
        counts = scores.clone()
        for rows, valid in pair_chunks(mask, res_map):
            ref = distances(true_coords[:, rows], true_coords)
            valid &= ref < cutoff
            diff = (distances(pred_coords[:, rows], pred_coords) - ref).abs()
            scores += sum(((diff < t) & valid).sum((1, 2)) for t in (.5, 1., 2., 4.)) / 4
            counts += valid.sum((1, 2))
        return (scores / counts.clamp_min(1)).mean()

    def compute_clash_score(self, coords, atom_types, eps=1e-8, mask=None, *, res_map=None,
                            peptide_bond_index=None, clash_exclusions=None, threshold=.4):
        return clash_per_structure(coords, atom_types, mask=mask, res_map=res_map,
                                   peptide_bond_index=peptide_bond_index, threshold=threshold,
                                   clash_exclusions=clash_exclusions, radii=self.vdw_radii).mean()

    def evaluate(self, coords, batch):
        """One structure, on the same target support for baseline and predictions."""
        if len(coords) != 1:
            raise ValueError('evaluate expects a single structure')
        target = batch['coords_good']
        valid = batch.get('mask', torch.ones_like(batch['atom_types'], dtype=torch.bool))
        matched = valid & batch.get('target_mask', valid)
        mapping = batch.get('res_map')
        edges = batch.get('peptide_bond_index')
        result = {
            'rmsd': float(self.compute_rmsd(coords, target, mask=matched)),
            'lddt': float(self.compute_lddt(coords, target, mask=matched, res_map=mapping)),
            'clash': float(self.compute_clash_score(coords, batch['atom_types'], mask=valid,
                           res_map=mapping, peptide_bond_index=edges,
                           clash_exclusions=batch.get('clash_exclusions'))),
        }
        if 'atom_names' in batch:
            names = batch['atom_names']
            ca = matched & (names == ATOM_NAME_MAP['CA'])
            backbone = matched & torch.isin(names, names.new_tensor([ATOM_NAME_MAP[k] for k in ('N','CA','C','O')]))
            result['rmsd_ca'] = float(self.compute_rmsd(coords, target, mask=ca))
            result['rmsd_backbone'] = float(self.compute_rmsd(coords, target, mask=backbone))
            result['lddt_ca'] = float(self.compute_lddt(coords[ca][None], target[ca][None]))
        if edges is not None:
            lengths, present = peptide_lengths(coords, edges, valid)
            if present.any():
                result['peptide_mae'] = float((lengths[present] - 1.33).abs().mean())
        return result
