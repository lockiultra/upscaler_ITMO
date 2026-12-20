"""Shared, input-defined contact topology for losses and validation proxies."""
import torch

from upscaler.model.encoders import ATOM_TYPE_MAP

VDW_RADII_ANGSTROM = {
    'C': 1.7, 'N': 1.55, 'O': 1.52, 'S': 1.8, 'H': 1.2, 'P': 1.8,
    'SE': 1.9, 'FE': 2.0, 'ZN': 2.1, 'MG': 1.73, 'CA': 1.75, 'MN': 2.0,
    'CU': 1.89, 'NI': 1.84, 'CO': 1.8, 'CL': 1.75, 'BR': 1.85, 'I': 1.98, 'F': 1.47
}
VDW_RADII_TENSOR = torch.tensor([VDW_RADII_ANGSTROM.get(k, 0.) for k in ATOM_TYPE_MAP])


def distances(x, y):
    # Avoid cancellation at large absolute coordinates, including exact collisions.
    return torch.cdist(x, y, compute_mode='donot_use_mm_for_euclid_dist')


def pair_chunks(mask, res_map=None, chunk_size=256):
    """One triangle, excluding padding and rigid intra-residue distances."""
    indices = torch.arange(mask.size(1), device=mask.device)
    for start in range(0, mask.size(1), chunk_size):
        rows = slice(start, start + chunk_size)
        valid = mask[:, rows, None] & mask[:, None, :]
        valid &= indices[rows, None] < indices[None, :]
        if res_map is not None:
            valid &= res_map[:, rows, None] != res_map[:, None, :]
        yield rows, valid


def clash_per_structure(coords, atom_types, *, mask=None, res_map=None, peptide_bond_index=None,
                        clash_exclusions=None, radii=VDW_RADII_TENSOR, chunk_size=256,
                        threshold=None):
    """Continuous overlap per atom or count above threshold per atom (not MolProbity)."""
    radii = radii.to(coords.device)[atom_types]
    valid = radii > 0
    if mask is not None:
        valid &= mask
    total = coords.new_zeros(coords.size(0))
    for rows, allowed in pair_chunks(valid, res_map, chunk_size):
        for edges in (peptide_bond_index, clash_exclusions):
            if edges is not None and edges.numel():
                i, j = edges.sort(-1).values.unbind(-1)
                batch, edge = ((i >= rows.start) & (i < rows.stop)).nonzero(as_tuple=True)
                allowed[batch, i[batch, edge] - rows.start, j[batch, edge]] = False
        overlap = radii[:, rows, None] + radii[:, None, :] - distances(coords[:, rows], coords)
        values = overlap.relu() if threshold is None else (overlap >= threshold).float()
        total = total + values.masked_fill(~allowed, 0.).sum((-1, -2))
    return total / valid.sum(-1).clamp_min(1)


def peptide_lengths(coords, edges, mask=None):
    """Padded [B,E,2] C,N atom indices; never infer edges from predicted distances."""
    i, j = edges.unbind(-1)
    valid = (i >= 0) & (j >= 0)
    i, j = i.clamp_min(0), j.clamp_min(0)
    if mask is not None:
        valid &= mask.gather(1, i) & mask.gather(1, j)
    batch = torch.arange(len(coords), device=coords.device)[:, None]
    return (coords[batch, i] - coords[batch, j]).norm(dim=-1), valid
