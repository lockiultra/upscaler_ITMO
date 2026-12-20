import torch
import torch.nn as nn
from invariant_point_attention import InvariantPointAttention

from upscaler.model.encoders import ProteinEncoder
from upscaler.model.layers import LocalRefinementBlock, FrameUpdateHead
from upscaler.model.geometric import rots_from_vec, apply_frames


class MultiScaleProteinUpscaler(nn.Module):
    """Rigid refinement in residue frames. Only invariant scalars enter IPA."""

    def __init__(self, num_iterations=3, pair_dim=32):
        super().__init__()
        self.encoder = ProteinEncoder()
        self.num_iterations = num_iterations
        irreps = self.encoder.irreps_out
        self.local_blocks = nn.ModuleList([
            LocalRefinementBlock(irreps, radius=radius, k=k)
            for radius, k in zip((5., 7.5, 10., 12.5, 15.), (4, 8, 12, 16, 20))
        ])
        dim = irreps.num_irreps
        self.single_norm = nn.LayerNorm(dim)
        self.pair_proj = nn.Linear(4, pair_dim)
        self.ipa_blocks = nn.ModuleList([
            InvariantPointAttention(dim=dim, heads=8, scalar_key_dim=dim // 8,
                                    scalar_value_dim=dim // 8, point_key_dim=4,
                                    point_value_dim=4, pairwise_repr_dim=pair_dim)
            for _ in range(4)
        ])
        self.update_head = FrameUpdateHead(d_model=dim)

    def forward(self, batch):
        device = self.pair_proj.weight.device
        required = ('coords_bad', 'atom_types', 'residue_types', 'mask', 'res_map',
                    'res_mask', 'rots_bad', 'trans_bad')
        missing = set(required).difference(batch)
        if missing:
            raise ValueError(f'Missing model inputs: {sorted(missing)}')
        xyz, elements, types, mask, mapping, valid, rotations, translations = (
            batch[k].to(device) for k in required)
        b, a = mask.shape
        r = valid.size(1)
        if (xyz.shape != (b, a, 3) or rotations.shape != (b, r, 3, 3)
                or translations.shape != (b, r, 3) or valid.shape != (b, r)
                or any(x.shape != mask.shape for x in (elements, types, mapping))
                or mask.dtype != torch.bool or valid.dtype != torch.bool
                or not valid.any(1).all() or not mask.any(1).all()):
            raise ValueError('Invalid atom/residue shapes or empty input')
        mapping = mapping.masked_fill(~mask, 0)
        if ((mapping < 0) | (mapping >= r)).any() or (mask & ~valid.gather(1, mapping)).any():
            raise ValueError('Invalid res_map for an input atom')

        # Do not run geometric kernels, e3nn or the IPA dependency in half precision.
        amp = device.type == 'cuda' and torch.is_autocast_enabled()
        with torch.autocast(device_type=device.type, enabled=False):
            eye = torch.eye(3, device=device)
            rot0 = torch.where(valid[..., None, None], rotations.float(), eye)
            trans0 = translations.float().masked_fill(~valid[..., None], 0.)
            xyz = xyz.float().masked_fill(~mask[..., None], 0.)
            center = trans0.sum(1, keepdim=True) / valid.sum(1)[:, None, None]
            rot, trans = rot0, (trans0 - center).masked_fill(~valid[..., None], 0.)
            atom_feats = self.encoder(xyz, elements, types, mask=mask)
            pooled = self._pool_atom_feats_to_res(atom_feats, mapping, valid, mask)
            for _ in range(self.num_iterations):
                features = pooled
                for block in self.local_blocks:
                    features = features + block(features, trans, mask=valid)
                single = self.single_norm(self.encoder.invariant_channels(features))
                # R_i^T (t_j - t_i) is invariant under any common rigid transform.
                diff = trans[:, None] - trans[:, :, None]
                local = torch.einsum('bijc,bick->bijk', diff, rot)
                pairs = torch.cat((local, diff.norm(dim=-1, keepdim=True)), dim=-1)
                with torch.autocast('cuda', enabled=amp):
                    pairs = self.pair_proj(pairs / 10.).float()
                for ipa in self.ipa_blocks:
                    # IPA 0.2.2 uses row vectors, unlike our column-vector convention.
                    update = ipa(single, pairs, rotations=rot.transpose(-1, -2),
                                 translations=trans, mask=valid)
                    single = (single + update).masked_fill(~valid[..., None], 0.)
                with torch.autocast('cuda', enabled=amp):
                    dr, dt = self.update_head(single)
                trans = apply_frames(rot, trans, dt.float()).masked_fill(~valid[..., None], 0.)
                rot = torch.where(valid[..., None, None], rot @ rots_from_vec(dr.float()), eye)

            trans = (trans + center).masked_fill(~valid[..., None], 0.)
            # Direct indexing avoids a [B, A, R, 3, 3] gather gradient.
            idx = (torch.arange(b, device=device)[:, None], mapping)
            local = torch.einsum('...ji,...j->...i', rot0[idx], xyz - trans0[idx])
            coords = apply_frames(rot[idx], trans[idx], local).masked_fill(~mask[..., None], 0.)
            return dict(rots=rot, trans=trans, coords=coords, res_mask=valid, mask=mask)

    @staticmethod
    def _pool_atom_feats_to_res(features, mapping, valid, mask):
        b, r = valid.shape
        pooled = features.new_zeros(b, r, features.size(-1))
        count = features.new_zeros(b, r, 1)
        pooled.scatter_add_(1, mapping[..., None].expand_as(features), features * mask[..., None])
        count.scatter_add_(1, mapping[..., None], mask[..., None].to(features.dtype))
        return pooled / count.clamp_min(1)


ProteinUpscaler = MultiScaleProteinUpscaler
