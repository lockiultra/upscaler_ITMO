"""Rigid transforms use column vectors: world = R @ local + t."""
import torch


def _promote(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def frames_from_bb_coords(n_coords, ca_coords, c_coords, eps=1e-5, *, return_mask=False):
    """Reject undefined frames by default. Masked callers must discard invalid rows."""
    n, ca, c = map(_promote, (n_coords, ca_coords, c_coords))
    x, y = c - ca, n - ca
    xlen = x.norm(dim=-1, keepdim=True)
    e1 = x / xlen.clamp_min(eps)
    normal = torch.cross(e1, y, dim=-1)
    height = normal.norm(dim=-1, keepdim=True)
    valid = (xlen > eps) & (height > eps * y.norm(dim=-1, keepdim=True).clamp_min(1))
    valid = valid.squeeze(-1) & torch.isfinite(xlen + height).squeeze(-1)
    e3 = normal / height.clamp_min(eps)
    e2 = torch.cross(e3, e1, dim=-1)
    rot = torch.stack((e1, e2, e3), dim=-1)
    if return_mask:
        eye = torch.eye(3, device=rot.device, dtype=rot.dtype)
        return (torch.where(valid[..., None, None], rot, eye),
                torch.where(valid[..., None], ca, 0.), valid)
    if not valid.all():
        raise ValueError('Degenerate or non-finite N/CA/C frame')
    return rot, ca


def invert_frames(rots, trans):
    inv = rots.transpose(-1, -2)
    return inv, -torch.einsum('...ij,...j->...i', inv, trans)


def apply_frames(rots, trans, coords):
    return torch.einsum('...ij,...j->...i', rots, coords) + trans


def rots_from_vec(vec, eps=1e-4):
    """Rodrigues with a stable half-angle coefficient, including at zero."""
    with torch.autocast(device_type=vec.device.type, enabled=False):
        vec = _promote(vec)
        x, y, z = vec.unbind(-1)
        zero = torch.zeros_like(x)
        k = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
        theta = vec.norm(dim=-1)[..., None, None]
        small = theta < eps
        safe = torch.where(small, 1., theta)
        a = torch.where(small, 1 - theta.square() / 6, safe.sin() / safe)
        b = torch.where(small, .5 - theta.square() / 24, 2 * ((safe / 2).sin() / safe).square())
        return torch.eye(3, dtype=vec.dtype, device=vec.device) + a * k + b * (k @ k)
