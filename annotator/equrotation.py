"""Nearest-neighbour ERP reprojection for BCHW tensors. Angles are in degrees."""
import math
import torch


def Rot_Equirect(src, rotation=(0, 0, 0), device=None):
    if src.ndim != 4:
        raise ValueError("Expected a BCHW tensor")
    h, w = src.shape[-2:]
    x, y, z = map(math.radians, rotation)
    sx, sy, sz = math.sin(x), math.sin(y), math.sin(z)
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    # Inverse-map output pixel centres with R^T, R = Rx @ Ry @ Rz.
    # Keep geometry in float32 even during mixed-precision diffusion.
    rows = torch.arange(h, device=src.device, dtype=torch.float32)[:, None]
    cols = torch.arange(w, device=src.device, dtype=torch.float32)[None, :]
    lat = (0.5 - (rows + 0.5) / h) * math.pi
    lon = ((cols + 0.5) / w - 0.5) * (2 * math.pi)
    a, b, c = lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()
    b, c = cx * b + sx * c, -sx * b + cx * c
    a, c = cy * a - sy * c, sy * a + cy * c
    a, b = cz * a + sz * b, -sz * a + cz * b
    lon, lat = torch.atan2(b, a), torch.asin(c.clamp(-1, 1))
    j = ((lon / (2 * math.pi) + 0.5) * w).floor().long().remainder(w)
    i = ((0.5 - lat / math.pi) * h).floor().long().clamp(0, h - 1)
    return src[:, :, i, j]
