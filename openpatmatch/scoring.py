from __future__ import annotations
import cv2
import numpy as np


def orientation_response_maps(image: np.ndarray, bins: int = 16, blur_sigma: float = 1.0):
    """Build soft *unsigned* orientation channels weighted by edge strength.

    An image edge has no intrinsic polarity: its gradient changes by pi when
    contrast is inverted.  Treating orientation modulo pi therefore makes the
    descriptor insensitive to that common acquisition change while preserving
    its geometric direction.
    """
    from .preprocessing import gradient_fields
    mag, angle = gradient_fields(image, blur_sigma=blur_sigma)
    centers = np.arange(bins, dtype=np.float32) * (2.0 * np.pi / bins)
    maps = []
    # A broad cosine response makes matching tolerant to small edge-angle changes.
    for center in centers:
        delta = angle - center
        affinity = np.abs(np.cos(delta)) ** 4
        maps.append((mag * affinity).astype(np.float32))
    return maps


def build_transformed_templates(model, angle_deg: float, scale: float, bins: int):
    """Create sparse orientation templates around transformed model center."""
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    xx = model.x - model.center_x
    yy = model.y - model.center_y
    tx = scale * (c * xx - s * yy)
    ty = scale * (s * xx + c * yy)
    min_x, min_y = int(np.floor(tx.min())), int(np.floor(ty.min()))
    max_x, max_y = int(np.ceil(tx.max())), int(np.ceil(ty.max()))
    # Keep some padding so the response map center corresponds to model center.
    pad = 2
    tw, th = max_x - min_x + 1 + 2 * pad, max_y - min_y + 1 + 2 * pad
    px = np.rint(tx - min_x + pad).astype(int)
    py = np.rint(ty - min_y + pad).astype(int)
    transformed_angles = (model.angle + a) % (2.0 * np.pi)
    bin_width = 2.0 * np.pi / bins
    # Split a point between its neighbouring circular channels rather than
    # snapping it to one channel.  This removes discontinuities at bin edges.
    bin_position = transformed_angles / bin_width
    bin_low = np.floor(bin_position).astype(int) % bins
    bin_fraction = bin_position - np.floor(bin_position)
    bin_high = (bin_low + 1) % bins
    templates = []
    for b in range(bins):
        t = np.zeros((th, tw), np.float32)
        low_idx = np.where(bin_low == b)[0]
        if low_idx.size:
            np.add.at(t, (py[low_idx], px[low_idx]),
                      model.weight[low_idx] * (1.0 - bin_fraction[low_idx]))
        high_idx = np.where(bin_high == b)[0]
        if high_idx.size:
            np.add.at(t, (py[high_idx], px[high_idx]),
                      model.weight[high_idx] * bin_fraction[high_idx])
        templates.append(t)
    # Top-left of the template canvas in coordinates relative to transformed center.
    offset_x = min_x - pad
    offset_y = min_y - pad
    return templates, float(model.weight.sum()), offset_x, offset_y
