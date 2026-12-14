from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
from .preprocessing import gradient_fields


@dataclass(frozen=True)
class FeatureDiagnostics:
    edge_pixels: int
    peak_count: int
    selected_points: int
    occupied_cells: int
    total_cells: int
    magnitude_p50: float
    magnitude_p95: float


def extract_gradient_points(image: np.ndarray, max_points: int = 1200,
                            edge_threshold: float = 0.12,
                            blur_sigma: float = 1.0,
                            return_diagnostics: bool = False):
    """Extract spatially distributed edge points and their gradient angles."""
    if max_points < 1:
        raise ValueError("max_points deve ser pelo menos 1.")
    if not 0.0 <= edge_threshold <= 1.0:
        raise ValueError("edge_threshold deve estar entre 0 e 1.")
    mag, angle = gradient_fields(image, blur_sigma=blur_sigma)
    mask = (mag >= edge_threshold).astype(np.uint8)
    # Non-maximum suppression makes the model less redundant.
    dilated = cv2.dilate(mag, np.ones((3, 3), np.uint8))
    peaks = (mag >= dilated - 1e-6) & (mask > 0)
    ys, xs = np.where(peaks)
    edge_pixels = int(mask.sum())
    if len(xs) == 0:
        raise ValueError("Nenhuma borda significativa encontrada na ROI. Ajuste edge_threshold ou a imagem.")
    strengths = mag[ys, xs]
    order = np.argsort(strengths)[::-1][:max_points]
    xs, ys, strengths = xs[order], ys[order], strengths[order]
    angles = angle[ys, xs]
    # Normalize weights to avoid a few very strong edges dominating the score.
    weights = np.clip(strengths, 0.15, 1.0)
    result = (xs.astype(np.float32), ys.astype(np.float32), angles.astype(np.float32), weights.astype(np.float32))
    if not return_diagnostics:
        return result
    grid_y = np.minimum((ys * 4) // max(1, mag.shape[0]), 3)
    grid_x = np.minimum((xs * 4) // max(1, mag.shape[1]), 3)
    diagnostics = FeatureDiagnostics(
        edge_pixels=edge_pixels, peak_count=int(len(strengths)), selected_points=int(len(xs)),
        occupied_cells=int(np.unique(grid_y * 4 + grid_x).size), total_cells=16,
        magnitude_p50=float(np.percentile(mag, 50)), magnitude_p95=float(np.percentile(mag, 95)),
    )
    return (*result, diagnostics)
