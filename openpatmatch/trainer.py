from __future__ import annotations
import numpy as np
from .feature_extractor import extract_gradient_points
from .pattern_model import PatternModel
from .preprocessing import to_gray


class PatternTrainer:
    def __init__(self, max_points: int = 1200, edge_threshold: float = 0.12,
                 blur_sigma: float = 1.0):
        self.max_points = max_points
        self.edge_threshold = edge_threshold
        self.blur_sigma = blur_sigma
        self.last_diagnostics = None

    def train(self, image: np.ndarray, roi: tuple[int, int, int, int] | None = None,
              name: str = "pattern") -> PatternModel:
        gray = to_gray(image)
        if roi is None:
            x0, y0, x1, y1 = 0, 0, gray.shape[1], gray.shape[0]
        else:
            x0, y0, x1, y1 = map(int, roi)
            if x0 < 0 or y0 < 0 or x1 > gray.shape[1] or y1 > gray.shape[0] or x1 <= x0 or y1 <= y0:
                raise ValueError("ROI inválida. Use (x0, y0, x1, y1) dentro da imagem.")
        patch = gray[y0:y1, x0:x1]
        xs, ys, angles, weights, diagnostics = extract_gradient_points(
            patch, max_points=self.max_points,
            edge_threshold=self.edge_threshold, blur_sigma=self.blur_sigma,
            return_diagnostics=True)
        self.last_diagnostics = diagnostics
        h, w = patch.shape
        return PatternModel(w, h, (w - 1) / 2.0, (h - 1) / 2.0,
                            xs, ys, angles, weights, name)
