from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

from .nms import suppress_nearby
from .pattern_model import PatternModel
from .scoring import build_transformed_templates, orientation_response_maps


@dataclass
class Match:
    x: float
    y: float
    angle: float
    scale: float
    score: float


class PatternMatcher:
    """Gradient-orientation matcher with optional coarse-to-fine search."""

    def __init__(self, bins: int = 16, blur_sigma: float = 1.0):
        if bins < 4:
            raise ValueError("bins deve ser pelo menos 4.")
        if blur_sigma < 0:
            raise ValueError("blur_sigma não pode ser negativo.")
        self.bins = bins
        self.blur_sigma = blur_sigma

    @staticmethod
    def _subpixel_peak(score_map: np.ndarray, x: int, y: int) -> tuple[float, float]:
        """Quadratically refine a local maximum, limited to its 3x3 cell."""
        if x == 0 or y == 0 or x >= score_map.shape[1] - 1 or y >= score_map.shape[0] - 1:
            return 0.0, 0.0
        center = float(score_map[y, x])

        def offset(before: float, after: float) -> float:
            denominator = before - 2.0 * center + after
            if denominator >= -1e-9:
                return 0.0
            return float(np.clip(0.5 * (before - after) / denominator, -1.0, 1.0))

        return (offset(float(score_map[y, x - 1]), float(score_map[y, x + 1])),
                offset(float(score_map[y - 1, x]), float(score_map[y + 1, x])))

    @staticmethod
    def _local_peaks(score_map: np.ndarray, threshold: float, limit: int):
        dilated = cv2.dilate(score_map, np.ones((5, 5), np.uint8))
        ys, xs = np.where((score_map >= dilated - 1e-7) & (score_map >= threshold))
        if not len(xs):
            return ()
        values = score_map[ys, xs]
        if len(values) > limit:
            selected = np.argpartition(values, -limit)[-limit:]
            selected = selected[np.argsort(values[selected])[::-1]]
        else:
            selected = np.argsort(values)[::-1]
        return ((int(xs[i]), int(ys[i]), float(values[i])) for i in selected)

    def _score_map(self, response_maps, templates, total_weight: float) -> np.ndarray:
        height, width = response_maps[0].shape
        th, tw = templates[0].shape
        if th > height or tw > width:
            return np.empty((0, 0), np.float32)
        score_map = np.zeros((height - th + 1, width - tw + 1), np.float32)
        for channel, template in zip(response_maps, templates):
            if np.any(template):
                score_map += cv2.matchTemplate(channel, template, cv2.TM_CCORR)
        return score_map / max(total_weight, 1e-6)

    def _exhaustive_search(self, response_maps, model, angles, scales, score_threshold, max_matches):
        candidates: list[Match] = []
        for scale in scales:
            for angle in angles:
                templates, total_weight, off_x, off_y = build_transformed_templates(
                    model, float(angle), float(scale), self.bins)
                score_map = self._score_map(response_maps, templates, total_weight)
                if not score_map.size:
                    continue
                for x, y, score in self._local_peaks(score_map, score_threshold, max_matches * 3):
                    dx, dy = self._subpixel_peak(score_map, x, y)
                    candidates.append(Match(x + dx - off_x, y + dy - off_y,
                                            float(angle), float(scale), score))
        return candidates

    def _coarse_candidates(self, image, model, angles, scales, min_distance, max_matches, pyramid_scale):
        """Score all hypotheses cheaply and retain spatially distinct maxima."""
        coarse = cv2.resize(image, None, fx=pyramid_scale, fy=pyramid_scale,
                            interpolation=cv2.INTER_AREA)
        response_maps = orientation_response_maps(coarse, self.bins, self.blur_sigma)
        candidates: list[Match] = []
        for scale in scales:
            for angle in angles:
                templates, total_weight, off_x, off_y = build_transformed_templates(
                    model, float(angle), float(scale) * pyramid_scale, self.bins)
                score_map = self._score_map(response_maps, templates, total_weight)
                if not score_map.size:
                    continue
                # Do not threshold here: a true pattern can score lower after downsampling.
                for x, y, score in self._local_peaks(score_map, -np.inf, 2):
                    candidates.append(Match(x - off_x, y - off_y, float(angle), float(scale), score))

        candidates = suppress_nearby(candidates, min_distance * pyramid_scale)
        candidates.sort(key=lambda match: match.score, reverse=True)
        return candidates[:max(24, max_matches * 10)]

    def _refine_candidates(self, response_maps, model, coarse_candidates, score_threshold, max_matches,
                           pyramid_scale, refinement_radius):
        """Rescore a small full-resolution window around each coarse maximum."""
        height, width = response_maps[0].shape
        candidates: list[Match] = []
        for coarse in coarse_candidates:
            templates, total_weight, off_x, off_y = build_transformed_templates(
                model, coarse.angle, coarse.scale, self.bins)
            th, tw = templates[0].shape
            if th > height or tw > width:
                continue

            predicted_x = coarse.x / pyramid_scale
            predicted_y = coarse.y / pyramid_scale
            desired_left = int(round(predicted_x + off_x - refinement_radius))
            desired_top = int(round(predicted_y + off_y - refinement_radius))
            left = min(max(0, desired_left), width - tw)
            top = min(max(0, desired_top), height - th)
            right = min(width, left + tw + 2 * refinement_radius)
            bottom = min(height, top + th + 2 * refinement_radius)
            local_maps = [channel[top:bottom, left:right] for channel in response_maps]
            score_map = self._score_map(local_maps, templates, total_weight)
            if not score_map.size:
                continue
            for x, y, score in self._local_peaks(score_map, score_threshold, max_matches * 3):
                dx, dy = self._subpixel_peak(score_map, x, y)
                candidates.append(Match(left + x + dx - off_x, top + y + dy - off_y,
                                        coarse.angle, coarse.scale, score))
        return candidates

    def find(self, image: np.ndarray, model: PatternModel,
             angle_range: tuple[float, float] = (-180.0, 180.0),
             angle_step: float = 5.0,
             scale_range: tuple[float, float] = (0.85, 1.15),
             scale_step: float = 0.05,
             score_threshold: float = 0.45,
             max_matches: int = 10,
             min_distance: float | None = None,
             use_pyramid: bool = True,
             pyramid_scale: float = 0.5,
             refinement_radius: int = 24) -> list[Match]:
        start = time.perf_counter()
        if image is None or image.size == 0:
            raise ValueError("Imagem de busca vazia.")
        if angle_step <= 0 or scale_step <= 0:
            raise ValueError("angle_step e scale_step devem ser positivos.")
        if angle_range[0] > angle_range[1] or scale_range[0] <= 0 or scale_range[0] > scale_range[1]:
            raise ValueError("Intervalos de ângulo ou escala inválidos.")
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold deve estar entre 0 e 1.")
        if max_matches < 1:
            raise ValueError("max_matches deve ser pelo menos 1.")
        if not 0.0 < pyramid_scale < 1.0:
            raise ValueError("pyramid_scale deve estar entre 0 e 1.")
        if refinement_radius < 1:
            raise ValueError("refinement_radius deve ser pelo menos 1.")

        angles = np.arange(angle_range[0], angle_range[1] + angle_step * 0.5, angle_step)
        scales = np.arange(scale_range[0], scale_range[1] + scale_step * 0.5, scale_step)
        response_maps = orientation_response_maps(image, self.bins, self.blur_sigma)
        if min_distance is None:
            min_distance = max(8.0, min(model.width, model.height) * 0.35)

        if use_pyramid and min(image.shape[:2]) >= 64:
            coarse = self._coarse_candidates(image, model, angles, scales, min_distance,
                                             max_matches, pyramid_scale)
            candidates = self._refine_candidates(response_maps, model, coarse, score_threshold,
                                                 max_matches, pyramid_scale, refinement_radius)
        else:
            candidates = self._exhaustive_search(response_maps, model, angles, scales,
                                                 score_threshold, max_matches)

        self.last_elapsed_ms = (time.perf_counter() - start) * 1000.0
        if not candidates:
            return []
        candidates = suppress_nearby(candidates, min_distance)
        candidates.sort(key=lambda match: match.score, reverse=True)
        return candidates[:max_matches]

    def find_near(self, image: np.ndarray, model: PatternModel, start_pose: Match,
                  position_radius: float = 36.0, angle_radius: float = 4.0,
                  scale_radius: float = 0.04, angle_step: float = 1.0,
                  scale_step: float = 0.02, score_threshold: float = 0.45,
                  max_matches: int = 1) -> list[Match]:
        """Refine a known pose in a local image window.

        This is the fast path for consecutive video frames.  It is deliberately
        independent from a global detector: callers must fall back to ``find``
        when this local search no longer finds the pattern.
        """
        if position_radius <= 0 or angle_radius < 0 or scale_radius < 0:
            raise ValueError("Os raios de refinamento são inválidos.")
        h, w = image.shape[:2]
        max_scale = max(0.01, start_pose.scale + scale_radius)
        half_extent = int(np.ceil(0.5 * np.hypot(model.width, model.height) * max_scale + position_radius + 3))
        center_x, center_y = int(round(start_pose.x)), int(round(start_pose.y))
        left, top = max(0, center_x - half_extent), max(0, center_y - half_extent)
        right, bottom = min(w, center_x + half_extent + 1), min(h, center_y + half_extent + 1)
        if right <= left or bottom <= top:
            return []
        local_matches = self.find(
            image[top:bottom, left:right], model,
            angle_range=(start_pose.angle - angle_radius, start_pose.angle + angle_radius),
            angle_step=angle_step,
            scale_range=(max(0.01, start_pose.scale - scale_radius), start_pose.scale + scale_radius),
            scale_step=scale_step, score_threshold=score_threshold,
            max_matches=max_matches, use_pyramid=False,
        )
        return [Match(match.x + left, match.y + top, match.angle, match.scale, match.score)
                for match in local_matches]
