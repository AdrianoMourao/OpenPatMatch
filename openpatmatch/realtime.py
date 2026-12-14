from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .matcher import Match, PatternMatcher
from .pattern_model import PatternModel


@dataclass(frozen=True)
class RealtimeResult:
    matches: list[Match]
    mode: str
    elapsed_ms: float


class RealtimePatternTracker:
    """Independent acquire-then-refine controller for sequential video frames."""

    def __init__(self, matcher: PatternMatcher, model: PatternModel, *,
                 angle_range=(-180.0, 180.0), angle_step=5.0,
                 scale_range=(0.85, 1.15), scale_step=0.05,
                 score_threshold=0.45, max_matches=1,
                 refine_position_radius=36.0, refine_angle_radius=4.0,
                 refine_scale_radius=0.04):
        self.matcher = matcher
        self.model = model
        self.search_options = dict(
            angle_range=angle_range, angle_step=angle_step,
            scale_range=scale_range, scale_step=scale_step,
            score_threshold=score_threshold, max_matches=max_matches,
        )
        self.refine_options = dict(
            position_radius=refine_position_radius, angle_radius=refine_angle_radius,
            scale_radius=refine_scale_radius, score_threshold=score_threshold,
            max_matches=1,
        )
        self.last_match: Match | None = None

    def reset(self) -> None:
        self.last_match = None

    def process(self, frame: np.ndarray) -> RealtimeResult:
        start = time.perf_counter()
        if self.last_match is None:
            mode = "aquisição"
            matches = self.matcher.find(frame, self.model, **self.search_options)
        else:
            mode = "refinamento local"
            matches = self.matcher.find_near(frame, self.model, self.last_match, **self.refine_options)
        self.last_match = matches[0] if matches else None
        return RealtimeResult(matches=matches, mode=mode,
                              elapsed_ms=(time.perf_counter() - start) * 1000.0)
