from __future__ import annotations
import numpy as np


def suppress_nearby(matches, min_distance: float):
    """Greedy NMS on match centers; matches must expose x, y and score."""
    ordered = sorted(matches, key=lambda m: m.score, reverse=True)
    kept = []
    d2 = float(min_distance) ** 2
    for candidate in ordered:
        if all((candidate.x - old.x) ** 2 + (candidate.y - old.y) ** 2 >= d2 for old in kept):
            kept.append(candidate)
    return kept
