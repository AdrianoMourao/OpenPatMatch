from __future__ import annotations
import cv2
import numpy as np


def draw_matches(image: np.ndarray, model, matches, color=(0, 220, 0)):
    out = image.copy()
    for m in matches:
        a = np.deg2rad(m.angle)
        c, s = np.cos(a), np.sin(a)
        corners = np.array([[0, 0], [model.width - 1, 0],
                            [model.width - 1, model.height - 1], [0, model.height - 1]], np.float32)
        corners -= np.array([model.center_x, model.center_y], np.float32)
        R = np.array([[c, -s], [s, c]], np.float32) * m.scale
        corners = corners @ R.T + np.array([m.x, m.y], np.float32)
        cv2.polylines(out, [np.round(corners).astype(np.int32)], True, color, 2, cv2.LINE_AA)
        cv2.circle(out, (int(round(m.x)), int(round(m.y))), 4, (0, 0, 255), -1)
        label = f"{m.score:.3f} | {m.angle:.1f} deg | x{m.scale:.2f}"
        cv2.putText(out, label, (int(m.x) + 8, int(m.y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def draw_training_preview(image: np.ndarray, roi, model):
    """Show the exact learned points; hue encodes unsigned edge orientation."""
    out = image.copy()
    x0, y0, x1, y1 = map(int, roi)
    dimmed = (out.astype(np.float32) * 0.38).astype(np.uint8)
    dimmed[y0:y1, x0:x1] = out[y0:y1, x0:x1]
    out = dimmed
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (54, 211, 153), 2, cv2.LINE_AA)
    hue = ((model.angle % np.pi) * (179.0 / np.pi)).astype(np.uint8)
    hsv = np.empty((len(hue), 1, 3), dtype=np.uint8)
    hsv[:, 0, 0], hsv[:, 0, 1], hsv[:, 0, 2] = hue, 220, 255
    colors = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[:, 0]
    for x, y, color in zip(model.x, model.y, colors):
        cv2.circle(out, (int(round(x0 + x)), int(round(y0 + y))), 1,
                   tuple(int(channel) for channel in color), -1, cv2.LINE_AA)
    cv2.putText(out, f"{len(model.x)} pontos aprendidos", (x0 + 6, max(18, y0 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (54, 211, 153), 2, cv2.LINE_AA)
    return out
