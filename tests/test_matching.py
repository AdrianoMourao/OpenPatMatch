import cv2
import numpy as np
from openpatmatch import PatternTrainer, PatternMatcher
from openpatmatch.realtime import RealtimePatternTracker


def test_find_translated_pattern():
    reference = np.zeros((70, 80), np.uint8)
    cv2.rectangle(reference, (15, 12), (62, 55), 220, 3)
    cv2.line(reference, (20, 20), (55, 48), 255, 2)
    cv2.circle(reference, (38, 32), 8, 180, 2)
    model = PatternTrainer(max_points=500, edge_threshold=0.08).train(reference)

    scene = np.zeros((180, 220), np.uint8)
    scene[55:125, 90:170] = reference
    matcher = PatternMatcher(bins=16)
    matches = matcher.find(scene, model, angle_range=(0, 0), angle_step=1,
                           scale_range=(1.0, 1.0), scale_step=0.1,
                           score_threshold=0.35, max_matches=1)
    assert matches
    assert abs(matches[0].x - 130) < 5
    assert abs(matches[0].y - 90) < 5


def test_find_in_search_roi_returns_coordinates_relative_to_crop():
    reference = _reference_pattern()
    model = PatternTrainer(max_points=500, edge_threshold=0.08).train(reference)
    scene = np.zeros((220, 260), np.uint8)
    scene[70:150, 110:190] = reference
    # This is the image region passed to the matcher by the inspection UI.
    x0, y0, x1, y1 = 80, 45, 215, 175
    matches = PatternMatcher().find(
        scene[y0:y1, x0:x1], model, angle_range=(0, 0), angle_step=1,
        scale_range=(1, 1), scale_step=0.1, score_threshold=0.30, max_matches=1)
    assert matches
    assert abs(matches[0].x - (150 - x0)) < 2
    assert abs(matches[0].y - (110 - y0)) < 2


def _reference_pattern():
    image = np.zeros((80, 80), np.uint8)
    cv2.rectangle(image, (12, 14), (64, 60), 220, 3)
    cv2.circle(image, (27, 29), 7, 255, 2)
    cv2.line(image, (22, 52), (57, 25), 180, 3)
    return image


def test_find_rotation_and_scale():
    reference = _reference_pattern()
    model = PatternTrainer(max_points=600, edge_threshold=0.08).train(reference)
    angle, scale = 30.0, 1.10
    center = np.array([model.center_x, model.center_y], dtype=np.float32)
    target_center = np.array([60.0, 60.0], dtype=np.float32)
    a = np.deg2rad(angle)
    matrix = np.array([[scale * np.cos(a), -scale * np.sin(a), 0.0],
                       [scale * np.sin(a), scale * np.cos(a), 0.0]], dtype=np.float32)
    matrix[:, 2] = target_center - matrix[:, :2] @ center
    transformed = cv2.warpAffine(reference, matrix, (120, 120), flags=cv2.INTER_LINEAR)
    scene = np.zeros((220, 260), np.uint8)
    scene[70:190, 100:220] = transformed

    matches = PatternMatcher().find(
        scene, model, angle_range=(20, 40), angle_step=5,
        scale_range=(1.0, 1.2), scale_step=0.05,
        score_threshold=0.25, max_matches=1)
    assert matches
    match = matches[0]
    assert abs(match.x - 160) < 3
    assert abs(match.y - 130) < 3
    assert abs(match.angle - angle) <= 5
    assert abs(match.scale - scale) <= 0.05


def test_find_contrast_inverted_pattern_and_multiple_occurrences():
    reference = _reference_pattern()
    model = PatternTrainer(max_points=600, edge_threshold=0.08).train(reference)
    scene = np.zeros((230, 260), np.uint8)
    inverted = 255 - reference
    scene[25:105, 30:110] = inverted
    scene[125:205, 150:230] = inverted

    matches = PatternMatcher().find(
        scene, model, angle_range=(0, 0), angle_step=1,
        scale_range=(1, 1), scale_step=0.1,
        score_threshold=0.30, max_matches=4, min_distance=50)
    assert len(matches) == 2
    centers = sorted((m.x, m.y) for m in matches)
    assert np.allclose(centers[0], (70, 65), atol=1.5)
    assert np.allclose(centers[1], (190, 165), atol=1.5)


def test_find_under_brightness_and_contrast_change():
    reference = _reference_pattern()
    model = PatternTrainer(max_points=600, edge_threshold=0.08).train(reference)
    scene = np.full((180, 220), 35, np.uint8)
    changed = cv2.convertScaleAbs(reference, alpha=0.45, beta=35)
    scene[45:125, 85:165] = changed

    matches = PatternMatcher().find(
        scene, model, angle_range=(0, 0), angle_step=1,
        scale_range=(1, 1), scale_step=0.1,
        score_threshold=0.30, max_matches=1)
    assert matches
    assert abs(matches[0].x - 125) < 2
    assert abs(matches[0].y - 85) < 2


def test_realtime_tracker_acquires_then_refines_pose():
    reference = _reference_pattern()
    model = PatternTrainer(max_points=600, edge_threshold=0.08).train(reference)
    frame = np.zeros((180, 220), np.uint8)
    frame[45:125, 85:165] = reference
    tracker = RealtimePatternTracker(
        PatternMatcher(), model, angle_range=(0, 0), angle_step=1,
        scale_range=(1, 1), scale_step=0.1, score_threshold=0.30)
    acquired = tracker.process(frame)
    refined = tracker.process(frame)
    assert acquired.mode == "aquisição"
    assert refined.mode == "refinamento local"
    assert acquired.matches and refined.matches
    assert abs(refined.matches[0].x - 125) < 2
    assert abs(refined.matches[0].y - 85) < 2
