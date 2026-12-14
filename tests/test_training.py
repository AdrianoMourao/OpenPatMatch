import numpy as np
import cv2
from openpatmatch import PatternTrainer, PatternModel


def test_train_and_roundtrip(tmp_path):
    image = np.zeros((120, 160), np.uint8)
    cv2.rectangle(image, (40, 30), (110, 85), 255, 3)
    cv2.circle(image, (75, 58), 12, 180, 2)
    model = PatternTrainer().train(image, roi=(30, 20, 120, 95))
    assert len(model.x) > 10
    path = tmp_path / "model.npz"
    model.save(path)
    loaded = PatternModel.load(path)
    assert loaded.width == 90
    assert loaded.height == 75
    assert len(loaded.x) == len(model.x)


def test_training_exposes_feature_diagnostics():
    image = np.zeros((100, 120), np.uint8)
    cv2.rectangle(image, (20, 20), (95, 75), 255, 3)
    trainer = PatternTrainer(max_points=80, edge_threshold=0.08)
    model = trainer.train(image, roi=(10, 10, 105, 85))
    diagnostics = trainer.last_diagnostics
    assert len(model.x) <= 80
    assert diagnostics.selected_points == len(model.x)
    assert diagnostics.edge_pixels >= diagnostics.peak_count >= diagnostics.selected_points
    assert 1 <= diagnostics.occupied_cells <= diagnostics.total_cells == 16
