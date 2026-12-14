import numpy as np
import pytest

from openpatmatch.camera import CameraSession


class FakeCapture:
    def __init__(self, opened=True):
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        return True, np.zeros((10, 12, 3), np.uint8)

    def release(self):
        self.released = True


def test_camera_session_reads_and_releases_frame():
    capture = FakeCapture()
    session = CameraSession(capture_factory=lambda _index: capture)
    session.open()
    assert session.read().shape == (10, 12, 3)
    session.close()
    assert capture.released


def test_camera_session_reports_unavailable_camera():
    session = CameraSession(capture_factory=lambda _index: FakeCapture(opened=False))
    with pytest.raises(RuntimeError, match="Não foi possível abrir"):
        session.open()
