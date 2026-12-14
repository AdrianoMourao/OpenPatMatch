from __future__ import annotations

from collections.abc import Callable

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk


class CameraSession:
    """Small, testable wrapper that owns an OpenCV camera capture."""

    def __init__(self, camera_index: int = 0, capture_factory=cv2.VideoCapture):
        self.camera_index = camera_index
        self._capture_factory = capture_factory
        self.capture = None

    def open(self) -> None:
        self.close()
        capture = self._capture_factory(self.camera_index)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise RuntimeError(
                f"Não foi possível abrir a câmera {self.camera_index}. "
                "Verifique se ela está conectada e não está em uso por outro programa."
            )
        self.capture = capture

    def read(self) -> np.ndarray:
        if self.capture is None:
            raise RuntimeError("A câmera não está aberta.")
        ok, frame = self.capture.read()
        if not ok or frame is None or frame.size == 0:
            raise RuntimeError("Não foi possível obter um quadro da câmera.")
        return frame

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None


class WebcamCaptureDialog(ctk.CTkToplevel):
    """Non-blocking live preview; calls ``on_capture`` with a BGR frame."""

    def __init__(self, master, title: str, on_capture: Callable[[np.ndarray], None],
                 camera_index: int = 0):
        super().__init__(master)
        self.title(title)
        self.geometry("760x600")
        self.minsize(520, 420)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self._on_capture = on_capture
        self._session = CameraSession(camera_index)
        self._after_id = None
        self._latest_frame: np.ndarray | None = None
        self._photo = None

        ctk.CTkLabel(self, text="Captura pela webcam", font=ctk.CTkFont(size=20, weight="bold")).pack(
            anchor="w", padx=18, pady=(16, 3))
        ctk.CTkLabel(self, text=f"Câmera {camera_index}. Posicione a peça e clique em Capturar quadro.",
                     text_color="#aeb7c5").pack(anchor="w", padx=18, pady=(0, 12))
        self.preview = ctk.CTkLabel(self, text="Abrindo câmera…", corner_radius=8, fg_color="#17191f")
        self.preview.pack(fill="both", expand=True, padx=18, pady=(0, 12))
        controls = ctk.CTkFrame(self, fg_color="transparent")
        controls.pack(fill="x", padx=18, pady=(0, 16))
        self.capture_button = ctk.CTkButton(controls, text="Capturar quadro", command=self._capture)
        self.capture_button.pack(side="right")
        ctk.CTkButton(controls, text="Cancelar", fg_color="#424957", command=self._close).pack(
            side="right", padx=(0, 8))

        try:
            self._session.open()
            self._update_preview()
        except Exception:
            self._close()
            raise

    def _update_preview(self) -> None:
        try:
            frame = self._session.read()
            self._latest_frame = frame.copy()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            max_width = max(1, self.preview.winfo_width() - 16)
            max_height = max(1, self.preview.winfo_height() - 16)
            image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
            self._photo = ImageTk.PhotoImage(image)
            self.preview.configure(image=self._photo, text="")
            self._after_id = self.after(30, self._update_preview)
        except RuntimeError as exc:
            self.preview.configure(image=None, text=str(exc))
            self.capture_button.configure(state="disabled")

    def _capture(self) -> None:
        if self._latest_frame is None:
            return
        frame = self._latest_frame.copy()
        self._close()
        self._on_capture(frame)

    def _close(self) -> None:
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None
        self._session.close()
        if self.winfo_exists():
            self.destroy()
