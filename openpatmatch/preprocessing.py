from __future__ import annotations
import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Imagem vazia ou inválida.")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Formato de imagem não suportado: {image.shape}")
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def gradient_fields(image: np.ndarray, blur_sigma: float = 1.0):
    """Return normalized gradient magnitude [0,1] and orientation [0,2pi)."""
    gray = to_gray(image)
    if blur_sigma > 0:
        gray = cv2.GaussianBlur(gray, (0, 0), blur_sigma)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    # Percentile normalization reduces sensitivity to global exposure changes.
    nonzero = mag[mag > 1e-6]
    scale = float(np.percentile(nonzero, 95)) if nonzero.size else 1.0
    mag = np.clip(mag / max(scale, 1e-6), 0.0, 1.0)
    angle = cv2.phase(gx, gy, angleInDegrees=False)
    return mag.astype(np.float32), angle.astype(np.float32)
