"""Shared image normalization and OpenCV face detection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fer.data import IMAGE_SHAPE


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Convert 48x48 face images to normalized float32 grayscale tensors."""
    values = np.asarray(images)
    if values.ndim == 3:
        values = values[..., np.newaxis]
    if values.ndim != 4 or values.shape[1:] != (*IMAGE_SHAPE, 1):
        raise ValueError(f"Expected images shaped (n, 48, 48) or (n, 48, 48, 1), got {values.shape}.")
    return values.astype(np.float32) / 255.0


def detect_largest_face(image: np.ndarray) -> np.ndarray:
    """Detect and return the largest face as a resized 48x48 grayscale image."""
    if image is None or image.size == 0:
        raise ValueError("The uploaded image is empty or could not be decoded.")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("Expected a grayscale, BGR, or BGRA image.")

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Could not load OpenCV Haar cascade: {cascade_path}")
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    if len(faces) == 0:
        raise ValueError("No face was detected. Upload a clear, front-facing photograph.")
    x, y, width, height = max(faces, key=lambda rect: int(rect[2]) * int(rect[3]))
    face = gray[y : y + height, x : x + width]
    return cv2.resize(face, (IMAGE_SHAPE[1], IMAGE_SHAPE[0]), interpolation=cv2.INTER_AREA)


def decode_uploaded_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into OpenCV BGR format."""
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")
    try:
        with Image.open(__import__("io").BytesIO(image_bytes)) as image:
            rgb = np.asarray(image.convert("RGB"))
    except (OSError, ValueError) as exc:
        raise ValueError("The uploaded file is not a supported, readable image.") from exc
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
