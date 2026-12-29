import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image into grayscale."""

    if not isinstance(image, np.ndarray):
        raise TypeError("Expected a NumPy array.")

    if image.size == 0:
        raise ValueError("Image cannot be empty.")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image data.")

    if image.ndim == 2:
        return image.copy()

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
