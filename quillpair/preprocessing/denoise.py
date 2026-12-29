import cv2
import numpy as np


def denoise(
    image: np.ndarray,
    kernel_size: int = 3
) -> np.ndarray:
    """Reduce impulse noise using median filtering."""

    if not isinstance(image, np.ndarray):
        raise TypeError("Expected a NumPy array.")

    if image.size == 0:
        raise ValueError("Image cannot be empty.")

    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image data.")

    if type(kernel_size) is not int or kernel_size not in (3, 5, 7):
        raise ValueError("Kernel size must be 3, 5 or 7.")

    return cv2.medianBlur(image, kernel_size)
