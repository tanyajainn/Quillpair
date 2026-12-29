import cv2
import numpy as np


def crop_signature(
    image: np.ndarray,
    padding: int = 5
) -> np.ndarray:
    """Crop foreground pixels while preserving disconnected strokes."""

    if not isinstance(image, np.ndarray):
        raise TypeError("Expected NumPy array.")

    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale image.")

    if image.size == 0:
        raise ValueError("Empty image.")

    if type(padding) is not int or padding < 0:
        raise ValueError("Invalid padding.")

    points = cv2.findNonZero(image)

    if points is None:
        raise ValueError("No foreground detected.")

    x, y, w, h = cv2.boundingRect(points)

    height, width = image.shape

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)

    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)

    return image[y1:y2, x1:x2].copy()
