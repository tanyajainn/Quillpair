import cv2
import numpy as np


def normalize_signature(
    image: np.ndarray,
    width: int = 256,
    height: int = 128
) -> np.ndarray:
    """Resize and center a signature without stretching."""

    if not isinstance(image, np.ndarray):
        raise TypeError("Expected NumPy array.")

    if image.ndim != 2 or image.size == 0:
        raise ValueError("Invalid image.")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image.")

    if type(width) is not int or type(height) is not int:
        raise TypeError("Dimensions must be integers.")

    if not 1 <= width <= 4096 or not 1 <= height <= 4096:
        raise ValueError("Invalid dimensions.")

    h, w = image.shape

    scale = min(width / w, height / h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    interpolation = (
        cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=interpolation
    )

    canvas = np.zeros((height, width), dtype=np.uint8)

    x = (width - new_w) // 2
    y = (height - new_h) // 2

    canvas[y:y+new_h, x:x+new_w] = resized

    return canvas
