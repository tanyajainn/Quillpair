import cv2
import numpy as np


def threshold_image(
    image: np.ndarray,
    method: str = "otsu",
    threshold_value: int = 127,
    block_size: int = 31,
    c: int = 10
) -> np.ndarray:
    """Extract dark ink as white foreground on black background."""

    if not isinstance(image, np.ndarray):
        raise TypeError("Expected a NumPy array.")

    if image.size == 0:
        raise ValueError("Image cannot be empty.")

    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image data.")

    if method == "global":

        if type(threshold_value) is not int or not 0 <= threshold_value <= 255:
            raise ValueError("Threshold must be between 0 and 255.")

        _, binary = cv2.threshold(
            image,
            threshold_value,
            255,
            cv2.THRESH_BINARY_INV
        )

    elif method == "otsu":

        _, binary = cv2.threshold(
            image,
            0,
            255,
            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )

    elif method == "adaptive":

        if type(block_size) is not int or block_size < 3 or block_size % 2 == 0:
            raise ValueError("Block size must be odd and at least 3.")

        if block_size > min(image.shape):
            raise ValueError("Block size exceeds image dimensions.")

        if type(c) is not int or not 0 <= c <= 255:
            raise ValueError("C must be between 0 and 255.")

        binary = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            c
        )

    else:
        raise ValueError("Unknown thresholding method.")

    return binary
