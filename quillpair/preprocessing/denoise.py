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


def adaptive_denoise(gray):
    """Estimate local thickness before filtering. Return image and decision.

    A provisional mask measures strokes only. Final thresholding uses gray
    or the filtered gray. Preserve uncertain and thin regions conservatively.
    """
    if not isinstance(gray, np.ndarray):
        raise TypeError("Expected a NumPy array.")
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("Expected a nonempty uint8 grayscale image.")
    if min(gray.shape) < 7 or np.ptp(gray) < 18:
        return gray, "uncertain"

    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Distance to the nearest paper pixel in the 8-connected grid.
    # A radius of two means a 3x3 neighborhood fits inside the stroke.
    support = ink | (cv2.boxFilter(ink, -1, (3, 3), normalize=False) >= 7).astype(np.uint8)
    radius = cv2.distanceTransform(support, cv2.DIST_C, 3)
    core = (radius >= 2).astype(np.uint8)
    if cv2.countNonZero(core) < 8:
        return gray, "thin"
    # Look for narrow continuations outside the thick stroke boundaries.
    # Ignore solitary impulse pixels. Protect even a short connected hairline.
    thin = ink & (1 - cv2.dilate(core, np.ones((5, 5), np.uint8)))
    count, labels = cv2.connectedComponents(thin, connectivity=8)
    if count > 1 and np.max(np.bincount(labels.ravel())[1:]) >= 8:
        return gray, "thin"
    # Require an isolated outlier, high contrast and a locally uniform ring.
    ring = np.ones((3, 3), np.uint8)
    ring[1, 1] = 0
    low = cv2.erode(gray, ring)
    high = cv2.dilate(gray, ring)
    impulses = ((cv2.subtract(low, gray) >= 60) |
                (cv2.subtract(gray, high) >= 60)) & ((high - low) <= 35)
    if np.count_nonzero(impulses) < max(12, gray.size * 0.002):
        return gray, "clean"
    return denoise(gray, 3), "median3"
