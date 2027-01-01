from pathlib import Path
import numpy as np

from .image_loader import load_image
from .grayscale import to_grayscale
from .denoise import denoise, adaptive_denoise
from .threshold import threshold_image
from .crop import crop_signature
from .normalize import normalize_signature


def preprocess_signature(
    path: str | Path,
    method: str = "adaptive",
    apply_denoise: bool | str = "auto"
) -> np.ndarray:
    """Execute the signature preprocessing pipeline."""

    image = load_image(path)

    gray = to_grayscale(image)

    if apply_denoise == "auto":
        gray, _ = adaptive_denoise(gray)
    elif apply_denoise is True:
        gray = denoise(gray)
    elif apply_denoise is not False:
        raise ValueError("Choose auto, True or False for denoising.")

    binary = threshold_image(gray, method=method)

    cropped = crop_signature(binary)

    normalized = normalize_signature(cropped)

    return normalized
