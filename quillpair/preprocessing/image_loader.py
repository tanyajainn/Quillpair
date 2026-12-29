from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


SUPPORTED_FORMATS = ("JPEG", "PNG", "WEBP")
MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000


def load_image(image_path: str | Path) -> np.ndarray:
    """Load and validate an image as an RGB NumPy array."""

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("Image exceeds 10 MiB.")

    with Image.open(path, formats=SUPPORTED_FORMATS) as image:

        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Image exceeds 24 megapixels.")

        image = ImageOps.exif_transpose(image)
        rgba = image.convert("RGBA")

        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))

        return np.array(background, dtype=np.uint8)