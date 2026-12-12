"""Image loading and preprocessing module.

Handles reading 8-bit and 16-bit images (bmp, png, tif/tiff, jpg),
converting color to luminance, border cropping, and validation.
"""

from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
from PIL import Image

from pcm_qar import config


def read_grayscale_float(path: Union[str, Path]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load an image file as float64 grayscale in [0, 1] without min-size check."""
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image file not found: {img_path}")

    with Image.open(img_path) as img:
        if getattr(img, "n_frames", 1) > 1:
            img.seek(0)

        orig_mode = img.mode
        orig_size = img.size  # (width, height)
        is_color = orig_mode in ("RGB", "RGBA", "CMYK", "YCbCr")

        if is_color:
            rgb_img = img.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.float64)
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            bit_depth = 8
            norm_factor = 255.0
        elif orig_mode in ("I;16", "I;16B", "I;16L", "I;16N") or (
            orig_mode == "I" and np.asarray(img).dtype == np.uint16
        ):
            arr = np.asarray(img)
            gray = arr.astype(np.float64)
            bit_depth = 16
            norm_factor = 65535.0
        elif orig_mode == "L":
            arr = np.asarray(img, dtype=np.float64)
            gray = arr
            bit_depth = 8
            norm_factor = 255.0
        elif orig_mode == "P":
            rgb_img = img.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.float64)
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            bit_depth = 8
            norm_factor = 255.0
        elif orig_mode == "F":
            arr = np.asarray(img, dtype=np.float64)
            gray = arr
            bit_depth = 32
            max_v = float(np.max(gray)) if gray.size > 0 else 1.0
            norm_factor = 1.0 if max_v <= 1.0 else max_v
        else:
            converted = img.convert("L")
            gray = np.asarray(converted, dtype=np.float64)
            bit_depth = 8
            norm_factor = 255.0

    gray_norm = np.clip(gray / norm_factor, 0.0, 1.0)
    metadata: Dict[str, Any] = {
        "path": str(img_path),
        "width": orig_size[0],
        "height": orig_size[1],
        "original_mode": orig_mode,
        "bit_depth": bit_depth,
        "is_color": is_color,
    }
    return gray_norm, metadata


def load_image(path: Union[str, Path]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load an image file and convert to normalized float64 grayscale in [0, 1].

    Supported formats: bmp, png, tif/tiff, jpg (8-bit and 16-bit).
    Multi-page TIFF files use the first page.
    Color conversion uses standard CIE luminance weights:
        Y = 0.299 * R + 0.587 * G + 0.114 * B

    Returns:
        (image_array, metadata_dict)
    """
    gray_norm, metadata = read_grayscale_float(path)
    h, w = gray_norm.shape
    if h < config.MIN_IMAGE_DIM or w < config.MIN_IMAGE_DIM:
        raise ValueError(
            f"Image dimensions ({w}x{h}) are smaller than required minimum "
            f"({config.MIN_IMAGE_DIM}x{config.MIN_IMAGE_DIM})"
        )
    return gray_norm, metadata


def crop_border(
    image: np.ndarray, frac: float = config.BORDER_CROP_FRACTION
) -> np.ndarray:
    """Crop a fraction of the outer border to eliminate scale bars and edge artifacts."""
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    ch = int(round(h * frac))
    cw = int(round(w * frac))

    if ch <= 0 and cw <= 0:
        return image.copy()

    cropped = image[ch : h - ch, cw : w - cw]
    if cropped.shape[0] < config.MIN_IMAGE_DIM or cropped.shape[1] < config.MIN_IMAGE_DIM:
        return image.copy()

    return cropped
