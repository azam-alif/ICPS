"""Image loading and preprocessing module.

Handles reading 8-bit and 16-bit images (jpg, png, bmp, tif),
converting color to luminance, border cropping, and validation.
Strictly relies on Pillow only for file I/O into NumPy arrays.
"""

import os
from typing import Any, Tuple
import numpy as np
from PIL import Image

import config


def load_image(path: str) -> Tuple[np.ndarray, dict[str, Any]]:
    """Load an image file and convert to normalized float64 grayscale in [0, 1].

    Supported formats: jpg, png, bmp, tif (8-bit and 16-bit).
    Color conversion uses standard CIE luminance weights:
        Y = 0.299 * R + 0.587 * G + 0.114 * B

    Returns:
        (image_array, metadata_dict)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        orig_mode = img.mode
        orig_size = img.size  # (width, height)
        is_color = orig_mode in ("RGB", "RGBA", "CMYK", "YCbCr")

        # Determine bit depth and convert to grayscale array
        if is_color:
            rgb_img = img.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.float64)
            # Luminance equation: Y = 0.299*R + 0.587*G + 0.114*B
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            bit_depth = 8
            norm_factor = 255.0
        elif orig_mode in ("I;16", "I;16B", "I;16L", "I;16N") or (orig_mode == "I" and np.asarray(img).dtype == np.uint16):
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
            # Fallback conversion
            converted = img.convert("L")
            gray = np.asarray(converted, dtype=np.float64)
            bit_depth = 8
            norm_factor = 255.0

    # Normalize to [0.0, 1.0]
    gray_norm = np.clip(gray / norm_factor, 0.0, 1.0)

    # Validate image dimensions
    h, w = gray_norm.shape
    if h < config.MIN_IMAGE_DIM or w < config.MIN_IMAGE_DIM:
        raise ValueError(
            f"Image dimensions ({w}x{h}) are smaller than required minimum ({config.MIN_IMAGE_DIM}x{config.MIN_IMAGE_DIM})"
        )

    metadata = {
        "path": path,
        "width": orig_size[0],
        "height": orig_size[1],
        "original_mode": orig_mode,
        "bit_depth": bit_depth,
        "is_color": is_color,
    }

    return gray_norm, metadata


def crop_border(image: np.ndarray, frac: float = config.BORDER_CROP_FRACTION) -> np.ndarray:
    """Crop a fraction of the outer border to eliminate scale bars and edge artifacts.

    Equation:
        ch = round(H * frac), cw = round(W * frac)
        I_cropped = I[ch : H - ch, cw : W - cw]
    """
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
