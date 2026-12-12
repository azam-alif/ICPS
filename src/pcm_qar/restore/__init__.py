"""DeBCR restoration subpackage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

from pcm_qar.restore.postprocess import save_restored_png, stitch_and_crop
from pcm_qar.restore.prepare import prepare_image
from pcm_qar.restore.runner import predict_patches


def restore_image_with_model(
    path: Union[str, Path],
    out_path: Union[str, Path],
    model: Optional[Any] = None,
    home_override: Optional[Path] = None,
) -> Path:
    """Restore one image using a pre-loaded (or freshly loaded) DeBCR model."""
    prep = prepare_image(path)
    pred_patches = predict_patches(
        prep.patches, model=model, home_override=home_override
    )
    restored = stitch_and_crop(pred_patches, prep.grid, prep.original_shape)
    return save_restored_png(restored, out_path, bit_depth=prep.bit_depth)


def restore_image(
    path: Union[str, Path],
    out_path: Union[str, Path],
) -> Path:
    """Public helper to restore a single image file to a PNG at out_path."""
    return restore_image_with_model(path, out_path, model=None)


__all__ = ["restore_image", "restore_image_with_model"]
