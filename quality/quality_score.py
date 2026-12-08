#!/usr/bin/env python3
"""Command-line quality score for a single microscopy image.

Usage:
    python quality_score.py <image_path>

Output:
    Image: <path>
    Quality Score: <score>/10

The score (0-10) is computed by the microscopy image quality assessment
pipeline (config.py + quality/ package): sharpness, noise, and exposure
metrics are extracted from the image pixels, mapped to calibrated
sub-scores, and aggregated (weighted geometric mean) into a final score.
"""

import os
import sys

# Make the script's own directory importable so `config` and the `quality`
# package resolve regardless of the current working directory.
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from quality.io import load_image, crop_border
from quality.scoring import evaluate_image_quality


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv

    if len(argv) != 1:
        sys.stderr.write("Usage: python quality_score.py <image_path>\n")
        sys.stderr.write("Example: python quality_score.py images/1.bmp\n")
        sys.exit(2)

    image_path = argv[0]

    # Load and preprocess the image (invalid path / unsupported format
    # are reported gracefully with a non-zero exit status).
    try:
        raw_img, _metadata = load_image(image_path)
    except FileNotFoundError as e:
        sys.stderr.write(f"Error: {e}\n")
        sys.exit(1)
    except Exception as e:
        sys.stderr.write(f"Error loading image '{image_path}': {e}\n")
        sys.exit(1)

    # Preprocessing: crop border artifacts (scale bars, edge effects).
    cropped_img = crop_border(raw_img)

    # Evaluate image quality with the calibrated scoring pipeline.
    results = evaluate_image_quality(cropped_img)

    score = results["final_score"]
    print(f"Image: {image_path}")
    print(f"Quality Score: {score:.2f}/10")


if __name__ == "__main__":
    main()
