#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <image_path> [output_base_dir]"
    exit 1
fi

IMAGE_PATH="$1"
if [ ! -f "$IMAGE_PATH" ]; then
    echo "Error: Image file not found: $IMAGE_PATH" >&2
    exit 1
fi

PYTHON="/home/azam/micromamba/envs/debcr/bin/python"
BASENAME="$(basename "$IMAGE_PATH")"
STEM="${BASENAME%.*}"
OUT_BASE="${2:-/home/azam/test/debcr_${STEM}}"

INPUT_DIR="$OUT_BASE/input"
PREPROC_DIR="$OUT_BASE/preproc"
RESULTS_DIR="$OUT_BASE/results"
POSTPROC_DIR="$OUT_BASE/postprocessed"

mkdir -p "$INPUT_DIR" "$PREPROC_DIR" "$RESULTS_DIR" "$POSTPROC_DIR"

# Read original image dimensions (width height)
read -r ORIG_W ORIG_H < <("$PYTHON" -c "from PIL import Image; im = Image.open('$IMAGE_PATH'); print(im.size[0], im.size[1])")

PREP_TIF="$INPUT_DIR/${STEM}_debcr_compatible.tif"
PREPROC_NPZ="$PREPROC_DIR/${STEM}_debcr_compatible.npz"
RESULTS_NPZ="$RESULTS_DIR/results.npz"

echo "=== [1/4] Preparing image ==="
"$PYTHON" /home/azam/test/prepare_debcr_image.py \
    "$IMAGE_PATH" \
    --output "$PREP_TIF"

# Compute patch grid (rows cols) from prepared TIFF dimensions
read -r ROWS COLS < <("$PYTHON" -c "from PIL import Image; im = Image.open('$PREP_TIF'); print(im.size[1] // 128, im.size[0] // 128)")

echo "=== [2/4] Preprocessing ==="
"$PYTHON" /home/azam/test/DeBCR/preproc_DeBCR.py \
    --input_path "$INPUT_DIR" \
    --output_path "$PREPROC_DIR"

echo "=== [3/4] Running DeBCR inference ==="
"$PYTHON" /home/azam/test/DeBCR/tester_DeBCR.py \
    --task_type 2D_denoising \
    --weights_path /home/azam/test/DeBCR/weights/2D_denoising/ \
    --input_path "$PREPROC_NPZ" \
    --results_path "$RESULTS_DIR/"

echo "=== [4/4] Postprocessing ==="
"$PYTHON" /home/azam/Downloads/debcr_postprocess.py \
    --input "$RESULTS_NPZ" \
    --output-dir "$POSTPROC_DIR" \
    --rows "$ROWS" --cols "$COLS" --patch-size 128 \
    --original-height "$ORIG_H" --original-width "$ORIG_W"

echo ""
echo "=========================================="
echo "DeBCR pipeline complete!"
echo "Output directory: $POSTPROC_DIR"
echo "  - Restored PNG   : $POSTPROC_DIR/image_23_restored.png"
echo "  - Diagnostics PNG: $POSTPROC_DIR/image_23_diagnostics.png"
echo "  - Report JSON    : $POSTPROC_DIR/report.json"
echo "=========================================="
