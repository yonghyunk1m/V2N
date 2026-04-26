#!/bin/bash
# Setup R3 data symlinks for V2N training.
# Reads preprocessed data from $TARGET/R3video_v3 and $TARGET/R3xvideo_v3
# (downloaded from Google Drive) and creates the directory structure
# expected by config_r3sx_ours_1s.
#
# Usage: bash setup_r3_data.sh [TARGET_DATA_DIR]
#        Default TARGET: ./data
#
# By default, uses ORIGINAL (uncorrected) TSV labels. For sync-corrected
# training labels (test stays original), run create_synccorrected_train.py.

set -e
TARGET=${1:-"./data"}
TARGET_ABS=$(realpath "$TARGET")

echo "Setting up R3 data in: $TARGET_ABS"

# Source directories (relative to TARGET, expected to be downloaded from Google Drive)
R3_VIDEO="$TARGET_ABS/R3video_v3"
R3X_VIDEO="$TARGET_ABS/R3xvideo_v3"
R3_TSV_ORIGINAL="$TARGET_ABS/R3/TSV_original"
R3X_TSV_ORIGINAL="$TARGET_ABS/R3x/TSV_original"
R3_TSV_CORRECTED="$TARGET_ABS/R3/TSV_corrected"
R3X_TSV_CORRECTED="$TARGET_ABS/R3x/TSV_corrected"
R3_MIDI="$TARGET_ABS/R3/MIDI"
R3X_MIDI="$TARGET_ABS/R3x/MIDI"

# Sanity checks
for d in "$R3_VIDEO" "$R3X_VIDEO" "$R3_TSV_ORIGINAL" "$R3X_TSV_ORIGINAL" "$R3_MIDI" "$R3X_MIDI"; do
    if [ ! -d "$d" ]; then
        echo "ERROR: missing $d"
        echo "  Download R3 data first: https://drive.google.com/open?id=1znOLmywT3ar4bv4XQCoCdH32aShWu1Mm"
        exit 1
    fi
done

# Video frames (HDF5)
mkdir -p "$TARGET_ABS/R3combined"
ln -sfn "$R3_VIDEO/train"  "$TARGET_ABS/R3combined/r3s_train"
ln -sfn "$R3_VIDEO/test"   "$TARGET_ABS/R3combined/test"
ln -sfn "$R3X_VIDEO/train" "$TARGET_ABS/R3combined/r3x_train"
ln -sfn "$R3X_VIDEO/test"  "$TARGET_ABS/R3combined/r3x_test"

# TSV labels (original by default; corrected version also linked for reference)
mkdir -p "$TARGET_ABS/R3" "$TARGET_ABS/R3x"
ln -sfn "$R3_TSV_ORIGINAL"  "$TARGET_ABS/R3/TSV"
ln -sfn "$R3X_TSV_ORIGINAL" "$TARGET_ABS/R3x/TSV"

echo ""
echo "Done. Active TSV: ORIGINAL (uncorrected)."
echo "  $TARGET/R3combined/ -> video frames"
echo "  $TARGET/R3/TSV/     -> original R3s labels"
echo "  $TARGET/R3x/TSV/    -> original R3x labels"
echo "  $TARGET/R3/MIDI/    -> GT MIDI"
echo "  $TARGET/R3x/MIDI/   -> GT MIDI"
echo ""
echo "To use sync-corrected labels for TRAIN only (test stays original):"
echo "  python r3_package/create_synccorrected_train.py --target $TARGET"
