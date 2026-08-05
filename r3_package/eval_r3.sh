#!/bin/bash
# Evaluate a checkpoint on R3s and R3x test sets
# Usage: bash eval_r3.sh <checkpoint_path> [config_path]
#
# Example:
#   bash eval_r3.sh outputs/2026-04-09/12-47-07/r3sx-ours-oofv-1s/checkpoint-84500

set -e
CKPT=$1
CONFIG=${2:-"cfgs/config_r3sx_ours_1s"}

if [ -z "$CKPT" ]; then
    echo "Usage: bash eval_r3.sh <checkpoint_path> [config_path]"
    exit 1
fi

echo "=== Evaluating on R3s test ==="
python run.py --config-path "$CONFIG" \
    stages=[predict,midi_eval] \
    name=eval-r3s \
    eval.eval_ckpt="$CKPT"

echo ""
echo "=== Evaluating on R3x test ==="
python run.py --config-path "$CONFIG" \
    stages=[predict,midi_eval] \
    name=eval-r3x \
    eval.eval_ckpt="$CKPT" \
    dataset.test.split=r3x_test \
    eval.gt_dir=data/R3x/MIDI

echo ""
echo "=== Also eval at 100ms tolerance ==="
# Find the latest pred_midi dirs
R3S_PRED=$(ls -td outputs/*/eval-r3s/eval/pred_midi 2>/dev/null | head -1)
R3X_PRED=$(ls -td outputs/*/eval-r3x/eval/pred_midi 2>/dev/null | head -1)

if [ -n "$R3S_PRED" ]; then
    python midi_eval.py --pred_dir "$R3S_PRED" --gt_dir data/R3/MIDI \
        --coverage_manifest "$(dirname $R3S_PRED)/predict_manifest.json" \
        --onset_tolerance 0.1 --output_path /tmp/r3s_100ms.json
    echo "R3s @100ms: $(python3 -c "import json; d=json.load(open('/tmp/r3s_100ms.json')); print(f'Onset={d[\"summary\"][\"note/f1\"][\"mean\"]*100:.1f}%')")"
fi

if [ -n "$R3X_PRED" ]; then
    python midi_eval.py --pred_dir "$R3X_PRED" --gt_dir data/R3x/MIDI \
        --coverage_manifest "$(dirname $R3X_PRED)/predict_manifest.json" \
        --onset_tolerance 0.1 --output_path /tmp/r3x_100ms.json
    echo "R3x @100ms: $(python3 -c "import json; d=json.load(open('/tmp/r3x_100ms.json')); print(f'Onset={d[\"summary\"][\"note/f1\"][\"mean\"]*100:.1f}%')")"
fi
