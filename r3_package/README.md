# R3 Dataset Package for V2N Training

## Quick Start
```bash
# 1. Setup data (uses original/uncorrected labels by default)
bash setup_r3_data.sh ./data

# 2. Train
python run.py --config-path cfgs/config_r3sx_ours_1s

# 3. (Optional) Use sync-corrected labels for train only
#    Test labels always remain original for fair evaluation.
python create_synccorrected_train.py --target ./data
```

## Data Download

Preprocessed data (HDF5 video frames, TSVs, MIDI, scripts) is available at:
- **Google Drive**: https://drive.google.com/open?id=1znOLmywT3ar4bv4XQCoCdH32aShWu1Mm

Contents (~100 GB):
- `R3video_v3/` — V2N-format HDF5 frames (800×144, 25fps, grayscale) — 32 GB
- `R3xvideo_v3/` — V2N-format HDF5 frames — 62 GB
- `R3/TSV_original/` and `TSV_corrected/` — Per-file note annotations (onset, offset, velocity, pitch)
- `R3x/TSV_original/` and `TSV_corrected/` — Same for R3x
- `R3/MIDI/` and `R3x/MIDI/` — Ground truth MIDI files (for evaluation)
- `scripts/` — Setup scripts, V2N config (`config_oofv_1s.zip`), sync analysis

For PPAN-format data (for baseline training), use the original Zenodo release:
- **Zenodo**: https://doi.org/10.5281/zenodo.15921293 (R3dataset_preprocessed.zip, ~31 GB)

## Directory Structure
```
R3combined/
├── r3s_train/          → R3s train (219 files)
│   └── r3.hdf5         → 25fps, 800×144 grayscale
├── r3x_train/          → R3x train (495 files)
│   └── r3.hdf5
├── test/               → R3s test (74 files)
│   └── r3.hdf5
└── r3x_test/           → R3x test (107 files)
    └── r3.hdf5

R3/TSV/                 → Active TSV labels (original by default)
R3/TSV_corrected/       → Sync-corrected TSV (reference)
R3x/TSV/                → Active TSV labels (original by default)
R3x/TSV_corrected/      → Sync-corrected TSV (reference)

R3/MIDI/                → GT MIDI for evaluation
R3x/MIDI/               → GT MIDI for evaluation
```

## Sync Correction

### Summary
70/895 files (7.8%) have video-MIDI sync offsets > 200ms, identified via
cross-correlation of MIDI onset impulse trains vs video audio energy
(10ms resolution, ±3s search window). Most offsets are negative (MIDI precedes video), but not all, see the per-split ranges below.

### Affected Files
- **R3x test: 10 files** (ls_2024-02-06_a02/a03, offset -0.73 to -0.86s)
- **R3x train: 57 files** (6 sessions, offset -0.92 to +0.38s)
- **R3s train: 3 files** (offset +0.23 to +0.29s)

### Usage
By default, `setup_r3_data.sh` uses **original (uncorrected)** labels for all splits.

To use sync-corrected labels for **train only** (test stays original):
```bash
python create_synccorrected_train.py --target ./data
```

To revert to all-original:
```bash
bash setup_r3_data.sh ./data
```

**Important:** Test labels must never be sync-corrected. The 10 affected R3x test
files are evaluated as-is — correcting them would inflate results unfairly.

### Full Analysis
See `sync_analysis.json` for per-file offsets of all 895 files.

## Video Preprocessing
- Source: Google Drive raw videos (30fps)
- Output: 25fps, 800×144 grayscale, perspective-corrected
- Bounding box + rotation correction from R3 metadata JSON
- keyboard_ratio=0.64 (64% keyboard, 36% margin for hands)

## Training Config
- Config: `cfgs/config_r3sx_ours_1s`
- Model: V2N-OOFV (Onset + Offset + Frame + Velocity)
- S2S feature extractor + Conformer×3 + BiLSTM heads
- lr=5e-4, AdamW, cosine schedule, 100k steps
- Batch=8, grad_acc=2 (eff=16), augmentation ON
- Loss: heuristic weights (onset=2, others=1)

## Evaluation
```bash
# Evaluate on R3s test
bash eval_r3.sh outputs/.../checkpoint-XXXXX

# Or manually:
python run.py --config-path cfgs/config_r3sx_ours_1s \
    'stages=[predict,midi_eval]'

# R3x test:
python run.py --config-path cfgs/config_r3sx_ours_1s \
    'stages=[predict,midi_eval]' \
    dataset.test.split=r3x_test \
    eval.gt_dir=data/R3x/MIDI
```

## Baseline Training (PPAN, S2S, V2R)

For fair comparison, all baselines should be trained on the same **uncorrected** R3 data.
The PPAN codebase includes implementations of all three baselines:

```bash
# PPAN codebase structure:
ppan/ppan/model.py      # PPAN (ViT-based)
ppan/ppan/s2s.py         # S2S (Koepke 2020, ResNet-18)
ppan/ppan/video2roll.py  # V2R (Su 2020, Video2Roll)
```

### Steps:
1. Preprocess R3 data with PPAN's preprocessor (uses their resolution/format)
2. Train each model on R3s+R3x train split
3. Evaluate on R3s test and R3x test with `ppan/ppan/evaluate.py`

### Important Notes:
- PPAN codebase applies a **+0.06s shift** to predictions during eval
  (`est_intervals += 0.06` in `evaluate.py`). This is likely related to
  the sync issues we identified. **Disable this shift** when using uncorrected data.
- PPAN preprocessing ignores `rot_angle` from bounding box JSON
  (only applies bounding box crop, no rotation correction).
- Use **100ms onset tolerance** for PPAN/S2S/V2R to match their reported protocol.

## V2N-OOFV Config

Our best model config: `config_oofv_1s.zip` (also in Google Drive `scripts/` folder).
```bash
unzip config_oofv_1s.zip -d cfgs/
python run.py --config-path cfgs/config_oofv_1s
```
