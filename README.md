# V2N: Video to Notes

Companion code, trained checkpoint, and predicted MIDI for the anonymous ISMIR 2026 submission **"Multi-Task Multi-Frame Visual Piano Transcription"**.

This repository is anonymized for double-blind review.

## What is included

```
.
├── model/                  V2N architecture (ResNet-18 + Conformer + 4 BiLSTM heads)
├── criterions/             Multi-task loss (onset=2, others=1)
├── callbacks/              Eval / visualization callbacks
├── configs/oofv_1s/        Hydra config for the default 1s OOFV (onset+offset+frame+velocity) model
├── train.py                Training entry point
├── predict.py              Inference entry point (outputs per-file MIDI)
├── midi_eval.py            Evaluation (mir_eval wrapper with strict offset convention)
├── run.py                  Hydra pipeline launcher (preprocess → train → predict → midi_eval)
├── checkpoints/
│   └── v2n_pianovam.safetensors     Trained V2N PianoVAM weights (OOFV, 1s window, bfloat16)
├── predicted_midi/
│   ├── pianovam_test/  (9 files)    V2N predictions on PianoVAM v1.1 test split
│   ├── r3s_test/       (74 files)   V2N predictions on R3s test split
│   └── r3x_test/       (107 files)  V2N predictions on R3x test split
└── r3_package/                      R3 dataset setup + video–MIDI sync analysis
    ├── sync_analysis.json           Per-file sync offsets for all 895 R3 files
    ├── README.md                    R3 setup, sync method, training/eval commands
    ├── setup_r3_data.sh             Symlink R3 data into V2N layout
    ├── create_synccorrected_train.py  Sync-corrected TRAIN + original TEST split
    ├── eval_r3.sh                   Run V2N eval on R3s + R3x test sets
    └── merge_r3_zenodo.py           PPAN-style combined R3s+R3x training data
```

## R3 dataset setup and sync analysis

The discussion section of the paper reports systematic video–MIDI synchronization
issues in 70 of 895 R3 files (7.8%), measured by cross-correlating MIDI onset
impulse trains with video audio energy (10 ms resolution, ±3 s search). Per-file
offsets, the analysis method, and the scripts for setting up R3 with optional
sync-corrected training labels are in [`r3_package/`](r3_package/). See
[`r3_package/README.md`](r3_package/README.md) for the full reproduction recipe.

## Reproducing paper results

### Environment

```bash
conda create -n v2n python=3.11
conda activate v2n
pip install -r requirements.txt
```

### Data

- **PianoVAM v1.1** — https://huggingface.co/datasets/PianoVAM/PianoVAM_v1
- **R3** — Rach3 dataset; follow its original distribution channel.

Point `configs/oofv_1s/config.yaml` → `data_dir` at the local dataset root.

### Evaluation (predicted MIDI is already provided)

To reproduce Table 1 V2N rows directly from the included predictions:

```bash
# PianoVAM V2N row (strict offset convention matching paper Section 4.3)
python midi_eval.py \
    --pred_dir predicted_midi/pianovam_test \
    --gt_dir /path/to/PianoVAM_v1.0/MIDI \
    --onset_tolerance 0.05 \
    --offset_ratio 1e-6 \
    --offset_min_tolerance 0.05 \
    --output_path eval_pianovam_50ms.json

python midi_eval.py ... --onset_tolerance 0.1 --offset_min_tolerance 0.1 \
    --output_path eval_pianovam_100ms.json

# Same for r3s_test and r3x_test against the respective GT MIDI directories.
```

### Inference from the trained checkpoint

```bash
python predict.py \
    model_path=checkpoints/v2n_pianovam.safetensors \
    data_dir=/path/to/PianoVAM_v1.0 \
    output_dir=outputs/v2n_pianovam_inference
```

### Training from scratch

```bash
python run.py --config-path configs/oofv_1s stages=[preprocess,train,predict,midi_eval]
```

Expect ≈ 2 days on a single RTX 5080 (bfloat16, 100k steps for PianoVAM / 200k for R3).

## Key hyperparameters (from paper)

- Window: 1 s (25 frames at 25 fps), stride 1 frame at training, 0.5 s at inference
- Input: 800 × 144 grayscale, perspective-warped keyboard crop
- Optimizer: AdamW, lr 5e-4, weight decay 0.01, cosine schedule, 5% warmup
- Batch size 16 (via gradient accumulation), bfloat16
- Loss weights: onset = 2, offset = 1, key-hold = 1, velocity = 1
- Onset/offset labels: soft triangular kernel, ±2 frames
- Note decoding: onset + offset peak (strict offset convention)

## Evaluation convention

All reported F1 scores use `mir_eval` with a **strict offset convention**:
- `offset_ratio = 1e-6`
- `offset_min_tolerance = τ` where τ ∈ {50 ms, 100 ms}

So both onset and offset must match within τ. This differs from `mir_eval`'s default `max(0.2·duration, 50 ms)`.

## License

Code released for review purposes under CC BY 4.0. Model weights and predicted MIDI released for reproducibility of the submitted paper.
