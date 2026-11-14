<div align="center">

# V2N: Video to Notes

### Multi-Task Multi-Frame Visual Piano Transcription

**[Yonghyun Kim](https://yonghyunk1m.com)**<sup>♭,\*</sup> · **[Hoyeol Sohn](https://www.linkedin.com/in/hoyeol-sohn-127856227)**<sup>♯,\*</sup> · **[Juhan Nam](https://mac.kaist.ac.kr/~juhan/)**<sup>♯</sup> · **[Alexander Lerch](https://www.alexanderlerch.com/about/)**<sup>♭</sup>

<sub><sup>♭</sup> Music Informatics Group, Georgia Institute of Technology &nbsp;·&nbsp; <sup>♯</sup> Graduate School of Culture Technology, KAIST &nbsp;·&nbsp; <sup>\*</sup> Equal&nbsp;contribution</sub>

<sub>To appear at ISMIR 2026</sub>

[![arXiv](https://img.shields.io/badge/arXiv-2608.03419-b31b1b.svg)](https://arxiv.org/abs/2608.03419)
[![Project page](https://img.shields.io/badge/🌐_project_page-V2N-c99a43.svg)](https://huggingface.co/spaces/PianoVAM/V2N)
[![Checkpoint](https://img.shields.io/badge/checkpoint-download-2ea44f.svg)](https://github.com/yonghyunk1m/V2N/releases/tag/v0.1)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)

</div>

---

> **TL;DR.** **V2N (Video to Notes)** transcribes piano from top-view video alone, predicting onset, offset, key hold, and velocity for every note as complete MIDI. By watching the keys, it recovers physical key release and note velocity directly. It reaches state-of-the-art results on PianoVAM and R3.

V2N is a follow-up to **PianoVAM** ([ISMIR 2025](https://arxiv.org/abs/2509.08800), [code](https://github.com/yonghyunk1m/PianoVAM-Code)), the multimodal piano-performance dataset it trains and evaluates on.

### Why video

<div align="center">
<img src="assets/key_mechanics.png" width="92%" alt="Key mechanics: Key Hold from video spans key press to key release, while Audio Active from audio extends through the sustain pedal.">
</div>

<sub><b>Key Hold</b> (video) runs from key press to key release. <b>Audio Active</b> (audio) reaches further, extended by the sustain pedal, so the two agree only when the pedal is up. Once the pedal holds a note past its key-up, audio hears only the fading sound, not the release. V2N reads the key directly, and the same view shows velocity, how hard each key is&nbsp;struck.</sub>

## Highlights

|  |  |
|---|---|
| **Complete note attributes** | onset, offset, key hold, and velocity, giving full MIDI from video only |
| **Physical key release** | +Off F1 **89.5** on PianoVAM at 50 ms, against **55.4** for the best prior baseline. Audio cannot see key release under the sustain pedal. |
| **First VPT velocity** | +Vel F1 **82.8 / 84.5** at 50 / 100 ms on PianoVAM. No prior VPT system reports note-level velocity. |
| **PianoVAM Onset F1** | **94.7 / 97.0** at 50 / 100 ms, on par with the audio-visual Li et al. and ahead of every video baseline |
| **R3 Onset F1** | **78.8 / 91.7** on R3s at 50 / 100 ms, new state of the art on the R3 rehearsal benchmark |
| **Efficiency** | 28.2 M parameters, 125 GFLOPs per 1 s clip, real-time factor around 0.04 (RTX 5080, bfloat16) |

## How it works

<div align="center">
<img src="assets/architecture.png" width="100%" alt="V2N architecture: a modified ResNet-18 video module, a shared Conformer backbone, and four BiLSTM heads.">
</div>

<sub>One second of grayscale video (25 frames) runs through the <b>S2S video module</b> (a modified ResNet-18) and a shared backbone of <b>three Conformer convolution blocks</b>, then into <b>four BiLSTM heads</b> for onset, offset, key hold, and velocity. Offset-guided decoding turns the four probability streams into MIDI note events.</sub>

## What's in this repo

```
model/            V2N architecture (S2S ResNet-18, 3 Conformer conv blocks, 4 BiLSTM heads)
criterions/       Multi-task loss (onset weighted 2, offset/key-hold/velocity weighted 1)
callbacks/        Evaluation and pianoroll-visualization callbacks
data/             Dataset, video-to-HDF5 preprocessing, MIDI labelers, augmentation
configs/oofv_1s/  Hydra config for the default 1 s onset+offset+frame+velocity model
utils/            Weights & Biases helpers
run.py            Pipeline launcher (preprocess, train, predict, midi_eval)
train.py          Training entry point
predict.py        Inference: video to MIDI
midi_eval.py      Evaluation (mir_eval, strict offset convention)
checkpoints/      Trained weights. Download from Release v0.1 (see checkpoints/README.md)
predicted_midi/   V2N test-split predictions: PianoVAM (9), R3s (74), R3x (107)
r3_package/       R3 setup and per-file video-MIDI sync analysis (sync_analysis.json)
```

## Installation

```bash
git clone https://github.com/yonghyunk1m/V2N
cd V2N
conda create -n v2n python=3.11 && conda activate v2n
pip install -r requirements.txt
```

## Transcribe video to MIDI

V2N runs on a preprocessed keyboard crop, per-split HDF5 files at `<data_dir>/processed_v2/<split>/pianovam_v2.hdf5`. Build it once from the raw dataset (a perspective warp onto the annotated keyboard corners), download the checkpoint, then transcribe.

```bash
# 1) preprocess raw video into the HDF5 (videos + metadata.json + label TSVs under data_dir)
python run.py --config-path configs/oofv_1s 'stages=[preprocess]' data_dir=/path/to/PianoVAM_v1.1

# 2) download the checkpoint (see checkpoints/README.md), then transcribe to MIDI
python predict.py --config-path configs/oofv_1s \
    eval.eval_ckpt=checkpoints/v2n_pianovam.safetensors \
    data_dir=/path/to/PianoVAM_v1.1 \
    output_dir=outputs/v2n_pianovam
```

Predicted MIDI is written under `output_dir`. To run on your own footage, apply the same preprocessing first: a perspective warp onto an 800 × 144 keyboard crop from annotated corners (see [`data/preprocess_video.py`](data/preprocess_video.py)).

## Evaluation and reproducing the paper

Score predicted MIDI against ground-truth MIDI with `mir_eval`. The exact test-split predictions ship in [`predicted_midi/`](predicted_midi/), so you can regenerate the Table 1 V2N rows without re-running the model.

```bash
python midi_eval.py \
    --pred_dir predicted_midi/pianovam_test \
    --gt_dir   /path/to/PianoVAM_v1.1/MIDI \
    --onset_tolerance 0.05 --offset_ratio 1e-6 --offset_min_tolerance 0.05 \
    --output_path eval_pianovam_50ms.json
# 100 ms:  --onset_tolerance 0.1  --offset_min_tolerance 0.1
```

This gives **Onset 94.7 / 97.0**, **+Off 89.5 / 95.5**, **+Vel 82.8 / 84.5**, **+Off+Vel 78.3 / 83.2** (F1 %, at 50 / 100 ms). Repeat with `r3s_test` and `r3x_test` against the matching ground-truth MIDI.

<div align="center">
<img src="assets/pianoroll.png" width="100%" alt="Piano-roll comparison on a PianoVAM excerpt: Ground Truth, Li et al., PPAN, and V2N.">
</div>

<sub>Qualitative comparison on a PianoVAM excerpt. Li et al.'s offsets collapse to near-zero duration and PPAN outputs a constant velocity, while V2N reconstructs both the note durations and the dynamic contour of the ground truth.</sub>

**Strict offset convention.** All reported F1 uses `offset_ratio = 1e-6` with `offset_min_tolerance` set to the onset tolerance τ (50 or 100 ms), so onset and offset must both match within τ. This is stricter than `mir_eval`'s default of `max(0.2 × duration, 50 ms)`, and it reflects physical key release.

## Training from scratch

```bash
python run.py --config-path configs/oofv_1s 'stages=[preprocess,train,predict,midi_eval]' data_dir=/path/to/PianoVAM_v1.1
```

Training takes about 2 days on a single RTX 5080 (bfloat16, 100k steps for PianoVAM and 200k for R3).

**Key hyperparameters.** 1 s window (25 frames at 25 fps), 800 × 144 grayscale keyboard crop. AdamW (lr 5e-4, weight decay 0.01) with a cosine schedule and 5 % warmup. Effective batch size 16. Loss weights are onset 2 and the other three heads 1. Soft triangular onset and offset kernels (±2 frames). Offset-guided note decoding.

## Datasets

| Dataset | Content | Access |
|---|---|---|
| **PianoVAM v1.1** | 107 top-view Disklavier practice videos with synchronized MIDI | [🤗 dataset](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1), [code](https://github.com/yonghyunk1m/PianoVAM-Code) |
| **R3 (Rach3)** | 31 h of rehearsal video. R3s is Rachmaninoff Concerto No. 3, R3x is mixed repertoire. | see [`r3_package/README.md`](r3_package/README.md) |

`r3_package/` also ships `sync_analysis.json`, the per-file video-MIDI offsets for all 895 R3 files (70 exceed 200 ms), along with scripts for the optional sync-corrected training setup described in the paper's Discussion.

## Citation

```bibtex
@inproceedings{kim2026v2n,
  title={Multi-Task Multi-Frame Visual Piano Transcription},
  author={Kim, Yonghyun and Sohn, Hoyeol and Nam, Juhan and Lerch, Alexander},
  booktitle={Proceedings of the 27th International Society for Music Information Retrieval Conference (ISMIR)},
  year={2026},
  address={Abu Dhabi, UAE},
  eprint={2608.03419},
  archivePrefix={arXiv},
  primaryClass={cs.SD}
}
```

V2N trains on PianoVAM. If you use this repository, please also cite:

```bibtex
@inproceedings{kim2025pianovam,
  title={PianoVAM: A Multimodal Piano Performance Dataset},
  author={Kim, Yonghyun and Park, Junhyung and Bae, Joonhyung and Kim, Kirak and Kwon, Taegyun and Lerch, Alexander and Nam, Juhan},
  booktitle={Proceedings of the 26th International Society for Music Information Retrieval Conference (ISMIR)},
  year={2025},
  address={Daejeon, South Korea}
}
```

## Acknowledgements

V2N builds on the **Sight-to-Sound (S2S)** visual feature extractor and the **Conformer** convolution module, and it adapts the multi-task paradigm of **Onsets and Frames** to vision. Evaluation uses [`mir_eval`](https://github.com/craffel/mir_eval). The datasets are [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) and the R3 (Rach3) rehearsal corpus. Full references are in the paper.

## License

The code is released under the **MIT License** (see [LICENSE](LICENSE)). Trained weights and predicted MIDI follow the license of the data they come from:

| Artifact | Data | License |
|---|---|---|
| `v2n_pianovam.safetensors` (release v0.1) | PianoVAM | CC BY-NC 4.0 |
| `predicted_midi/pianovam_test` | PianoVAM | CC BY-NC 4.0 |
| `predicted_midi/r3s_test`, `predicted_midi/r3x_test` | R3 | CC BY-NC-SA 4.0 |

See the [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) and [R3](https://zenodo.org/records/15921293) dataset licenses.
