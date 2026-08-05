"""
predict.py — Coverage/segment inference with MIDI output.

Loads a trained model checkpoint, runs inference on the test split,
stitches per-window logits into per-song predictions, decodes notes,
and saves predicted MIDI files plus a coverage-aware manifest.

Usage:
    python predict.py --config-path configs/oofv_1s

Called from run.py:
    from predict import predict
    predict(cfg)
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from mir_eval.util import midi_to_hz
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import load_file as load_safetensors
from torch.utils.data import DataLoader
from transformers.trainer_utils import get_last_checkpoint
from tqdm import tqdm

from data.dataset import AudioDataset, AudioVisualDataset, VPTCollator, VPTDataset
from model.decoding import BaseDecoder, NoteEvents
from data.midi import save_midi

SongWindow = tuple[int, int, dict[str, torch.Tensor]]
SongWindows = dict[str, list[SongWindow]]


# ─────────────────────────────────────────────────────────────────────────
# Logit stitching (shared: also imported by callbacks/eval.py)
# ─────────────────────────────────────────────────────────────────────────

STITCH_STRATEGIES = ("center", "average")


def stitch_center(
    windows: list[SongWindow],
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Stitch windows keeping only the center portion of each.

    Overlap is split at the midpoint between adjacent windows.

    Args:
        windows: List of (frame_start, frame_end, logits_dict).

    Returns:
        (merged_logits, covered_start, covered_end).
    """
    windows = sorted(windows, key=lambda w: w[0])
    n_windows = len(windows)

    covered_start = windows[0][0]
    covered_end = windows[-1][1]
    n_frames = covered_end - covered_start

    keys = list(windows[0][2].keys())
    n_keys = windows[0][2][keys[0]].shape[-1]
    merged = {k: torch.zeros(n_frames, n_keys) for k in keys}

    for i, (fs, fe, logits) in enumerate(windows):
        if i == 0:
            keep_start = fs
        else:
            keep_start = (fs + windows[i - 1][1]) // 2

        if i == n_windows - 1:
            keep_end = fe
        else:
            keep_end = (fe + windows[i + 1][0]) // 2

        local_s = keep_start - fs
        local_e = keep_end - fs
        merged_s = keep_start - covered_start
        merged_e = keep_end - covered_start

        for k in keys:
            merged[k][merged_s:merged_e] = logits[k][local_s:local_e]

    return merged, covered_start, covered_end


def stitch_average(
    windows: list[SongWindow],
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Overlap-average window logits into a single contiguous tensor.

    For frames covered by multiple windows, logits are averaged.
    """
    covered_start = min(fs for fs, _, _ in windows)
    covered_end = max(fe for _, fe, _ in windows)
    n_frames = covered_end - covered_start

    keys = list(windows[0][2].keys())
    n_keys = windows[0][2][keys[0]].shape[-1]

    sums = {k: torch.zeros(n_frames, n_keys) for k in keys}
    counts = torch.zeros(n_frames, 1)

    for frame_start, frame_end, logits in windows:
        s = frame_start - covered_start
        e = frame_end - covered_start
        for k in keys:
            sums[k][s:e] += logits[k]
        counts[s:e] += 1

    counts = counts.clamp(min=1)
    merged = {k: sums[k] / counts for k in keys}
    return merged, covered_start, covered_end


STITCH_FNS = {"center": stitch_center, "average": stitch_average}


def resolve_checkpoint_path(
    output_dir: Path,
    explicit_ckpt: str | None = None,
) -> str:
    """Resolve a checkpoint path from an explicit override or output dir."""
    if explicit_ckpt:
        return str(explicit_ckpt)

    last = get_last_checkpoint(str(output_dir))
    if last is None:
        raise FileNotFoundError(
            f"No checkpoint found in {output_dir}. "
            "Set eval.eval_ckpt or run training first."
        )
    print(f"  Auto-detected last checkpoint: {last}")
    return last


def load_transcriber_state_dict(checkpoint_path: str) -> dict[str, torch.Tensor]:
    """Load a transcriber state dict from a checkpoint path or directory."""
    ckpt = Path(checkpoint_path)
    if ckpt.is_dir():
        safetensors_file = ckpt / "model.safetensors"
        bin_file = ckpt / "pytorch_model.bin"
        if safetensors_file.exists():
            state_dict = load_safetensors(str(safetensors_file), device="cpu")
        elif bin_file.exists():
            state_dict = torch.load(str(bin_file), map_location="cpu", weights_only=False)
        else:
            raise FileNotFoundError(f"No model file found in {ckpt}")
        return {
            k.removeprefix("transcriber."): v
            for k, v in state_dict.items()
            if k.startswith("transcriber.")
        }

    # Bare checkpoint file: support both safetensors (e.g. the released
    # checkpoints/v2n_pianovam.safetensors) and torch-pickled state dicts.
    if ckpt.suffix == ".safetensors":
        state_dict = load_safetensors(str(ckpt), device="cpu")
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # Trainer checkpoints store weights under a "transcriber." prefix; strip it
    # when present so standalone exports and Trainer checkpoints load alike.
    if any(k.startswith("transcriber.") for k in state_dict):
        return {
            k.removeprefix("transcriber."): v
            for k, v in state_dict.items()
            if k.startswith("transcriber.")
        }
    return state_dict


def instantiate_transcriber(cfg: DictConfig) -> torch.nn.Module:
    """Instantiate a transcriber and its feature extractors from config."""
    extractors = {}
    if "feature_extractor" in cfg.model:
        extractors["feature_extractor"] = hydra.utils.instantiate(cfg.model.feature_extractor)
    if "audio_feature_extractor" in cfg.model:
        extractors["audio_feature_extractor"] = hydra.utils.instantiate(cfg.model.audio_feature_extractor)
    return hydra.utils.instantiate(cfg.model.transcriber, **extractors)


def load_transcriber_from_cfg(
    cfg: DictConfig,
    device: torch.device,
    *,
    checkpoint_path: str | None = None,
    checkpoint_search_dir: Path | None = None,
) -> tuple[torch.nn.Module, str]:
    """Instantiate a transcriber, load weights, and move it to device."""
    explicit_ckpt = cfg.eval.get("eval_ckpt") if "eval" in cfg else None
    search_dir = checkpoint_search_dir

    if checkpoint_path is None:
        if search_dir is None:
            output_dir_value = cfg.get("output_dir")
            if output_dir_value is None:
                raise ValueError("checkpoint resolution requires cfg.output_dir or checkpoint_search_dir")
            output_dir_str = str(output_dir_value)
            if "${" in output_dir_str:
                raise ValueError(
                    "cfg.output_dir contains unresolved interpolation; "
                    "pass checkpoint_search_dir or an explicit checkpoint path."
                )
            search_dir = Path(output_dir_str)
        checkpoint_path = resolve_checkpoint_path(search_dir, explicit_ckpt)

    print(f"Loading checkpoint: {checkpoint_path}")
    transcriber = instantiate_transcriber(cfg)
    transcriber.load_state_dict(load_transcriber_state_dict(checkpoint_path))
    transcriber = transcriber.to(device)
    transcriber.eval()
    return transcriber, checkpoint_path


def ensemble_enabled(cfg: DictConfig) -> bool:
    """Return whether multi-checkpoint ensembling is enabled."""
    ensemble_cfg = cfg.eval.get("ensemble")
    return bool(ensemble_cfg is not None and ensemble_cfg.get("enabled", False))


def load_ensemble_member_specs(
    cfg: DictConfig,
) -> list[tuple[DictConfig, Path, str | None]]:
    """Load ensemble member configs and optional checkpoint overrides."""
    ensemble_cfg = cfg.eval.get("ensemble")
    if ensemble_cfg is None:
        raise ValueError("ensemble mode requires cfg.eval.ensemble")

    config_paths = [Path(str(path)) for path in ensemble_cfg.get("config_paths", [])]
    if not config_paths:
        raise ValueError("ensemble mode requires at least one eval.ensemble.config_paths entry")

    ckpt_paths = [None if path is None else str(path) for path in ensemble_cfg.get("checkpoint_paths", [])]
    if ckpt_paths and len(ckpt_paths) != len(config_paths):
        raise ValueError(
            "eval.ensemble.checkpoint_paths must match eval.ensemble.config_paths length"
        )

    specs = []
    for idx, config_path in enumerate(config_paths):
        member_cfg = OmegaConf.load(str(config_path))
        checkpoint_path = ckpt_paths[idx] if ckpt_paths else None
        specs.append((member_cfg, config_path, checkpoint_path))
    return specs


def ensure_matching_song_sets(song_window_sets: list[SongWindows]) -> None:
    """Ensure every ensemble member produced the same song/window layout."""
    if not song_window_sets:
        raise ValueError("expected at least one song-window set")

    reference = song_window_sets[0]
    reference_record_times = set(reference)

    for member_idx, song_windows in enumerate(song_window_sets[1:], start=1):
        if set(song_windows) != reference_record_times:
            raise ValueError(
                f"ensemble member {member_idx} produced different songs than member 0"
            )

    for record_time, reference_windows in reference.items():
        reference_intervals = sorted((frame_start, frame_end) for frame_start, frame_end, _ in reference_windows)
        for member_idx, song_windows in enumerate(song_window_sets[1:], start=1):
            member_windows = song_windows[record_time]
            member_intervals = sorted((frame_start, frame_end) for frame_start, frame_end, _ in member_windows)
            if member_intervals != reference_intervals:
                raise ValueError(
                    f"ensemble member {member_idx} has mismatched windows for {record_time}"
                )


def collect_ensemble_song_windows(
    cfg: DictConfig,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[SongWindows], list[dict[str, str]]]:
    """Run inference for each ensemble member and collect per-song windows."""
    member_specs = load_ensemble_member_specs(cfg)
    all_song_windows: list[SongWindows] = []
    member_info: list[dict[str, str]] = []

    for member_cfg, config_path, checkpoint_override in member_specs:
        print(f"Loading ensemble member config: {config_path}")
        checkpoint_search_dir = config_path.parent.parent
        model, checkpoint_path = load_transcriber_from_cfg(
            member_cfg,
            device,
            checkpoint_path=checkpoint_override,
            checkpoint_search_dir=checkpoint_search_dir,
        )
        member_song_windows = collect_song_windows(model, loader, device)
        all_song_windows.append(member_song_windows)
        member_info.append(
            {
                "config_path": str(config_path),
                "checkpoint": checkpoint_path,
            }
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ensure_matching_song_sets(all_song_windows)
    return all_song_windows, member_info


def clear_midi_outputs(directory: Path) -> int:
    """Remove stale MIDI files from a prediction output directory."""
    removed = 0
    directory.mkdir(parents=True, exist_ok=True)
    for midi_path in directory.glob("*.mid"):
        midi_path.unlink()
        removed += 1
    return removed


def collect_song_windows(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> SongWindows:
    """Run batched inference and group window outputs by record_time."""
    song_windows: SongWindows = defaultdict(list)

    for batch in tqdm(loader, desc="Inference"):
        # Move all tensor inputs to device (skip labels and meta)
        model_kwargs = {}
        for k, v in batch.items():
            if k in ("labels", "meta"):
                continue
            if isinstance(v, torch.Tensor):
                model_kwargs[k] = v.to(device)

        with torch.no_grad():
            outputs = model(**model_kwargs)

        meta = batch["meta"]
        batch_size = next(iter(model_kwargs.values())).shape[0]
        for batch_idx in range(batch_size):
            outputs_b = {k: v[batch_idx].cpu() for k, v in outputs.items()}
            record_time = meta["record_time"][batch_idx]
            frame_start = int(meta["frame_start"][batch_idx])
            frame_end = int(meta["frame_end"][batch_idx])
            song_windows[record_time].append((frame_start, frame_end, outputs_b))

    return dict(song_windows)


def merge_coverage_intervals(windows: list[SongWindow]) -> list[tuple[int, int]]:
    """Merge overlapping/adjacent frame intervals from song windows."""
    if not windows:
        return []

    intervals = sorted((int(frame_start), int(frame_end)) for frame_start, frame_end, _ in windows)
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]

    for frame_start, frame_end in intervals[1:]:
        last = merged[-1]
        if frame_start <= last[1]:
            last[1] = max(last[1], frame_end)
        else:
            merged.append([frame_start, frame_end])

    return [(frame_start, frame_end) for frame_start, frame_end in merged]


def build_coverage_summary(
    windows: list[SongWindow],
    n_frames_total: int,
    fps: float,
) -> dict[str, Any]:
    """Summarize per-song frame coverage for manifest/evaluation use."""
    if not windows:
        raise ValueError("coverage requires at least one window")

    intervals_frames = merge_coverage_intervals(windows)
    span_start_frame = intervals_frames[0][0]
    span_end_frame = intervals_frames[-1][1]
    covered_frames = sum(frame_end - frame_start for frame_start, frame_end in intervals_frames)

    return {
        "span_start_frame": span_start_frame,
        "span_end_frame": span_end_frame,
        "span_start_sec": span_start_frame / fps,
        "span_end_sec": span_end_frame / fps,
        "coverage_intervals_frames": [[frame_start, frame_end] for frame_start, frame_end in intervals_frames],
        "coverage_intervals_sec": [[frame_start / fps, frame_end / fps] for frame_start, frame_end in intervals_frames],
        "covered_frames": covered_frames,
        "coverage_percent": covered_frames / max(n_frames_total, 1),
        "is_full_coverage": covered_frames >= n_frames_total,
        "num_windows": len(windows),
    }


def resolve_gt_midi_path(record_time: str, gt_dir: Path) -> Path:
    """Resolve the expected raw GT MIDI path for a song."""
    return gt_dir / f"{record_time}.mid"


def stitch_song_windows(
    windows: list[SongWindow],
    stitch_fn,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Return stitched logits and covered span for one song."""
    if len(windows) == 1:
        frame_start, frame_end, outputs = windows[0]
        return outputs, frame_start, frame_end
    return stitch_fn(windows)


def build_manifest_item(
    record_time: str,
    pred_path: Path,
    raw_gt_path: Path,
    n_frames_total: int,
    coverage: dict[str, Any],
) -> dict[str, Any]:
    """Create a serializable manifest entry for one predicted song."""
    return {
        "record_time": record_time,
        "pred_midi": str(pred_path),
        "raw_gt_midi": str(raw_gt_path),
        "raw_gt_exists": raw_gt_path.exists(),
        "n_frames_total": n_frames_total,
        **coverage,
    }


# ─────────────────────────────────────────────────────────────────────────
# NoteEvents → MIDI file
# ─────────────────────────────────────────────────────────────────────────

def notes_to_midi(
    notes: NoteEvents,
    out_path: Path,
    fps: float,
    min_midi: int,
) -> None:
    """Convert NoteEvents to a MIDI file.

    Transforms frame-based intervals to seconds and pitch bin indices to Hz.
    """
    if len(notes) == 0:
        save_midi(
            str(out_path),
            np.array([], dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.array([], dtype=np.float64),
        )
        return

    intervals_sec = notes.intervals.astype(np.float64) / fps
    pitches_hz = midi_to_hz(notes.pitches.astype(np.float64) + min_midi)
    velocities = notes.velocities.astype(np.float64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_midi(str(out_path), pitches_hz, intervals_sec, velocities)


# ─────────────────────────────────────────────────────────────────────────
# Main prediction logic
# ─────────────────────────────────────────────────────────────────────────

def _resolve_dataset_cls(cfg: DictConfig):
    """Select dataset class based on config."""
    target = cfg.dataset.get("_target_")
    if target:
        return hydra.utils.get_class(target)

    has_visual = "feature_extractor" in cfg.model
    has_audio = "audio_feature_extractor" in cfg.model

    if has_visual and has_audio:
        return AudioVisualDataset
    elif has_audio:
        return AudioDataset
    else:
        return VPTDataset


def predict(cfg: DictConfig) -> None:
    """Run coverage/segment inference and save MIDI files.

    Args:
        cfg: Full Hydra DictConfig.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_key = "test"
    use_ensemble = ensemble_enabled(cfg)

    # ── Output dirs ────────────────────────────────────────────────────
    pred_midi_dir = Path(cfg.eval.pred_dir)
    removed_pred = clear_midi_outputs(pred_midi_dir)
    if removed_pred:
        print(f"Cleared stale predicted MIDI files: {removed_pred}")

    # ── Decoder ────────────────────────────────────────────────────────
    fps = float(cfg.dataset.fps)
    min_midi = int(cfg.dataset.min_midi)
    decoder: BaseDecoder = hydra.utils.instantiate(cfg.eval.decoding, fps=fps)

    # ── Dataset (coverage/segment sampling) ────────────────────────────
    dataset_cls = _resolve_dataset_cls(cfg)
    dataset = dataset_cls(cfg, split_key=split_key)
    collator = VPTCollator()
    batch_size = int(cfg.dataset[split_key].batch_size)
    gt_dir = Path(cfg.eval.gt_dir)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=int(cfg.dataset.dataloader.num_workers),
        pin_memory=bool(cfg.dataset.dataloader.pin_memory),
        persistent_workers=bool(cfg.dataset.dataloader.persistent_workers),
    )

    stitch_strategy = str(cfg.eval.predict.stitch_strategy)
    stitch_fn = STITCH_FNS[stitch_strategy]

    print(f"Running inference ({len(dataset)} windows, batch_size={batch_size}, stitch={stitch_strategy})...")
    manifest_extra: dict[str, Any] = {}
    if use_ensemble:
        all_song_windows, ensemble_members = collect_ensemble_song_windows(cfg, loader, device)
        song_windows = all_song_windows[0]
        manifest_checkpoint: str | None = "ensemble"
        manifest_extra["ensemble_members"] = ensemble_members
    else:
        transcriber, checkpoint_path = load_transcriber_from_cfg(cfg, device)
        song_windows = collect_song_windows(transcriber, loader, device)
        manifest_checkpoint = checkpoint_path

    # ── Per-song: stitch → decode → MIDI ──────────────────────────────
    rt_to_vidx: dict[str, int] = {
        v["record_time"]: i for i, v in enumerate(dataset.videos)
    }

    manifest_items = []

    print(f"Decoding {len(song_windows)} songs...")
    for record_time, windows in tqdm(song_windows.items(), desc="Decoding"):
        video_idx = rt_to_vidx[record_time]
        n_frames_total = int(dataset.videos[video_idx]["n_frames"])
        coverage = build_coverage_summary(windows, n_frames_total, fps)

        if use_ensemble:
            merged = {}
            merged_span = None
            for member_song_windows in all_song_windows:
                member_merged, member_start, member_end = stitch_song_windows(
                    member_song_windows[record_time],
                    stitch_fn,
                )
                member_span = (member_start, member_end)
                if merged_span is None:
                    merged_span = member_span
                elif member_span != merged_span:
                    raise ValueError(
                        f"ensemble stitch span mismatch for {record_time}: {member_span} != {merged_span}"
                    )

                overlapping_keys = sorted(set(merged).intersection(member_merged))
                if overlapping_keys:
                    raise ValueError(
                        f"ensemble members produced overlapping prediction keys for {record_time}: {overlapping_keys}"
                    )
                merged.update(member_merged)
        else:
            merged, _, _ = stitch_song_windows(windows, stitch_fn)

        # Decode predictions → NoteEvents → MIDI
        pred_notes = decoder(merged)
        pred_path = pred_midi_dir / f"{record_time}.mid"
        notes_to_midi(pred_notes, pred_path, fps, min_midi)
        raw_gt_path = resolve_gt_midi_path(record_time, gt_dir)
        manifest_items.append(
            build_manifest_item(
                record_time=record_time,
                pred_path=pred_path,
                raw_gt_path=raw_gt_path,
                n_frames_total=n_frames_total,
                coverage=coverage,
            )
        )

    # ── Save manifest ──────────────────────────────────────────────────
    manifest = {
        "checkpoint": manifest_checkpoint,
        "split": split_key,
        "stitch_strategy": stitch_strategy,
        "gt_dir": str(gt_dir),
        "gt_source": "raw_midi",
        "matching_policy": "stem_intersection",
        "fps": fps,
        "min_midi": min_midi,
        "decoder": str(cfg.eval.decoding._target_),
        "items": manifest_items,
    }
    manifest.update(manifest_extra)

    manifest_path = Path(cfg.eval.coverage_manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved {len(manifest_items)} predicted MIDI files -> {pred_midi_dir}")
    print(f"Manifest: {manifest_path}")


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig) -> None:
    predict(cfg)


if __name__ == "__main__":
    main()
