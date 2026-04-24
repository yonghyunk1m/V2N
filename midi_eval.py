"""
midi_eval.py — MIDI-level evaluation using mir_eval.

Compares predicted and ground-truth MIDI directories, computing
note-level precision/recall/F1 with and without offsets and velocity.

By default, MIDI parsing uses physical key-release offsets (no sustain-pedal
extension) so offset-aware metrics align with PianoVAM's key_press semantics.
Pedal-extended offsets can still be enabled explicitly via the CLI/API.

Optionally consumes a coverage-aware manifest from predict.py so that
raw GT MIDI can be sliced to only the predicted portions of each song.

Standalone (primary):
    python midi_eval.py --pred_dir outputs/.../pred_midi \
                        --gt_dir /path/to/raw/MIDI \
                        --coverage_manifest outputs/.../predict_manifest.json \
                        --onset_tolerance 0.05 \
                        --output_path outputs/.../midi_eval.json

Called from run.py:
    from midi_eval import midi_eval
    midi_eval(cfg)
"""

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mido
import numpy as np
from mir_eval.multipitch import evaluate as evaluate_frames
from mir_eval.transcription import precision_recall_f1_overlap as evaluate_notes
from mir_eval.transcription_velocity import (
    precision_recall_f1_overlap as evaluate_notes_with_velocity,
)
from mir_eval.util import midi_to_hz
from scipy.stats import hmean

from model.decoding import NoteEvents

evaluate_notes_any: Any = evaluate_notes
evaluate_notes_with_velocity_any: Any = evaluate_notes_with_velocity
eps = sys.float_info.epsilon


# ─────────────────────────────────────────────────────────────────────────
# MIDI parsing
# ─────────────────────────────────────────────────────────────────────────

def parse_midi(path: str, extend_pedal: bool = False) -> np.ndarray:
    """Parse a MIDI file into an (N, 4) array: onset, offset, note, velocity.

    Args:
        path: MIDI file path.
        extend_pedal: If True, extend note offsets through sustain pedal (CC64).
            If False (default), keep physical key-release offsets so evaluation
            matches PianoVAM key_press semantics.

    Based on onsets-and-frames
    (https://github.com/jongwook/onsets-and-frames).
    """
    midi = mido.MidiFile(path)

    time = 0.0
    sustain = False
    events: list[dict] = []

    for message in midi:
        time += message.time

        if (
            message.type == "control_change"
            and message.control == 64
            and (message.value >= 64) != sustain
        ):
            sustain = message.value >= 64
            event_type = "sustain_on" if sustain else "sustain_off"
            events.append(dict(
                index=len(events), time=time, type=event_type,
                note=None, velocity=0,
            ))

        if "note" in message.type:
            velocity = message.velocity if message.type == "note_on" else 0
            events.append(dict(
                index=len(events), time=time, type="note",
                note=message.note, velocity=velocity, sustain=sustain,
            ))

    notes = []
    for i, onset in enumerate(events):
        if onset["velocity"] == 0:
            continue

        offset = next(
            n for n in events[i + 1:]
            if n["note"] == onset["note"] or n is events[-1]
        )

        if extend_pedal and offset["sustain"] and offset is not events[-1]:
            offset = next(
                n for n in events[offset["index"] + 1:]
                if n["type"] == "sustain_off"
                or n["note"] == onset["note"]
                or n is events[-1]
            )

        notes.append((
            onset["time"], offset["time"], onset["note"], onset["velocity"],
        ))

    return np.array(notes) if notes else np.zeros((0, 4), dtype=np.float64)


def note_events_to_midi_notes(
    notes: NoteEvents,
    fps: float,
    min_midi: int,
) -> np.ndarray:
    """Convert decoded NoteEvents into an (N, 4) MIDI-note array."""
    if len(notes) == 0:
        return np.zeros((0, 4), dtype=np.float64)

    intervals_sec = notes.intervals.astype(np.float64) / fps
    pitches = notes.pitches.astype(np.float64) + min_midi
    velocities = np.clip(np.round(notes.velocities.astype(np.float64) * 127.0), 0.0, 127.0)
    return np.column_stack([intervals_sec, pitches, velocities]).astype(np.float64)


# ─────────────────────────────────────────────────────────────────────────
# mir_eval conversion
# ─────────────────────────────────────────────────────────────────────────

def _to_mir_eval(
    notes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert (N, 4) notes to (intervals, pitches_hz, velocities_0to1)."""
    if notes.shape[0] == 0:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    intervals = notes[:, 0:2].astype(np.float64)
    # mir_eval requires strictly positive durations; enforce a 1ms floor to
    # tolerate zero-duration notes that occur in some GT/pred files.
    intervals[:, 1] = np.maximum(intervals[:, 1], intervals[:, 0] + 1e-3)
    pitches_hz = np.array(
        [midi_to_hz(int(n)) for n in notes[:, 2]], dtype=np.float64,
    )
    velocities = (notes[:, 3].astype(np.float64) / 127.0).clip(0.0, 1.0)
    return intervals, pitches_hz, velocities


def load_coverage_manifest(path: Path | None) -> dict[str, dict[str, Any]]:
    """Load predict manifest items keyed by record_time, or return empty."""
    if path is None or not path.exists():
        return {}

    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("items", [])
    return {
        str(item["record_time"]): item
        for item in items
        if "record_time" in item
    }


def slice_notes_by_coverage(
    notes: np.ndarray,
    coverage_intervals_sec: list[list[float]] | None,
    span_start_sec: float,
    include_intersections: bool = False,
) -> np.ndarray:
    """Restrict raw MIDI notes to covered intervals and shift to local time.

    By default, only notes whose onsets fall inside coverage are kept. This is
    appropriate for onset-based note metrics, where notes that begin before the
    visible span should not be counted. When include_intersections=True, any
    note intersecting a covered interval is clipped to that interval; this is
    used for frame metrics so sustained notes crossing a span boundary are not
    dropped.
    """
    if notes.shape[0] == 0 or not coverage_intervals_sec:
        return notes.copy()

    sliced = []
    for onset, offset, pitch, velocity in notes:
        for interval_start, interval_end in coverage_intervals_sec:
            if include_intersections:
                clipped_onset = max(float(onset), float(interval_start))
                clipped_offset = min(float(offset), float(interval_end))
                if clipped_offset > clipped_onset:
                    sliced.append((
                        clipped_onset - span_start_sec,
                        clipped_offset - span_start_sec,
                        float(pitch),
                        float(velocity),
                    ))
                    break
                continue

            if interval_start <= onset < interval_end:
                clipped_offset = min(float(offset), float(interval_end))
                if clipped_offset > onset:
                    sliced.append((
                        float(onset) - span_start_sec,
                        clipped_offset - span_start_sec,
                        float(pitch),
                        float(velocity),
                    ))
                break

    if not sliced:
        return np.zeros((0, 4), dtype=np.float64)
    return np.array(sliced, dtype=np.float64)


def notes_to_multipitch(
    notes: np.ndarray,
    fps: float,
    duration_sec: float,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Rasterize note arrays into mir_eval multipitch inputs."""
    n_frames = max(int(np.ceil(duration_sec * fps)), 1)
    roll = np.zeros((n_frames, 128), dtype=np.uint8)

    for onset, offset, pitch, _ in notes:
        pitch_idx = int(round(float(pitch)))
        if not 0 <= pitch_idx < 128:
            continue
        start = int(np.floor(float(onset) * fps))
        end = int(np.ceil(float(offset) * fps))
        start = min(max(start, 0), n_frames)
        end = min(max(end, 0), n_frames)
        if end <= start:
            end = min(start + 1, n_frames)
        if start < n_frames:
            roll[start:end, pitch_idx] = 1

    times = np.arange(n_frames, dtype=np.float64) / fps
    freqs: List[np.ndarray] = []
    for frame_idx in range(n_frames):
        active = np.flatnonzero(roll[frame_idx])
        if active.size == 0:
            freqs.append(np.zeros((0,), dtype=np.float64))
        else:
            freqs.append(midi_to_hz(active.astype(np.float64)))
    return times, freqs


def score_frame_arrays(
    ref: np.ndarray,
    est: np.ndarray,
    fps: float,
    duration_sec: float,
) -> Dict[str, float]:
    """Evaluate frame-level multipitch metrics for note arrays."""
    ref_t, ref_f = notes_to_multipitch(ref.astype(np.float64), fps, duration_sec)
    est_t, est_f = notes_to_multipitch(est.astype(np.float64), fps, duration_sec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        frame_m = evaluate_frames(ref_t, ref_f, est_t, est_f)
    return {
        "frame/precision": float(frame_m["Precision"]),
        "frame/recall": float(frame_m["Recall"]),
        "frame/f1": float(hmean([frame_m["Precision"] + eps, frame_m["Recall"] + eps]) - eps),
        "frame/accuracy": float(frame_m["Accuracy"]),
        "frame/substitution_error": float(frame_m["Substitution Error"]),
        "frame/miss_error": float(frame_m["Miss Error"]),
        "frame/false_alarm_error": float(frame_m["False Alarm Error"]),
        "frame/total_error": float(frame_m["Total Error"]),
    }


# ─────────────────────────────────────────────────────────────────────────
# Per-pair scoring
# ─────────────────────────────────────────────────────────────────────────

def score_note_arrays(
    ref: np.ndarray,
    est: np.ndarray,
    onset_tolerance: float,
    offset_ratio: float,
    velocity_tolerance: float,
    offset_min_tolerance: float | None = None,
) -> Dict[str, float]:
    """Evaluate a single pair of note arrays."""
    i_ref, p_ref, v_ref = _to_mir_eval(ref.astype(np.float64))
    i_est, p_est, v_est = _to_mir_eval(est.astype(np.float64))

    off_kwargs = {"offset_ratio": offset_ratio}
    if offset_min_tolerance is not None:
        off_kwargs["offset_min_tolerance"] = offset_min_tolerance

    # Note (onset only)
    p, r, f, o = evaluate_notes_any(
        i_ref, p_ref, i_est, p_est,
        onset_tolerance=onset_tolerance, offset_ratio=None,
    )
    # Note (onset + offset)
    p_off, r_off, f_off, o_off = evaluate_notes_any(
        i_ref, p_ref, i_est, p_est,
        onset_tolerance=onset_tolerance,
        **off_kwargs,
    )
    # Note + velocity (onset only)
    pv, rv, fv, ov = evaluate_notes_with_velocity_any(
        i_ref, p_ref, v_ref, i_est, p_est, v_est,
        onset_tolerance=onset_tolerance, offset_ratio=None,
        velocity_tolerance=velocity_tolerance,
    )
    # Note + velocity (onset + offset)
    pv_off, rv_off, fv_off, ov_off = evaluate_notes_with_velocity_any(
        i_ref, p_ref, v_ref, i_est, p_est, v_est,
        onset_tolerance=onset_tolerance,
        velocity_tolerance=velocity_tolerance,
        **off_kwargs,
    )

    return {
        "note/precision": float(p),
        "note/recall": float(r),
        "note/f1": float(f),
        "note/overlap": float(o),
        "note_with_offsets/precision": float(p_off),
        "note_with_offsets/recall": float(r_off),
        "note_with_offsets/f1": float(f_off),
        "note_with_offsets/overlap": float(o_off),
        "note_with_velocity/precision": float(pv),
        "note_with_velocity/recall": float(rv),
        "note_with_velocity/f1": float(fv),
        "note_with_velocity/overlap": float(ov),
        "note_with_offsets_and_velocity/precision": float(pv_off),
        "note_with_offsets_and_velocity/recall": float(rv_off),
        "note_with_offsets_and_velocity/f1": float(fv_off),
        "note_with_offsets_and_velocity/overlap": float(ov_off),
        "counts/ref_notes": float(ref.shape[0]),
        "counts/est_notes": float(est.shape[0]),
    }


def _score_pair(
    ref_midi: Path,
    est_midi: Path,
    onset_tolerance: float,
    offset_ratio: float,
    velocity_tolerance: float,
    extend_pedal: bool,
    fps: float,
    coverage_item: dict[str, Any] | None = None,
    offset_min_tolerance: float | None = None,
) -> Dict[str, float]:
    """Evaluate a single (ref, est) MIDI pair."""
    ref = parse_midi(str(ref_midi), extend_pedal=extend_pedal).astype(np.float64)
    est = parse_midi(str(est_midi), extend_pedal=extend_pedal).astype(np.float64)

    coverage_intervals_sec = None
    span_start_sec = 0.0
    if coverage_item is not None:
        coverage_intervals_sec = coverage_item.get("coverage_intervals_sec")
        span_start_sec = float(coverage_item.get("span_start_sec", 0.0))
        ref = slice_notes_by_coverage(ref, coverage_intervals_sec, span_start_sec)
        frame_ref = slice_notes_by_coverage(
            parse_midi(str(ref_midi), extend_pedal=extend_pedal).astype(np.float64),
            coverage_intervals_sec,
            span_start_sec,
            include_intersections=True,
        )
        duration_sec = float(
            coverage_item.get("span_end_sec", span_start_sec)
            - coverage_item.get("span_start_sec", span_start_sec)
        )
    else:
        frame_ref = ref.copy()
        max_offset = 0.0
        if ref.shape[0] > 0:
            max_offset = max(max_offset, float(ref[:, 1].max()))
        if est.shape[0] > 0:
            max_offset = max(max_offset, float(est[:, 1].max()))
        duration_sec = max(max_offset, 1.0 / fps)

    result = score_note_arrays(
        ref=ref,
        est=est,
        onset_tolerance=onset_tolerance,
        offset_ratio=offset_ratio,
        velocity_tolerance=velocity_tolerance,
        offset_min_tolerance=offset_min_tolerance,
    )
    result.update(
        score_frame_arrays(
            ref=frame_ref,
            est=est,
            fps=fps,
            duration_sec=duration_sec,
        )
    )

    # Frame-level multipitch metrics at 25 fps (matches preprocessed video FPS)
    frame_fps = 25.0
    duration_sec = float(max(
        ref[:, 1].max() if ref.shape[0] else 0.0,
        est[:, 1].max() if est.shape[0] else 0.0,
        1e-3,
    ))
    result.update(score_frame_arrays(ref, est, frame_fps, duration_sec))

    if coverage_item is not None:
        result["coverage_percent"] = float(coverage_item.get("coverage_percent", 1.0))
        result["covered_frames"] = float(coverage_item.get("covered_frames", 0.0))
        result["n_frames_total"] = float(coverage_item.get("n_frames_total", 0.0))

    return result


# ─────────────────────────────────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────────────────────────────────

def _aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Compute mean/std for each metric across files."""
    if not rows:
        return {}
    keys = []
    for key, value in rows[0].items():
        if key.startswith("counts/") or key == "file":
            continue
        if isinstance(value, (int, float)):
            keys.append(key)
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        summary[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return summary


# ─────────────────────────────────────────────────────────────────────────
# Core evaluation
# ─────────────────────────────────────────────────────────────────────────

def run_eval(
    pred_dir: Path,
    gt_dir: Path,
    onset_tolerance: float,
    offset_ratio: float,
    velocity_tolerance: float,
    output_path: Path,
    fps: float = 60.0,
    offset_mode: str = "key_press",
    coverage_manifest_path: Path | None = None,
    offset_min_tolerance: float | None = None,
) -> Dict:
    """Match .mid files by stem, score all pairs, write JSON results."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_by_record_time = load_coverage_manifest(coverage_manifest_path)
    if offset_mode not in {"key_press", "pedal"}:
        raise ValueError(f"Unsupported offset_mode: {offset_mode}")
    extend_pedal = offset_mode == "pedal"

    pred_files = {p.stem: p for p in pred_dir.glob("*.mid")}
    gt_files = {p.stem: p for p in gt_dir.glob("*.mid")}

    common = sorted(set(pred_files) & set(gt_files))
    missing_pred = sorted(set(gt_files) - set(pred_files))
    missing_gt = sorted(set(pred_files) - set(gt_files))

    per_file: List[Dict[str, Any]] = []
    for stem in common:
        coverage_item = manifest_by_record_time.get(stem)
        row: Dict[str, Any] = dict(_score_pair(
            gt_files[stem], pred_files[stem],
            onset_tolerance, offset_ratio, velocity_tolerance,
            extend_pedal=extend_pedal,
            fps=fps,
            coverage_item=coverage_item,
            offset_min_tolerance=offset_min_tolerance,
        ))
        row["file"] = stem
        if coverage_item is not None:
            row["coverage_intervals_frames"] = coverage_item.get("coverage_intervals_frames", [])
            row["coverage_intervals_sec"] = coverage_item.get("coverage_intervals_sec", [])
            row["span_start_frame"] = coverage_item.get("span_start_frame", 0)
            row["span_end_frame"] = coverage_item.get("span_end_frame", 0)
        per_file.append(row)

    result = {
        "pred_dir": str(pred_dir),
        "gt_dir": str(gt_dir),
        "coverage_manifest": str(coverage_manifest_path) if coverage_manifest_path else None,
        "onset_tolerance": onset_tolerance,
        "offset_ratio": offset_ratio,
        "offset_min_tolerance": offset_min_tolerance,
        "velocity_tolerance": velocity_tolerance,
        "fps": fps,
        "offset_mode": offset_mode,
        "num_pairs": len(common),
        "missing_pred": missing_pred,
        "missing_gt": missing_gt,
        "summary": _aggregate(per_file),
        "per_file": per_file,
    }

    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Evaluated {len(common)} pairs (onset_tol={onset_tolerance}s)")
    if missing_pred:
        print(f"  Warning: {len(missing_pred)} GT files have no prediction")
    if missing_gt:
        print(f"  Warning: {len(missing_gt)} pred files have no GT")

    summary = result["summary"]
    for key in ["frame/f1", "note/f1", "note_with_offsets/f1",
                "note_with_velocity/f1", "note_with_offsets_and_velocity/f1"]:
        if key in summary:
            s = summary[key]
            print(f"  {key}: {s['mean']:.4f} (+/- {s['std']:.4f})")

    print(f"  Results: {output_path}")
    return result


# ─────────────────────────────────────────────────────────────────────────
# Standalone CLI
# ─────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MIDI evaluation using mir_eval (pairs by filename stem).",
    )
    parser.add_argument("--pred_dir", type=str, required=True,
                        help="Directory of predicted .mid files")
    parser.add_argument("--gt_dir", type=str, required=True,
                        help="Directory of ground-truth .mid files")
    parser.add_argument("--onset_tolerance", type=float, default=0.05,
                        help="Onset tolerance in seconds (default: 0.05)")
    parser.add_argument("--velocity_tolerance", type=float, default=0.1,
                        help="Velocity tolerance 0-1 (default: 0.1)")
    parser.add_argument("--offset_ratio", type=float, default=0.2,
                        help="Offset ratio for offset-aware metrics (default: 0.2)")
    parser.add_argument("--offset_min_tolerance", type=float, default=None,
                        help="Override offset_min_tolerance in seconds. When set, "
                             "offset match requires |pred_offset - gt_offset| <= max("
                             "offset_ratio*dur, offset_min_tolerance). Pass a small "
                             "offset_ratio (e.g. 1e-6) with this to enforce an "
                             "absolute offset tolerance.")
    parser.add_argument("--offset_mode", type=str, default="key_press",
                        choices=["key_press", "pedal"],
                        help="Offset semantics for MIDI parsing (default: key_press)")
    parser.add_argument("--coverage_manifest", type=str, default=None,
                        help="Optional predict manifest for partial-coverage GT slicing")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Output JSON path")
    parser.add_argument("--fps", type=float, default=60.0,
                        help="Frame rate for frame-level evaluation (default: 60.0)")
    args = parser.parse_args()

    run_eval(
        pred_dir=Path(args.pred_dir),
        gt_dir=Path(args.gt_dir),
        onset_tolerance=args.onset_tolerance,
        offset_ratio=args.offset_ratio,
        velocity_tolerance=args.velocity_tolerance,
        fps=args.fps,
        offset_mode=args.offset_mode,
        output_path=Path(args.output_path),
        coverage_manifest_path=Path(args.coverage_manifest) if args.coverage_manifest else None,
        offset_min_tolerance=args.offset_min_tolerance,
    )


if __name__ == "__main__":
    main()
