"""
callbacks/eval.py - Raw-MIDI evaluation callback for HF Trainer.

This callback reuses predict.py's window collection / coverage helpers and
midi_eval.py's raw-MIDI parsing + note metric scoring. Ground truth always
comes from raw MIDI files under gt_dir; GT label decoding/writing is not used
for the main evaluation path.
"""

import gc
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers.trainer_callback import TrainerCallback

from data.dataset import VPTCollator, VPTDataset
from midi_eval import (
    note_events_to_midi_notes,
    parse_midi,
    score_frame_arrays,
    score_note_arrays,
    slice_notes_by_coverage,
)
from model.decoding import BaseDecoder
from predict import (
    STITCH_FNS,
    STITCH_STRATEGIES,
    build_coverage_summary,
    collect_song_windows,
    resolve_gt_midi_path,
    stitch_song_windows,
)


def is_logged_eval_metric(key: str) -> bool:
    """Return True only for score metrics that should be logged externally."""
    return not key.startswith("counts/") and not key.startswith("coverage/")


class EvalCallback(TrainerCallback):
    """Periodic note-level evaluation against raw GT MIDI files."""

    def __init__(
        self,
        model_unwrapped: torch.nn.Module,
        decoder: BaseDecoder,
        val_dataset: VPTDataset,
        gt_dir: str,
        fps: float = 25.0,
        min_midi: int = 21,
        every_n_evals: int = 1,
        onset_tolerance: float = 0.05,
        offset_ratio: float = 0.2,
        velocity_tolerance: float = 0.1,
        offset_mode: str = "key_press",
        stitch_strategy: str = "center",
        batch_size: int = 16,
    ):
        self.model = model_unwrapped
        self.decoder = decoder
        self.val_dataset = val_dataset
        self.gt_dir = Path(gt_dir)
        self.fps = fps
        self.min_midi = min_midi
        self.every_n_evals = every_n_evals
        self.onset_tolerance = onset_tolerance
        self.offset_ratio = offset_ratio
        self.velocity_tolerance = velocity_tolerance
        self.offset_mode = offset_mode
        self._eval_count = 0
        self._loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=VPTCollator(),
            num_workers=0,
        )

        if stitch_strategy not in STITCH_STRATEGIES:
            raise ValueError(
                f"stitch_strategy must be one of {STITCH_STRATEGIES}, "
                f"got '{stitch_strategy}'"
            )
        self._stitch_fn = STITCH_FNS[stitch_strategy]

        self._rt_to_video = {
            video["record_time"]: video for video in val_dataset.videos
        }

        try:
            import wandb
            self._wandb = wandb
        except ImportError:
            self._wandb = None

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not getattr(state, "is_world_process_zero", True):
            return

        self._eval_count += 1
        if self._eval_count % self.every_n_evals != 0:
            return

        song_windows = None
        all_metrics: dict[str, list[float]] | None = None
        eval_metrics: dict[str, float] | None = None
        was_training = self.model.training
        self.model.eval()
        try:
            song_windows = collect_song_windows(self.model, self._loader, args.device)
            if not song_windows:
                return

            all_metrics = defaultdict(list)

            for record_time, windows in song_windows.items():
                raw_gt_path = resolve_gt_midi_path(record_time, self.gt_dir)
                if not raw_gt_path.exists():
                    continue

                video = self._rt_to_video[record_time]
                coverage = build_coverage_summary(
                    windows=windows,
                    n_frames_total=int(video["n_frames"]),
                    fps=self.fps,
                )
                merged, _, _ = stitch_song_windows(windows, self._stitch_fn)
                pred_notes = self.decoder(merged)
                pred_array = note_events_to_midi_notes(pred_notes, self.fps, self.min_midi)

                gt_array = parse_midi(
                    str(raw_gt_path),
                    extend_pedal=(self.offset_mode == "pedal"),
                ).astype(np.float64)
                note_gt_array = slice_notes_by_coverage(
                    gt_array,
                    coverage_intervals_sec=coverage["coverage_intervals_sec"],
                    span_start_sec=float(coverage["span_start_sec"]),
                )
                frame_gt_array = slice_notes_by_coverage(
                    gt_array,
                    coverage_intervals_sec=coverage["coverage_intervals_sec"],
                    span_start_sec=float(coverage["span_start_sec"]),
                    include_intersections=True,
                )

                song_metrics = score_note_arrays(
                    ref=note_gt_array,
                    est=pred_array,
                    onset_tolerance=self.onset_tolerance,
                    offset_ratio=self.offset_ratio,
                    velocity_tolerance=self.velocity_tolerance,
                )
                song_metrics.update(
                    score_frame_arrays(
                        ref=frame_gt_array,
                        est=pred_array,
                        fps=self.fps,
                        duration_sec=float(coverage["span_end_sec"] - coverage["span_start_sec"]),
                    )
                )

                for key, value in song_metrics.items():
                    all_metrics[key].append(float(value))

            if not all_metrics:
                return

            eval_metrics = {
                f"eval_{key}": float(np.mean(values))
                for key, values in all_metrics.items()
                if is_logged_eval_metric(key)
            }

            if metrics is not None:
                metrics.update(eval_metrics)

            if self._wandb is not None and self._wandb.run is not None:
                self._wandb.log(eval_metrics, step=state.global_step)
        finally:
            song_windows = None
            all_metrics = None
            eval_metrics = None
            if was_training:
                self.model.train()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
