"""
model/decoding.py — Prediction → MIDI note extraction.

Converts raw model outputs (logits or probabilities) into discrete note events
(pitch, interval, velocity).  When called with a dict, looks for "*_probs" keys
(model output) or plain keys (GT labels) — both are already probabilities, so
no sigmoid is applied by the decoder.

Two strategies:
  NoteDecoder:          Rising-edge onset detection with forward walk.
                        Direct port of onsets-and-frames decoding.
  SmoothedPeakDecoder:  Gaussian smoothing + peak detection within
                        contiguous onset regions, frame-guided offset.
                        Inspired by R3/ppan final_pred_to_onset_offset_array.

Both return the same NoteEvents dataclass. Hydra _target_ compatible.

Name mapping (OnsetsAndFrames → visual piano transcription):
  key_press  → frame   (visible key-down state)
  key_offset → offset  (visible key-up event)

Differences from PPAN's final_pred_to_onset_offset_array
---------------------------------------------------------
SmoothedPeakDecoder is *not* a line-for-line port. Key divergences:

1. Gaussian radius — PPAN hardcodes radius=8 (onset) / radius=4 (frame).
   We use scipy's default (≈ 4*sigma, auto-calculated). The practical
   difference is negligible at low sigma but may matter at higher values.

2. Peak selection off-by-one — PPAN does `peak = start + argmax - 1`,
   placing the onset marker one frame *before* the probability peak, then
   begins frame extension from `peak + 1`. We use the argmax directly
   as onset. The PPAN behaviour appears to be an artefact of their loop
   structure rather than intentional design.

3. Frame extension boundary — PPAN stops extension when
   `offset >= T - frame_kernel_radius` (hard cutoff before array end).
   We allow extension up to T, with the lookahead naturally clamping via
   `min(offset + lookahead + 1, T)`.

4. Velocity — PPAN does not decode velocity (hardcodes 100).
   We compute onset-probability-weighted average of the velocity head.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import cast
import warnings

import numpy as np
import torch
from scipy.ndimage import gaussian_filter


# ─────────────────────────────────────────────────────────────────────────
# Output container
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class NoteEvents:
    """Decoded note events.

    Attributes:
        pitches:    (N,) int   — MIDI-relative pitch bin indices (0–87).
        intervals:  (N, 2) int — [onset_frame, offset_frame) per note.
        velocities: (N,) float — velocity per note (0.0–1.0 normalised).
    """
    pitches: np.ndarray
    intervals: np.ndarray
    velocities: np.ndarray

    def __len__(self) -> int:
        return len(self.pitches)

    def to_frames(self, shape: tuple[int, int]) -> tuple[np.ndarray, list[np.ndarray]]:
        """Convert notes back to frame-level representation.

        Args:
            shape: (n_frames, n_bins) of the original piano roll.

        Returns:
            time:  (n_frames,) frame indices.
            freqs: list of arrays, each containing active pitch bins at that frame.
        """
        roll = np.zeros(shape, dtype=np.uint8)
        for pitch, (onset, offset) in zip(self.pitches, self.intervals):
            roll[onset:offset, pitch] = 1
        time = np.arange(roll.shape[0])
        freqs = [roll[t, :].nonzero()[0] for t in time]
        return time, freqs


# ─────────────────────────────────────────────────────────────────────────
# Base class
# ─────────────────────────────────────────────────────────────────────────

class BaseDecoder(ABC):
    """Abstract decoder: probabilities → NoteEvents.

    Accepts either explicit (onsets, frame, velocity, optional offset) tensors or a dict
    of model outputs / GT labels.

    When called with a dict, resolves inputs by looking for:
      - "*_probs" keys first (model output, already sigmoided)
      - Plain keys as fallback (GT labels, already probabilities)
    No sigmoid is ever applied by the decoder.

    If neither ``onset`` nor ``frame`` is present, emits a warning once and
    returns no notes.
    """

    def __init__(
        self,
        onset_threshold: float = 0.5,
        frame_threshold: float = 0.5,
        fps: float = 25.0,
        prefer_onset_predictions: bool = True,
        prefer_offset_predictions: bool = False,
    ):
        self.onset_threshold = onset_threshold
        self.frame_threshold = frame_threshold
        self.fps = fps
        self.prefer_onset_predictions = prefer_onset_predictions
        self.prefer_offset_predictions = prefer_offset_predictions
        self._warned_missing_note_inputs = False

    # ── Fallback logic ──────────────────────────────────────────────────

    def resolve_inputs(
        self,
        outputs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Derive (onsets, frame, velocity, offset) from a possibly incomplete dict.

        Resolution order per key:
          1. "*_probs"  (model output, already sigmoided by transcriber)
          2. Plain key  (GT labels, already probabilities)

        No sigmoid is applied — both sources are already in [0, 1].

        Fallback chain for missing keys:
          frame    — if missing: onset + 0.2 s (ceil) extension.
          onset    — if missing: first of each contiguous frame region above
                      ``frame_threshold``.
          offset   — no fallback; only used when explicitly available.
          velocity — if missing: 1.0 where frame > threshold.

        If both onset and frame are missing, the caller should handle that case
        before invoking this resolver.
        """
        onsets = outputs.get("onset_probs", outputs.get("onset"))
        frame = outputs.get("frame_probs", outputs.get("frame"))
        offset = outputs.get("offset_probs", outputs.get("offset"))

        if onsets is None and frame is None:
            raise ValueError(
                "resolve_inputs requires at least 'onset'/'onset_probs' or "
                "'frame'/'frame_probs' in outputs."
            )

        # frame fallback: onset + 0.2 s extension
        if frame is None:
            if onsets is None:
                raise ValueError("Decoder could not derive frame probabilities without onset inputs.")
            ext = int(np.ceil(0.2 * self.fps))
            frame = self._onset_to_frame(cast(torch.Tensor, onsets), ext)

        # onset fallback: first of contiguous frame regions above threshold
        if onsets is None:
            onsets = self._frame_to_onset(frame, self.frame_threshold)

        # velocity fallback: binary from frame
        velocity = outputs.get("velocity")
        if velocity is None:
            velocity = (frame > self.frame_threshold).float()

        return onsets, frame, velocity, offset

    @staticmethod
    def _onset_to_frame(
        onsets: torch.Tensor, extend_frames: int,
    ) -> torch.Tensor:
        """Create frame probabilities from onsets by forward-extending."""
        T, _ = onsets.shape
        fp = onsets.clone()
        for shift in range(1, extend_frames + 1):
            shifted = torch.zeros_like(onsets)
            if shift < T:
                shifted[shift:] = onsets[:-shift]
            fp = torch.maximum(fp, shifted)
        return fp

    @staticmethod
    def _frame_to_onset(frame: torch.Tensor, threshold: float) -> torch.Tensor:
        """Create onsets at the start of each contiguous frame region above threshold."""
        onsets = torch.zeros_like(frame)
        active = frame > threshold
        prev_active = torch.zeros_like(active)
        prev_active[1:] = active[:-1]
        rising = active & ~prev_active
        onsets[rising] = frame[rising]
        return onsets

    @staticmethod
    def _clip_velocity(value: float) -> float:
        """Clamp decoded note velocity to the normalised MIDI range."""
        return float(np.clip(value, 0.0, 1.0))

    @staticmethod
    def _empty_note_events() -> NoteEvents:
        """Return an empty note list."""
        return NoteEvents(
            pitches=np.array([], dtype=np.int64),
            intervals=np.empty((0, 2), dtype=np.int64),
            velocities=np.array([], dtype=np.float64),
        )

    def _warn_missing_note_inputs_once(self, output_keys: list[str]) -> None:
        """Warn once when decoding inputs have neither onset nor frame."""
        if self._warned_missing_note_inputs:
            return
        warnings.warn(
            "Decoder received outputs without onset/frame probabilities; "
            f"returning no notes. Got keys: {output_keys}",
            stacklevel=2,
        )
        self._warned_missing_note_inputs = True

    # ── Public interface ────────────────────────────────────────────────

    @abstractmethod
    def decode(
        self,
        onsets: torch.Tensor,
        frame: torch.Tensor,
        velocity: torch.Tensor,
        onset_boundaries: torch.Tensor | None = None,
        offset_boundaries: torch.Tensor | None = None,
    ) -> NoteEvents:
        """Decode probability tensors into NoteEvents.

        Args:
            onsets:   (T, n_keys) float, onset probabilities.
            frame:    (T, n_keys) float, frame probabilities.
            velocity: (T, n_keys) float, velocity values.
            onset_boundaries: Explicit onset predictions to use for note start
                decisions when ``prefer_onset_predictions`` is enabled.
            offset_boundaries: Explicit offset predictions to use for note end
                decisions when ``prefer_offset_predictions`` is enabled.

        Returns:
            NoteEvents with frame-index-based intervals.
        """
        ...

    def __call__(
        self,
        onsets_or_dict: torch.Tensor | dict[str, torch.Tensor],
        frame: torch.Tensor | None = None,
        velocity: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
    ) -> NoteEvents:
        """Flexible call: either (onsets, frame, velocity) probabilities, or
        a dict of model outputs / GT labels (no sigmoid applied)."""
        onset_boundaries: torch.Tensor | None
        offset_boundaries: torch.Tensor | None
        if isinstance(onsets_or_dict, dict):
            onset_boundaries = onsets_or_dict.get("onset_probs", onsets_or_dict.get("onset"))
            offset_boundaries = onsets_or_dict.get("offset_probs", onsets_or_dict.get("offset"))
            onsets = onset_boundaries
            frame = onsets_or_dict.get("frame_probs", onsets_or_dict.get("frame"))
            if onsets is None and frame is None:
                self._warn_missing_note_inputs_once(list(onsets_or_dict.keys()))
                return self._empty_note_events()
            onsets, frame, velocity, offset = self.resolve_inputs(onsets_or_dict)
        else:
            onsets = onsets_or_dict
            onset_boundaries = onsets_or_dict
            offset_boundaries = offset
        if frame is None or velocity is None:
            raise ValueError(
                "Decoder requires explicit frame and velocity tensors when called with positional inputs."
            )
        return self.decode(
            onsets,
            cast(torch.Tensor, frame),
            cast(torch.Tensor, velocity),
            onset_boundaries=onset_boundaries,
            offset_boundaries=offset_boundaries,
        )


# ─────────────────────────────────────────────────────────────────────────
# 1. NoteDecoder — rising-edge onset + forward walk
# ─────────────────────────────────────────────────────────────────────────

class NoteDecoder(BaseDecoder):
    """Classic onsets-and-frames decoding.

    1. Binarise onset/frame with thresholds.
    2. Detect rising edges in onset (0→1 transitions).
    3. From each rising edge, walk forward while onset OR frame is active.
    4. Average velocity over onset-active frames within the note.
    """

    def decode(
        self,
        onsets: torch.Tensor,
        frame: torch.Tensor,
        velocity: torch.Tensor,
        onset_boundaries: torch.Tensor | None = None,
        offset_boundaries: torch.Tensor | None = None,
    ) -> NoteEvents:
        onsets_np = onsets.detach().cpu().numpy()
        frame_np = frame.detach().cpu().numpy()
        vel_np = velocity.detach().cpu().numpy()

        onset_bin = (onsets_np > self.onset_threshold).astype(np.uint8)
        frame_bin = (frame_np > self.frame_threshold).astype(np.uint8)
        start_bin = frame_bin
        if self.prefer_onset_predictions and onset_boundaries is not None:
            start_bin = (onset_boundaries.detach().cpu().numpy() > self.onset_threshold).astype(np.uint8)

        offset_bin = None
        if self.prefer_offset_predictions and offset_boundaries is not None:
            offset_bin = (offset_boundaries.detach().cpu().numpy() > self.onset_threshold).astype(np.uint8)

        # Rising edge: frame t is a new onset if start_bin[t]==1 and start_bin[t-1]==0
        onset_diff = np.diff(start_bin, axis=0, prepend=0) == 1

        pitches = []
        intervals = []
        velocities = []

        T = onset_bin.shape[0]
        for frame_idx, pitch in zip(*onset_diff.nonzero()):
            onset = int(frame_idx)
            offset = onset
            vel_samples = []

            while offset < T:
                if offset_bin is not None and offset > onset and offset_bin[offset, pitch]:
                    break
                if not (onset_bin[offset, pitch] or frame_bin[offset, pitch]):
                    break
                if onset_bin[offset, pitch]:
                    vel_samples.append(vel_np[offset, pitch])
                offset += 1

            if offset > onset:
                pitches.append(pitch)
                intervals.append([onset, offset])
                avg_vel = float(np.mean(vel_samples)) if vel_samples else 0.0
                velocities.append(self._clip_velocity(avg_vel))

        return NoteEvents(
            pitches=np.array(pitches, dtype=np.int64),
            intervals=np.array(intervals, dtype=np.int64).reshape(-1, 2),
            velocities=np.array(velocities, dtype=np.float64),
        )


# ─────────────────────────────────────────────────────────────────────────
# 2. SmoothedPeakDecoder — Gaussian smoothing + peak detection
# ─────────────────────────────────────────────────────────────────────────

class SmoothedPeakDecoder(BaseDecoder):
    """Smoothed onset peak detection with frame-guided offset.

    Pipeline:
      1. Gaussian-smooth onset and frame probability arrays along time axis.
      2. Binarise with thresholds.
      3. Group contiguous onset-active frames per pitch.
      4. Pick the peak (argmax of raw probability) within each group as onset.
      5. Extend the note forward while frame prediction is active,
         with a lookahead window to compensate for Gaussian tail.
      6. Velocity: weighted average of raw velocity in onset region,
         with onset probability as weight.

    Args:
        onset_threshold:  Threshold after smoothing for onset mask.
        frame_threshold:  Threshold after smoothing for frame mask.
        onset_sigma:      Gaussian sigma for onset smoothing (time axis).
        frame_sigma:      Gaussian sigma for frame smoothing (time axis).
        lookahead:        Number of future frames that must ALL be active
                          to continue a note (compensates Gaussian tail).
    """

    def __init__(
        self,
        onset_threshold: float = 0.5,
        frame_threshold: float = 0.5,
        fps: float = 25.0,
        prefer_onset_predictions: bool = True,
        prefer_offset_predictions: bool = False,
        onset_sigma: float = 0.2,
        frame_sigma: float = 0.5,
        lookahead: int = 4,
    ):
        super().__init__(
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            fps=fps,
            prefer_onset_predictions=prefer_onset_predictions,
            prefer_offset_predictions=prefer_offset_predictions,
        )
        self.onset_sigma = onset_sigma
        self.frame_sigma = frame_sigma
        self.lookahead = lookahead

    def decode(
        self,
        onsets: torch.Tensor,
        frame: torch.Tensor,
        velocity: torch.Tensor,
        onset_boundaries: torch.Tensor | None = None,
        offset_boundaries: torch.Tensor | None = None,
    ) -> NoteEvents:
        onset_raw = onsets.detach().cpu().numpy().astype(np.float64)
        frame_raw = frame.detach().cpu().numpy().astype(np.float64)
        vel_raw = velocity.detach().cpu().numpy().astype(np.float64)

        T, K = onset_raw.shape

        # 1. Gaussian smooth along time axis
        onset_smooth = gaussian_filter(onset_raw, sigma=(self.onset_sigma, 0))
        frame_smooth = gaussian_filter(frame_raw, sigma=(self.frame_sigma, 0))

        # 2. Binarise
        onset_mask = onset_smooth > self.onset_threshold
        frame_mask = frame_smooth > self.frame_threshold

        onset_boundary_raw = None
        onset_boundary_mask = None
        if self.prefer_onset_predictions and onset_boundaries is not None:
            onset_boundary_raw = onset_boundaries.detach().cpu().numpy().astype(np.float64)
            onset_boundary_mask = gaussian_filter(
                onset_boundary_raw,
                sigma=(self.onset_sigma, 0),
            ) > self.onset_threshold

        offset_boundary_mask = None
        if self.prefer_offset_predictions and offset_boundaries is not None:
            offset_boundary_raw = offset_boundaries.detach().cpu().numpy().astype(np.float64)
            offset_boundary_mask = gaussian_filter(
                offset_boundary_raw,
                sigma=(self.onset_sigma, 0),
            ) > self.onset_threshold

        # 3–6. Per-pitch contiguous group processing
        pitches = []
        intervals = []
        velocities = []

        for k in range(K):
            if onset_boundary_mask is not None:
                groups = self._find_contiguous_groups(onset_boundary_mask[:, k])
            else:
                groups = self._find_contiguous_groups(frame_mask[:, k])
            for start, end in groups:
                # 4. Use onset peak when explicit onset predictions are available;
                # otherwise fall back to the frame-region start.
                if onset_boundary_raw is not None:
                    peak = start + int(onset_boundary_raw[start:end, k].argmax())
                else:
                    peak = start

                # 5. Extend forward from peak using frame mask
                offset = peak + 1
                while offset < T:
                    if offset_boundary_mask is not None and offset_boundary_mask[offset, k]:
                        break
                    if not frame_mask[offset, k]:
                        break
                    # Lookahead: require next `lookahead` frames all active
                    la_end = min(offset + self.lookahead + 1, T)
                    if not frame_mask[offset:la_end, k].all():
                        break
                    offset += 1

                if offset <= peak:
                    continue

                # 6. Velocity: onset-probability-weighted average in group
                onset_weights = onset_raw[start:end, k]
                vel_slice = vel_raw[start:end, k]
                w_sum = onset_weights.sum()
                avg_vel = float(
                    np.dot(onset_weights, vel_slice) / w_sum
                ) if w_sum > 0 else 0.0

                pitches.append(k)
                intervals.append([peak, offset])
                velocities.append(self._clip_velocity(avg_vel))

        # Sort by onset time, then pitch
        if pitches:
            order = np.lexsort((pitches, [iv[0] for iv in intervals]))
            pitches = np.array(pitches, dtype=np.int64)[order]
            intervals = np.array(intervals, dtype=np.int64)[order]
            velocities = np.array(velocities, dtype=np.float64)[order]
        else:
            pitches = np.array([], dtype=np.int64)
            intervals = np.empty((0, 2), dtype=np.int64)
            velocities = np.array([], dtype=np.float64)

        return NoteEvents(
            pitches=pitches,
            intervals=intervals,
            velocities=velocities,
        )

    @staticmethod
    def _find_contiguous_groups(mask_1d: np.ndarray) -> list[tuple[int, int]]:
        """Find contiguous True regions in a 1-D boolean array.

        Returns list of (start, end) where mask_1d[start:end] is all True.
        """
        diff = np.diff(mask_1d.astype(np.int8), prepend=0, append=0)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        return list(zip(starts.tolist(), ends.tolist()))
