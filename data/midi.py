"""
data/midi.py — Pianoroll label generation + MIDI file writing.

Labeler classes convert TSV annotations into frame-level pianoroll labels.
Four strategies for training flexibility:

  DefaultLabeler:   Single-frame onset/offset (no hops).
  HopsLabeler:      Forward-extending hops from onset/offset points.
  CenteredLabeler:  Hops centered around onset/offset points.
  LinearLabeler:    Soft labels with linear gradient around boundaries.

TSV format (tab-separated, 1 header row):
    onset  key_offset  ped_offset  note  velocity

Categorical label encoding (DefaultLabeler / HopsLabeler / CenteredLabeler):
    5: ONSET, 4: FRAME (key pressed), 3: OFFSET (key released),
    2: SUSTAINED (by pedal after key release), 1: PEDAL_OFFSET,
    6: simultaneous key + pedal release.

Name mapping (OnsetsAndFrames → visual piano transcription):
    key_press    → frame         (visible key-down state, categories 5+4)
    key_offset   → offset        (visible key-up event, categories 3+6)
    frame        → (removed)     was pedal-sustained region, categories 2–5
    frame_offset → (removed)     was pedal release event, categories 1+6

save_midi() writes decoded NoteEvents (Hz pitches, second-based intervals,
0–1 velocities) to a standard MIDI file.
Based on onsets-and-frames (https://github.com/jongwook/onsets-and-frames).
"""

from abc import ABC, abstractmethod

import numpy as np
import torch
from mido import Message, MidiFile, MidiTrack
from mir_eval.util import hz_to_midi


# ───────────────────────────────────────────────────────────────────────────
# Base
# ───────────────────────────────────────────────────────────────────────────

class PianorollLabeler(ABC):
    """Base class for pianoroll label generation from TSV files."""

    def __init__(
        self,
        fps: float,
        n_keys: int,
        min_midi: int,
        return_velocity_mask: bool = True,
    ):
        self.fps = fps
        self.n_keys = n_keys
        self.min_midi = min_midi
        self.return_velocity_mask = return_velocity_mask

    def _load_tsv(self, tsv_path: str) -> np.ndarray:
        """Load TSV annotation file. Returns (N, 5) array."""
        data = np.loadtxt(tsv_path, delimiter="\t", skiprows=1)
        if data.ndim == 1:
            data = data[np.newaxis, :]
        return data

    @abstractmethod
    def __call__(
        self,
        tsv_path: str,
        n_frames: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate labels from TSV.

        Returns:
            label:         tensor whose shape/dtype depends on the subclass.
            velocity:      (n_frames, n_keys) uint8 onset-only velocity targets.
            velocity_mask: (n_frames, n_keys) uint8 raw-onset mask.
        """
        ...

    @abstractmethod
    def slice(
        self,
        label: torch.Tensor,
        velocity: torch.Tensor,
        velocity_mask: torch.Tensor,
        start: int,
        end: int,
    ) -> dict[str, torch.Tensor]:
        """Slice labels for a frame window [start, end).

        Returns dict with float tensors of shape (end-start, n_keys):
            velocity, onset, frame, offset, and optionally velocity_mask.

        Notes:
            ``velocity`` is onset-only by design. The same raw onset positions are
            also exposed as ``velocity_mask`` so downstream losses can mask
            explicitly instead of inferring from smoothed onset labels.
        """
        ...

    def _build_slice_dict(
        self,
        *,
        velocity: torch.Tensor,
        onset: torch.Tensor,
        frame: torch.Tensor,
        offset: torch.Tensor,
        velocity_mask: torch.Tensor,
        key_release: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        result = {
            "velocity": velocity.float() / 128.0,
            "onset": onset,
            "frame": frame,
            "offset": offset,
        }
        if key_release is not None:
            result["key_release"] = key_release
        if self.return_velocity_mask:
            result["velocity_mask"] = velocity_mask.float()
        return result


# ───────────────────────────────────────────────────────────────────────────
# Categorical labelers (uint8 integer-encoded labels)
# ───────────────────────────────────────────────────────────────────────────

class _CategoricalLabeler(PianorollLabeler):
    """Shared implementation for labelers that produce categorical uint8 labels.

    Subclasses only override how onset/offset frame ranges are computed.
    """

    @abstractmethod
    def _onset_range(self, frame: int, n_frames: int) -> tuple[int, int]:
        """Return (start, end) for the onset region."""
        ...

    @abstractmethod
    def _offset_range(self, frame: int, n_frames: int) -> tuple[int, int]:
        """Return (start, end) for an offset region."""
        ...

    def __call__(self, tsv_path: str, n_frames: int):
        label = torch.zeros(n_frames, self.n_keys, dtype=torch.uint8)
        velocity = torch.zeros(n_frames, self.n_keys, dtype=torch.uint8)
        velocity_mask = torch.zeros(n_frames, self.n_keys, dtype=torch.uint8)

        for onset_t, key_off_t, ped_off_t, note, vel in self._load_tsv(tsv_path):
            k = int(note) - self.min_midi
            if not (0 <= k < self.n_keys):
                continue

            on = int(round(onset_t * self.fps))
            on_s, on_e = self._onset_range(on, n_frames)
            ko_s, ko_e = self._offset_range(int(round(key_off_t * self.fps)), n_frames)
            po_s, po_e = self._offset_range(int(round(ped_off_t * self.fps)), n_frames)

            label[on_s:on_e, k] = 5       # ONSET
            label[on_e:ko_s, k] = 4       # FRAME (key pressed)
            label[ko_s:ko_e, k] = 3       # OFFSET (key released)
            label[ko_e:po_s, k] = 2       # SUSTAINED (by pedal)
            label[po_s:po_e, k] = 1       # PEDAL_OFFSET
            # Velocity supervision is intentionally sparse: only the raw onset
            # frame carries the target value, even if onset/frame labels are
            # widened or smoothed elsewhere.
            if 0 <= on < n_frames:
                velocity[on, k] = int(vel)
                velocity_mask[on, k] = 1
            if key_off_t == ped_off_t:
                label[ko_s:ko_e, k] = 6   # SIMULTANEOUS release

        return label, velocity, velocity_mask

    def slice(self, label, velocity, velocity_mask, start, end):
        lbl = label[start:end]
        vel = velocity[start:end]
        mask = velocity_mask[start:end]
        return self._build_slice_dict(
            velocity=vel,
            onset=(lbl == 5).float(),
            frame=((lbl == 5) | (lbl == 4)).float(),
            offset=((lbl == 3) | (lbl == 6)).float(),
            velocity_mask=mask,
        )


class DefaultLabeler(_CategoricalLabeler):
    """Single-frame onset/offset. No hops — the simplest baseline."""

    def _onset_range(self, frame, n_frames):
        return frame, min(frame + 1, n_frames)

    def _offset_range(self, frame, n_frames):
        return frame, min(frame + 1, n_frames)


class HopsLabeler(_CategoricalLabeler):
    """Forward-extending hops from onset/offset points.

    Onset region:   [onset, onset + hops_in_onset)
    Offset region:  [offset, offset + hops_in_offset)
    """

    def __init__(
        self, fps: float, n_keys: int, min_midi: int,
        hops_in_onset: int, hops_in_offset: int,
        return_velocity_mask: bool = True,
    ):
        super().__init__(fps, n_keys, min_midi, return_velocity_mask=return_velocity_mask)
        self.hops_in_onset = hops_in_onset
        self.hops_in_offset = hops_in_offset

    def _onset_range(self, frame, n_frames):
        return frame, min(frame + self.hops_in_onset, n_frames)

    def _offset_range(self, frame, n_frames):
        return frame, min(frame + self.hops_in_offset, n_frames)


class CenteredLabeler(_CategoricalLabeler):
    """Hops centered around onset/offset points.

    Onset region:   [onset - hops//2,  onset - hops//2 + hops)
    Offset region:  [offset - hops//2, offset - hops//2 + hops)
    """

    def __init__(
        self, fps: float, n_keys: int, min_midi: int,
        hops_in_onset: int, hops_in_offset: int,
        return_velocity_mask: bool = True,
    ):
        super().__init__(fps, n_keys, min_midi, return_velocity_mask=return_velocity_mask)
        self.hops_in_onset = hops_in_onset
        self.hops_in_offset = hops_in_offset

    def _onset_range(self, frame, n_frames):
        start = max(frame - self.hops_in_onset // 2, 0)
        return start, min(start + self.hops_in_onset, n_frames)

    def _offset_range(self, frame, n_frames):
        start = max(frame - self.hops_in_offset // 2, 0)
        return start, min(start + self.hops_in_offset, n_frames)


# ───────────────────────────────────────────────────────────────────────────
# Soft labeler (float labels with linear gradient)
# ───────────────────────────────────────────────────────────────────────────

class LinearLabeler(PianorollLabeler):
    """Soft labels with linear gradient around onset/offset boundaries.

    At distance d from center: weight = max(0, 1 - d / lenience).
    Example (lenience=2): [0.0, 0.5, 1.0, 0.5, 0.0]

    Output label tensor shape: (n_frames, n_keys, 3) float32.
    Channel order: [onset, frame, offset].

    - Point targets (onset, offset): soft kernel at the point when enabled.
    - Region targets (frame): hard 1.0 interior + optional soft boundary ramp.
    - ``smooth_keys`` controls which of {onset, frame, offset} receive the
      linear smoothing; all other keys remain hard binary targets.
    """

    ONSET, FRAME, OFFSET = range(3)
    VALID_SMOOTH_KEYS = frozenset({"onset", "frame", "offset"})

    def __init__(
        self,
        fps: float,
        n_keys: int,
        min_midi: int,
        lenience: int,
        smooth_keys: list[str] | tuple[str, ...] | None = None,
        return_velocity_mask: bool = True,
    ):
        super().__init__(fps, n_keys, min_midi, return_velocity_mask=return_velocity_mask)
        self.lenience = lenience
        if smooth_keys is None:
            smooth_keys = ["onset", "frame", "offset"]
        self.smooth_keys = tuple(smooth_keys)
        invalid_keys = sorted(set(self.smooth_keys) - self.VALID_SMOOTH_KEYS)
        if invalid_keys:
            raise ValueError(
                "smooth_keys must be drawn from "
                f"{sorted(self.VALID_SMOOTH_KEYS)}, got {invalid_keys}"
            )
        self._kernel = self._build_kernel()

    def _build_kernel(self) -> np.ndarray:
        """Precompute symmetric linear kernel of width 2*lenience + 1."""
        L = self.lenience
        if L == 0:
            return np.array([1.0], dtype=np.float32)
        idx = np.arange(2 * L + 1, dtype=np.float32)
        return np.maximum(0.0, 1.0 - np.abs(idx - L) / L)

    def _apply_soft(self, arr: np.ndarray, center: int, k: int) -> None:
        """Apply soft kernel at *center* on arr[:, k] (element-wise max)."""
        L = self.lenience
        n = arr.shape[0]
        for i, w in enumerate(self._kernel):
            f = center - L + i
            if 0 <= f < n and w > arr[f, k]:
                arr[f, k] = w

    def __call__(self, tsv_path: str, n_frames: int):
        label = np.zeros((n_frames, self.n_keys, 3), dtype=np.float32)
        velocity = torch.zeros(n_frames, self.n_keys, dtype=torch.uint8)
        velocity_mask = torch.zeros(n_frames, self.n_keys, dtype=torch.uint8)

        for onset_t, key_off_t, ped_off_t, note, vel in self._load_tsv(tsv_path):
            k = int(note) - self.min_midi
            if not (0 <= k < self.n_keys):
                continue

            on = int(round(onset_t * self.fps))
            ko = int(round(key_off_t * self.fps))
            po = int(round(ped_off_t * self.fps))

            # --- Onset ---
            if "onset" in self.smooth_keys:
                self._apply_soft(label[:, :, self.ONSET], on, k)
            elif 0 <= on < n_frames:
                label[on, k, self.ONSET] = 1.0

            # --- Frame: optional soft onset ramp + hard sustained [on, ko) ---
            if "frame" in self.smooth_keys:
                self._apply_soft(label[:, :, self.FRAME], on, k)
            s, e = max(on, 0), min(ko, n_frames)
            if e > s:
                np.maximum(label[s:e, k, self.FRAME], 1.0,
                           out=label[s:e, k, self.FRAME])

            # --- Offset ---
            if "offset" in self.smooth_keys:
                self._apply_soft(label[:, :, self.OFFSET], ko, k)
                if key_off_t == ped_off_t:
                    self._apply_soft(label[:, :, self.OFFSET], po, k)
            elif 0 <= ko < n_frames:
                label[ko, k, self.OFFSET] = 1.0

            # --- Velocity ---
            if 0 <= on < n_frames:
                velocity[on, k] = int(vel)
                velocity_mask[on, k] = 1

        return torch.from_numpy(label), velocity, velocity_mask

    def slice(self, label, velocity, velocity_mask, start, end):
        lbl = label[start:end]   # (T, n_keys, 3)
        vel = velocity[start:end]
        mask = velocity_mask[start:end]
        return self._build_slice_dict(
            velocity=vel,
            onset=lbl[:, :, self.ONSET],
            frame=lbl[:, :, self.FRAME],
            offset=lbl[:, :, self.OFFSET],
            velocity_mask=mask,
        )


# ───────────────────────────────────────────────────────────────────────────
# Audio labelers (offset = pedal release, frame = sounding)
# ───────────────────────────────────────────────────────────────────────────

class AudioDefaultLabeler(_CategoricalLabeler):
    """Audio-oriented categorical labeler.

    Differs from visual labelers in the slice() semantics:
      - frame:  sounding region (categories 2-5: onset + key-pressed + sustained + offset)
      - offset: pedal release (categories 1, 6: ped_offset or simultaneous)

    The __call__ and encoding are identical to DefaultLabeler (single-frame onset/offset).
    """

    def _onset_range(self, frame, n_frames):
        return frame, min(frame + 1, n_frames)

    def _offset_range(self, frame, n_frames):
        return frame, min(frame + 1, n_frames)

    def slice(self, label, velocity, velocity_mask, start, end):
        lbl = label[start:end]
        vel = velocity[start:end]
        mask = velocity_mask[start:end]
        return self._build_slice_dict(
            velocity=vel,
            onset=(lbl == 5).float(),
            frame=((lbl >= 2) & (lbl <= 5)).float(),
            offset=((lbl == 1) | (lbl == 6)).float(),
            velocity_mask=mask,
        )


class AudioLinearLabeler(PianorollLabeler):
    """Audio-oriented soft labeler with linear gradients.

    Key differences from visual LinearLabeler:
      - frame region extends from onset to ped_offset (sounding duration).
      - offset kernel is placed at ped_offset (pedal release), not key release.

    Output label tensor: (n_frames, n_keys, 3) float32.
    Channel order: [onset, frame, offset].
    """

    ONSET, FRAME, OFFSET = range(3)

    def __init__(
        self,
        fps: float,
        n_keys: int,
        min_midi: int,
        lenience: int,
        return_velocity_mask: bool = True,
    ):
        super().__init__(fps, n_keys, min_midi, return_velocity_mask=return_velocity_mask)
        self.lenience = lenience
        self._kernel = self._build_kernel()

    def _build_kernel(self) -> np.ndarray:
        L = self.lenience
        if L == 0:
            return np.array([1.0], dtype=np.float32)
        idx = np.arange(2 * L + 1, dtype=np.float32)
        return np.maximum(0.0, 1.0 - np.abs(idx - L) / L)

    def _apply_soft(self, arr: np.ndarray, center: int, k: int) -> None:
        L = self.lenience
        n = arr.shape[0]
        for i, w in enumerate(self._kernel):
            f = center - L + i
            if 0 <= f < n and w > arr[f, k]:
                arr[f, k] = w

    def __call__(self, tsv_path: str, n_frames: int):
        label = np.zeros((n_frames, self.n_keys, 3), dtype=np.float32)
        velocity = torch.zeros(n_frames, self.n_keys, dtype=torch.uint8)
        velocity_mask = torch.zeros(n_frames, self.n_keys, dtype=torch.uint8)

        for onset_t, key_off_t, ped_off_t, note, vel in self._load_tsv(tsv_path):
            k = int(note) - self.min_midi
            if not (0 <= k < self.n_keys):
                continue

            on = int(round(onset_t * self.fps))
            po = int(round(ped_off_t * self.fps))

            # Onset: soft kernel
            self._apply_soft(label[:, :, self.ONSET], on, k)

            # Frame: sounding region [onset, ped_offset) with soft boundaries
            self._apply_soft(label[:, :, self.FRAME], on, k)
            s, e = max(on, 0), min(po, n_frames)
            np.maximum(label[s:e, k, self.FRAME], 1.0, out=label[s:e, k, self.FRAME])

            # Offset: soft kernel at pedal release
            self._apply_soft(label[:, :, self.OFFSET], po, k)

            # Velocity
            if 0 <= on < n_frames:
                velocity[on, k] = int(vel)
                velocity_mask[on, k] = 1

        return torch.from_numpy(label), velocity, velocity_mask

    def slice(self, label, velocity, velocity_mask, start, end):
        lbl = label[start:end]
        vel = velocity[start:end]
        mask = velocity_mask[start:end]
        return self._build_slice_dict(
            velocity=vel,
            onset=lbl[:, :, self.ONSET],
            frame=lbl[:, :, self.FRAME],
            offset=lbl[:, :, self.OFFSET],
            velocity_mask=mask,
        )


# ───────────────────────────────────────────────────────────────────────────
# AudioVisual labelers (both key_release and offset)
# ───────────────────────────────────────────────────────────────────────────

class AudioVisualDefaultLabeler(_CategoricalLabeler):
    """Combined audiovisual categorical labeler.

    Produces both visual and audio offset targets:
      - onset:       onset event (category 5)
      - frame:       sounding region (categories 2-5)
      - key_release: visual key-up event (categories 3, 6)
      - offset:      audio pedal release (categories 1, 6)
    """

    def _onset_range(self, frame, n_frames):
        return frame, min(frame + 1, n_frames)

    def _offset_range(self, frame, n_frames):
        return frame, min(frame + 1, n_frames)

    def slice(self, label, velocity, velocity_mask, start, end):
        lbl = label[start:end]
        vel = velocity[start:end]
        mask = velocity_mask[start:end]
        return self._build_slice_dict(
            velocity=vel,
            onset=(lbl == 5).float(),
            frame=((lbl >= 2) & (lbl <= 5)).float(),
            key_release=((lbl == 3) | (lbl == 6)).float(),
            offset=((lbl == 1) | (lbl == 6)).float(),
            velocity_mask=mask,
        )


class AudioVisualLinearLabeler(PianorollLabeler):
    """Combined audiovisual soft labeler.

    Output: (n_frames, n_keys, 4) float32.
    Channels: [onset, frame, key_release, offset].
      - frame: sounding [onset, ped_offset)
      - key_release: soft kernel at key release point
      - offset: soft kernel at pedal release point
    """

    ONSET, FRAME, KEY_RELEASE, OFFSET = range(4)

    def __init__(
        self,
        fps: float,
        n_keys: int,
        min_midi: int,
        lenience: int,
        return_velocity_mask: bool = True,
    ):
        super().__init__(fps, n_keys, min_midi, return_velocity_mask=return_velocity_mask)
        self.lenience = lenience
        self._kernel = self._build_kernel()

    def _build_kernel(self) -> np.ndarray:
        L = self.lenience
        if L == 0:
            return np.array([1.0], dtype=np.float32)
        idx = np.arange(2 * L + 1, dtype=np.float32)
        return np.maximum(0.0, 1.0 - np.abs(idx - L) / L)

    def _apply_soft(self, arr: np.ndarray, center: int, k: int) -> None:
        L = self.lenience
        n = arr.shape[0]
        for i, w in enumerate(self._kernel):
            f = center - L + i
            if 0 <= f < n and w > arr[f, k]:
                arr[f, k] = w

    def __call__(self, tsv_path: str, n_frames: int):
        label = np.zeros((n_frames, self.n_keys, 4), dtype=np.float32)
        velocity = torch.zeros(n_frames, self.n_keys, dtype=torch.uint8)
        velocity_mask = torch.zeros(n_frames, self.n_keys, dtype=torch.uint8)

        for onset_t, key_off_t, ped_off_t, note, vel in self._load_tsv(tsv_path):
            k = int(note) - self.min_midi
            if not (0 <= k < self.n_keys):
                continue

            on = int(round(onset_t * self.fps))
            ko = int(round(key_off_t * self.fps))
            po = int(round(ped_off_t * self.fps))

            # Onset
            self._apply_soft(label[:, :, self.ONSET], on, k)

            # Frame: sounding [onset, ped_offset)
            self._apply_soft(label[:, :, self.FRAME], on, k)
            s, e = max(on, 0), min(po, n_frames)
            np.maximum(label[s:e, k, self.FRAME], 1.0, out=label[s:e, k, self.FRAME])

            # Key release (visual): soft kernel at key_offset
            self._apply_soft(label[:, :, self.KEY_RELEASE], ko, k)

            # Offset (audio): soft kernel at ped_offset
            self._apply_soft(label[:, :, self.OFFSET], po, k)

            # Velocity
            if 0 <= on < n_frames:
                velocity[on, k] = int(vel)
                velocity_mask[on, k] = 1

        return torch.from_numpy(label), velocity, velocity_mask

    def slice(self, label, velocity, velocity_mask, start, end):
        lbl = label[start:end]
        vel = velocity[start:end]
        mask = velocity_mask[start:end]
        return self._build_slice_dict(
            velocity=vel,
            onset=lbl[:, :, self.ONSET],
            frame=lbl[:, :, self.FRAME],
            key_release=lbl[:, :, self.KEY_RELEASE],
            offset=lbl[:, :, self.OFFSET],
            velocity_mask=mask,
        )


# ───────────────────────────────────────────────────────────────────────────
# MIDI file writing
# ───────────────────────────────────────────────────────────────────────────

def save_midi(
    path: str,
    pitches_hz: np.ndarray,
    intervals_sec: np.ndarray,
    velocities: np.ndarray,
) -> None:
    """Save note events as a MIDI file.

    Args:
        path:          Output .mid path.
        pitches_hz:    (N,) Hz frequencies.
        intervals_sec: (N, 2) onset/offset times in seconds.
        velocities:    (N,) velocity values in [0, 1].
    """
    file = MidiFile()
    track = MidiTrack()
    file.tracks.append(track)
    ticks_per_second = file.ticks_per_beat * 2.0

    events = []
    for i in range(len(pitches_hz)):
        events.append(dict(type="on", pitch=pitches_hz[i], time=intervals_sec[i][0], velocity=velocities[i]))
        events.append(dict(type="off", pitch=pitches_hz[i], time=intervals_sec[i][1], velocity=velocities[i]))
    events.sort(key=lambda e: e["time"])

    last_tick = 0
    for event in events:
        current_tick = int(event["time"] * ticks_per_second)
        velocity = max(0, min(int(event["velocity"] * 127), 127))
        pitch = int(round(hz_to_midi(event["pitch"])))
        track.append(
            Message(
                "note_" + event["type"],
                note=pitch,
                velocity=velocity,
                time=current_tick - last_tick,
            )
        )
        last_tick = current_tick

    file.save(path)
