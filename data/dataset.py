"""
data/dataset.py - HuggingFace Trainer-compatible dataset.

Implements lazy JPEG loading from HDF5 (preprocessed by data/preprocess.py).
Each sample is a fixed-length segment of video frames plus corresponding labels.

Sampling is unified across splits:
    1. Select a centered coverage span for each song (or use the full song).
    2. Divide that coverage into fixed-length segments.
    3. Step between segment starts with a configurable segment stride.

Clip transforms live in ``data/augment.py`` and are referenced from
``cfg.dataset.<split>.transform``.

Usage:
    from data.dataset import VPTDataset, VPTCollator

    # split_key selects cfg.dataset.{train,val,test} for per-split settings
    dataset = VPTDataset(cfg, split_key="train")
    collator = VPTCollator()
    loader = DataLoader(dataset, batch_size=8, collate_fn=collator)
"""

import math
import warnings
from pathlib import Path
from typing import Any

import h5py
import librosa
import numpy as np
import soundfile as sf
import torch
import torchvision
from torch.utils.data import Dataset
from tqdm import tqdm

import hydra

from data.augment import IdentityClipTransform
from data.midi import PianorollLabeler, DefaultLabeler
# ---------------------------------------------------------------------------
# Frame decoding
# ---------------------------------------------------------------------------

def decode_jpeg_frames(
    frames_ds,
    indices: np.ndarray,
    n_frames: int,
) -> list[torch.Tensor]:
    """
    Load and decode JPEG frames from an HDF5 frames dataset.

    Args:
        frames_ds: HDF5 dataset containing JPEG byte arrays.
        indices:   Frame indices to load (clamped to [0, n_frames-1]).
        n_frames:  Total number of frames (for clamping).

    Returns:
        List of decoded frame tensors, each (C, H, W) uint8.
    """
    decoded = []
    for idx in indices:
        idx = max(0, min(int(idx), n_frames - 1))
        jpeg_bytes = frames_ds[idx]
        jpeg_tensor = torch.tensor(np.array(jpeg_bytes), dtype=torch.uint8)
        try:
            frame = torchvision.io.decode_jpeg(jpeg_tensor)
        except RuntimeError:
            import io
            from PIL import Image
            img = Image.open(io.BytesIO(jpeg_bytes.tobytes()))
            frame = torch.from_numpy(np.array(img))
            frame = frame.unsqueeze(0) if frame.dim() == 2 else frame.permute(2, 0, 1)
        decoded.append(frame)
    return decoded


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class VPTDataset(Dataset):
    """
    Lazy-loading video frame dataset from HDF5.

    Each split selects a coverage span per song, then samples fixed-length
    segments inside that coverage. All samples therefore share the same output
    shape ``(segment_frames, H, W)`` and remain compatible with the same
    DataLoader and HF Trainer pipeline. Optional split-specific clip transforms
    are instantiated from ``cfg.dataset.<split>.transform``.

    Args:
        cfg:       Hydra config (must contain cfg.dataset and cfg.data_dir).
        split_key: One of "train", "val", "test" — selects cfg.dataset.{split_key}
                   for per-split settings (split, coverage, segment, etc.).
    """

    def __init__(self, cfg, split_key: str):
        dcfg = cfg.dataset
        scfg = dcfg[split_key]  # per-split config (train / val / test)

        # split can be a single string or a list of strings
        splits = scfg.split
        if isinstance(splits, str):
            splits = [splits]
        else:
            splits = list(splits)

        # Resolve data path (relative → under data_dir)
        data_dir = Path(cfg.data_dir)
        data_subdir = str(dcfg.data_dir)
        self.data_path = Path(data_subdir) if Path(data_subdir).is_absolute() else data_dir / data_subdir
        self.hdf5_filename = str(dcfg.hdf5_filename)

        # Validate HDF5 files exist
        self.hdf5_paths: list[Path] = []
        for split in splits:
            p = self.data_path / split / self.hdf5_filename
            if not p.exists():
                raise FileNotFoundError(f"HDF5 not found: {p}")
            self.hdf5_paths.append(p)

        # Common config
        self.fps = float(dcfg.fps)
        self.min_midi = int(dcfg.min_midi)
        self.max_midi = int(dcfg.max_midi)
        self.n_keys = self.max_midi - self.min_midi + 1

        # Labeler strategy — per-split _target_, fallback to dataset-level, fallback to DefaultLabeler
        self.labeler = self._build_labeler(dcfg, scfg)
        self.transform = self._build_transform(dcfg, scfg)

        # Per-split config
        resolved_segment_frames = self._resolve_frame_setting(
            scfg, base_name="segment", fps=self.fps, default=None, min_value=1,
        )
        if resolved_segment_frames is None:
            raise ValueError("segment_frames or segment_seconds must be provided")
        self.segment_frames = int(resolved_segment_frames)
        resolved_segment_stride_frames = self._resolve_frame_setting(
            scfg,
            base_name="segment_stride",
            fps=self.fps,
            default=self.segment_frames,
            min_value=1,
        )
        if resolved_segment_stride_frames is None:
            raise ValueError("segment_stride_frames or segment_stride_seconds must be provided")
        self.segment_stride_frames = int(resolved_segment_stride_frames)
        self.coverage_frames = self._resolve_frame_setting(
            scfg,
            base_name="coverage",
            fps=self.fps,
            default=None,
            min_value=1,
        )
        resolved_skip_start_frames = self._resolve_frame_setting(
            scfg, base_name="skip_start", fps=self.fps, default=0, min_value=0,
        )
        resolved_skip_end_frames = self._resolve_frame_setting(
            scfg, base_name="skip_end", fps=self.fps, default=0, min_value=0,
        )
        if resolved_skip_start_frames is None or resolved_skip_end_frames is None:
            raise ValueError("skip_start and skip_end must resolve to frame counts")
        self.skip_start_frames = int(resolved_skip_start_frames)
        self.skip_end_frames = int(resolved_skip_end_frames)
        self.include_last_segment = bool(getattr(scfg, "include_last_segment", True))
        self.input_frame_stride = int(getattr(scfg, "input_frame_stride", 1))
        if self.input_frame_stride != 1:
            raise ValueError(
                "input_frame_stride != 1 is not supported by the current "
                "frame_start/frame_end stitching pipeline"
            )
        if self.coverage_frames is not None and self.coverage_frames < self.segment_frames:
            raise ValueError(
                "coverage must be at least as long as segment; got "
                f"coverage_frames={self.coverage_frames}, segment_frames={self.segment_frames}"
            )

        # Video metadata + cached labels
        # Each video records which HDF5 file it belongs to (by index into self.hdf5_paths)
        self.videos: list[dict] = []
        self._labels: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.samples: list[tuple[int, int, int]] = []  # (video_idx, frame_start, frame_end)

        self._build_index(scfg)
        split_str = "+".join(splits)
        coverage_desc = "full" if self.coverage_frames is None else f"{self.coverage_frames}f"
        print(
            f"[{split_str}/coverage={coverage_desc}/segment={self.segment_frames}f/"
            f"stride={self.segment_stride_frames}f] {len(self.videos)} videos, {len(self.samples)} samples"
        )

        # Lazy HDF5 handles (re-opened per DataLoader worker)
        self._hdf5_handles: dict[int, h5py.File] = {}

    # ----- Labeler construction -----------------------------------------------

    @staticmethod
    def _build_labeler(dcfg, scfg) -> PianorollLabeler:
        """Instantiate a PianorollLabeler via Hydra ``_target_``.

        Resolution order: scfg.labeler → dcfg.labeler → DefaultLabeler.
        ``fps``, ``n_keys``, ``min_midi`` are always injected by this method;
        the YAML only needs ``_target_`` and strategy-specific params.
        """
        fps = float(dcfg.fps)
        min_midi = int(dcfg.min_midi)
        n_keys = int(dcfg.max_midi) - min_midi + 1

        labeler_cfg = getattr(scfg, "labeler", None) or getattr(dcfg, "labeler", None)
        if labeler_cfg is None:
            return DefaultLabeler(fps, n_keys, min_midi)

        return hydra.utils.instantiate(
            labeler_cfg, fps=fps, n_keys=n_keys, min_midi=min_midi,
        )

    @staticmethod
    def _build_transform(dcfg: Any, scfg: Any):
        """Instantiate split-specific clip transform from dataset config."""
        transform_cfg = getattr(scfg, "transform", None) or getattr(dcfg, "transform", None)
        if transform_cfg is None:
            return IdentityClipTransform()
        return hydra.utils.instantiate(transform_cfg)

    @staticmethod
    def _validate_frame_setting(name: str, value: Any, min_value: int) -> int:
        frames = int(value)
        if frames < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {frames}")
        return frames

    @classmethod
    def _resolve_frame_setting(
        cls,
        scfg: Any,
        base_name: str,
        fps: float,
        default: int | None,
        min_value: int,
    ) -> int | None:
        frames_key = f"{base_name}_frames"
        seconds_key = f"{base_name}_seconds"
        frames_value = getattr(scfg, frames_key, None)
        seconds_value = getattr(scfg, seconds_key, None)

        if frames_value is not None:
            resolved = cls._validate_frame_setting(frames_key, frames_value, min_value)
            if seconds_value is not None:
                derived = cls._validate_frame_setting(
                    seconds_key,
                    math.floor(float(seconds_value) * fps + 0.5),
                    min_value,
                )
                warnings.warn(
                    f"Both {frames_key} and {seconds_key} were provided; "
                    f"using {frames_key}={resolved} and ignoring derived {derived}",
                    stacklevel=3,
                )
            return resolved

        if seconds_value is not None:
            derived = math.floor(float(seconds_value) * fps + 0.5)
            return cls._validate_frame_setting(seconds_key, derived, min_value)

        return default

    def _select_coverage(self, n_frames: int) -> tuple[int, int] | None:
        valid_start = int(self.skip_start_frames)
        valid_end = n_frames - int(self.skip_end_frames)
        if valid_end <= valid_start:
            return None

        available_frames = valid_end - valid_start
        segment_frames = int(self.segment_frames)
        if available_frames < segment_frames:
            return None

        coverage_frames = self.coverage_frames
        if coverage_frames is None or coverage_frames >= available_frames:
            return valid_start, valid_end

        coverage_start = valid_start + (available_frames - coverage_frames) // 2
        coverage_end = coverage_start + coverage_frames
        return coverage_start, coverage_end

    def _iter_segment_starts(self, coverage_start: int, coverage_end: int) -> list[int]:
        segment_frames = int(self.segment_frames)
        segment_stride_frames = int(self.segment_stride_frames)
        last_start = coverage_end - segment_frames
        starts = list(range(coverage_start, last_start + 1, segment_stride_frames))
        if self.include_last_segment and starts and starts[-1] != last_start:
            starts.append(last_start)
        return starts

    # ----- Index construction ------------------------------------------------

    def _build_index(self, _scfg) -> None:
        """Scan HDF5 files, cache labels, and build the sample list."""
        for hdf5_idx, hdf5_path in enumerate(self.hdf5_paths):
            with h5py.File(hdf5_path, "r") as hf:
                for record_time in tqdm(sorted(hf.keys()), desc=f"Indexing {hdf5_path.parent.name}"):
                    grp = hf.get(record_time)
                    if not isinstance(grp, h5py.Group):
                        continue
                    frames_ds = grp.get("frames")
                    if not isinstance(frames_ds, h5py.Dataset):
                        continue
                    n_frames = int(grp.attrs.get("n_frames", len(frames_ds)))
                    tsv_path = str(grp.attrs["tsv_path"])

                    if not Path(tsv_path).exists():
                        print(f"Warning: TSV not found, skipping: {tsv_path}")
                        continue

                    video_idx = len(self.videos)
                    self.videos.append({
                        "record_time": record_time,
                        "n_frames": n_frames,
                        "duration": float(grp.attrs.get("duration", n_frames / self.fps)),
                        "fps": float(grp.attrs.get("actual_fps", self.fps)),
                        "hdf5_idx": hdf5_idx,
                    })

                    # Cache full-song labels (cheap: ~1.3 MB per 5-min song)
                    label, velocity, velocity_mask = self.labeler(tsv_path, n_frames)
                    self._labels.append((label, velocity, velocity_mask))

                    coverage = self._select_coverage(n_frames)
                    if coverage is None:
                        continue

                    coverage_start, coverage_end = coverage
                    for frame_start in self._iter_segment_starts(coverage_start, coverage_end):
                        frame_end = frame_start + int(self.segment_frames)
                        self.samples.append((video_idx, frame_start, frame_end))

    # ----- HDF5 handles ------------------------------------------------------

    def _get_hdf5(self, hdf5_idx: int) -> h5py.File:
        """Lazy-open HDF5 file by index. Safe for multi-worker DataLoader
        (each worker opens its own handles after fork)."""
        if hdf5_idx not in self._hdf5_handles:
            path = self.hdf5_paths[hdf5_idx]
            try:
                self._hdf5_handles[hdf5_idx] = h5py.File(path, "r", swmr=True, rdcc_nbytes=0)
            except (OSError, ValueError):
                self._hdf5_handles[hdf5_idx] = h5py.File(path, "r", rdcc_nbytes=0)
        return self._hdf5_handles[hdf5_idx]

    # ----- Dataset interface --------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        """
        Returns:
            dict with keys:
                pixel_values: (T, H, W) or (T, C, H, W) float32 in [0, 1]
                labels:       dict of (T, 88) float32 tensors
                meta:         dict with record_time, frame_start, frame_end,
                              n_frames_total (for reassembly in predict.py)
        """
        video_idx, frame_start, frame_end = self.samples[idx]
        video = self.videos[video_idx]

        # --- Frames ---
        indices = np.arange(frame_start, frame_end, dtype=np.int64)
        hf = self._get_hdf5(video["hdf5_idx"])
        grp = hf.get(video["record_time"])
        if not isinstance(grp, h5py.Group):
            raise KeyError(f"Missing record group: {video['record_time']}")
        frames_ds = grp.get("frames")
        if not isinstance(frames_ds, h5py.Dataset):
            raise KeyError(f"Missing frames dataset for record: {video['record_time']}")
        frames = decode_jpeg_frames(frames_ds, indices, video["n_frames"])
        pixel_values = torch.stack(frames, dim=0)
        pixel_values = self.transform(pixel_values)
        pixel_values = pixel_values.float() / 255.0
        # Squeeze channel dim for grayscale: (T, 1, H, W) → (T, H, W)
        if pixel_values.dim() == 4 and pixel_values.shape[1] == 1:
            pixel_values = pixel_values.squeeze(1)

        # --- Labels (sliced from cache) ---
        label, velocity, velocity_mask = self._labels[video_idx]
        labels = self.labeler.slice(label, velocity, velocity_mask, frame_start, frame_end)

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "meta": {
                "record_time": video["record_time"],
                "frame_start": frame_start,
                "frame_end": frame_end,
                "n_frames_total": video["n_frames"],
            },
        }


# ---------------------------------------------------------------------------
# Audio Dataset (inherits VPTDataset's coverage/segment sampling)
# ---------------------------------------------------------------------------

def _init_audio_config(dataset, cfg):
    """Shared audio config initialization for AudioDataset and AudioVisualDataset."""
    dcfg = cfg.dataset
    data_dir = Path(cfg.data_dir)
    dataset.audio_dir = Path(str(dcfg.get("audio_dir", "Audio")))
    if not dataset.audio_dir.is_absolute():
        dataset.audio_dir = data_dir / dataset.audio_dir

    audio_cfg = dcfg.get("audio", {})
    dataset.sr = int(audio_cfg.get("sr", 16000))
    dataset.n_fft = int(audio_cfg.get("n_fft", 2048))
    dataset.n_mels = int(audio_cfg.get("n_mels", 229))
    dataset.fmin = float(audio_cfg.get("fmin", 30.0))
    dataset.fmax = float(audio_cfg.get("fmax", 8000.0))
    dataset.hop_length = int(dataset.sr / dataset.fps)
    dataset._mel_cache: dict[str, torch.Tensor] = {}


def _load_mel(dataset, record_time: str) -> torch.Tensor:
    """Load and cache mel spectrogram for a song."""
    if record_time in dataset._mel_cache:
        return dataset._mel_cache[record_time]

    wav_path = dataset.audio_dir / f"{record_time}.wav"
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    audio, file_sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if file_sr != dataset.sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=dataset.sr)

    mel = librosa.feature.melspectrogram(
        y=audio, sr=dataset.sr, hop_length=dataset.hop_length,
        n_fft=dataset.n_fft, n_mels=dataset.n_mels,
        fmin=dataset.fmin, fmax=dataset.fmax,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_tensor = torch.from_numpy(mel_db.T).float()
    mel_tensor = (mel_tensor - mel_tensor.min()) / (mel_tensor.max() - mel_tensor.min() + 1e-8)

    dataset._mel_cache[record_time] = mel_tensor
    return mel_tensor


class AudioDataset(VPTDataset):
    """Audio-only dataset. Inherits VPTDataset's coverage/segment sampling.

    Overrides __init__ to add audio config and mel caching, and __getitem__
    to return audio_features instead of pixel_values.
    """

    def __init__(self, cfg, split_key: str):
        # Init audio config before super().__init__ triggers _build_index
        # which calls _load_mel via the overridden hook
        self._cfg_for_audio = cfg
        super().__init__(cfg, split_key)
        _init_audio_config(self, cfg)
        # Preload all mel spectrograms
        for video in self.videos:
            _load_mel(self, video["record_time"])

    def __getitem__(self, idx: int) -> dict:
        video_idx, frame_start, frame_end = self.samples[idx]
        video = self.videos[video_idx]

        # --- Audio features ---
        mel = _load_mel(self, video["record_time"])
        indices = np.arange(frame_start, frame_end, dtype=np.int64)
        n_mel_frames = mel.shape[0]
        clamped = np.clip(indices, 0, n_mel_frames - 1)
        audio_features = mel[clamped]  # (T, n_mels)

        # --- Labels ---
        label, velocity, velocity_mask = self._labels[video_idx]
        labels = self.labeler.slice(label, velocity, velocity_mask, frame_start, frame_end)

        return {
            "audio_features": audio_features,
            "labels": labels,
            "meta": {
                "record_time": video["record_time"],
                "frame_start": frame_start,
                "frame_end": frame_end,
                "n_frames_total": video["n_frames"],
            },
        }


# ---------------------------------------------------------------------------
# AudioVisual Dataset (inherits VPTDataset's coverage/segment sampling)
# ---------------------------------------------------------------------------

class AudioVisualDataset(VPTDataset):
    """Combined audio-visual dataset. Inherits VPTDataset's coverage/segment sampling.

    Returns both pixel_values (from HDF5) and audio_features (from WAV),
    aligned to the same FPS. Audio temporal resolution sacrificed to match
    video frame rate (hop_length = sr / fps).
    """

    def __init__(self, cfg, split_key: str):
        self._cfg_for_audio = cfg
        super().__init__(cfg, split_key)
        _init_audio_config(self, cfg)
        for video in self.videos:
            _load_mel(self, video["record_time"])

    def __getitem__(self, idx: int) -> dict:
        # Get video data from parent
        result = super().__getitem__(idx)

        # Add audio features
        video_idx, frame_start, frame_end = self.samples[idx]
        video = self.videos[video_idx]
        mel = _load_mel(self, video["record_time"])
        indices = np.arange(frame_start, frame_end, dtype=np.int64)
        n_mel_frames = mel.shape[0]
        clamped = np.clip(indices, 0, n_mel_frames - 1)
        result["audio_features"] = mel[clamped]

        return result


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

class VPTCollator:
    """
    Custom collator for batching dataset samples.

    Stacks all tensor input keys (pixel_values, audio_features, etc.),
    stacks label tensors, and collects meta fields as plain lists.
    Works with VPTDataset, AudioDataset, and AudioVisualDataset.
    """

    def __call__(self, batch: list[dict]) -> dict:
        result = {}

        # Stack all top-level tensor keys (pixel_values, audio_features, etc.)
        for key in batch[0]:
            if key in ("labels", "meta"):
                continue
            result[key] = torch.stack([s[key] for s in batch])

        # Stack label tensors
        result["labels"] = {
            key: torch.stack([s["labels"][key] for s in batch])
            for key in batch[0]["labels"]
        }

        # Collect meta as lists
        result["meta"] = {
            key: [s["meta"][key] for s in batch]
            for key in batch[0]["meta"]
        }

        return result
