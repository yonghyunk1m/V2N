"""
data/augment.py - AlbumentationsX-backed video clip augmentation utilities.

These transforms are designed for V2N's grayscale video clips and follow the
Albumentations video path by passing clips through the ``images`` target so one
random parameter sample is reused across every frame in the clip.
"""

from collections.abc import Sequence
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch

cv2.setNumThreads(0)
if hasattr(cv2, "ocl"):
    cv2.ocl.setUseOpenCL(False)


class IdentityClipTransform:
    """No-op transform used when a split has no online augmentation."""

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        return clip


class AlbumentationsVideoTransformBase:
    """Reusable base for AlbumentationsX video clip transforms."""

    def __init__(self):
        self._pipelines: dict[tuple[int, int], Any] = {}

    @staticmethod
    def _prepare_clip(clip: torch.Tensor) -> tuple[torch.Tensor, bool, torch.dtype]:
        if clip.dim() == 3:
            return clip.unsqueeze(1), True, clip.dtype
        if clip.dim() == 4:
            return clip, False, clip.dtype
        raise ValueError(f"clip must have shape (T,H,W) or (T,C,H,W), got {tuple(clip.shape)}")

    @staticmethod
    def _restore_clip(clip: torch.Tensor, squeezed: bool, dtype: torch.dtype) -> torch.Tensor:
        clip = clip.squeeze(1) if squeezed else clip
        if clip.dtype != dtype:
            if torch.is_floating_point(torch.empty((), dtype=dtype)):
                return clip.float() / 255.0
            return clip.to(dtype=dtype)
        return clip

    @staticmethod
    def _to_numpy_clip(clip: torch.Tensor) -> np.ndarray:
        clip = clip.detach().cpu()
        if clip.dtype != torch.uint8:
            clip = (clip.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)

        if clip.shape[1] == 1:
            return np.ascontiguousarray(clip.squeeze(1).numpy())
        return np.ascontiguousarray(clip.permute(0, 2, 3, 1).numpy())

    @staticmethod
    def _from_numpy_clip(clip_np: np.ndarray, squeezed: bool) -> torch.Tensor:
        clip_np = np.ascontiguousarray(clip_np)
        clip = torch.from_numpy(clip_np)
        if clip.dim() == 3:
            return clip if squeezed else clip.unsqueeze(1)
        return clip.permute(0, 3, 1, 2)

    def _is_enabled(self) -> bool:
        return True

    def _build_ops(self, height: int, width: int, A: Any, cv2: Any) -> list[Any]:
        raise NotImplementedError

    def _build_pipeline(self, height: int, width: int):
        ops = self._build_ops(height, width, A, cv2)
        return A.Compose(ops, p=1.0, telemetry=False)

    def _get_pipeline(self, height: int, width: int):
        key = (height, width)
        if key not in self._pipelines:
            self._pipelines[key] = self._build_pipeline(height, width)
        return self._pipelines[key]

    def _apply_albumentations(self, clip: torch.Tensor) -> torch.Tensor:
        clip_np = self._to_numpy_clip(clip)
        pipeline = self._get_pipeline(height=clip_np.shape[1], width=clip_np.shape[2])
        transformed = pipeline(images=clip_np)["images"]
        return self._from_numpy_clip(transformed, squeezed=(clip.dim() == 3))

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        if not self._is_enabled():
            return clip
        clip, squeezed, dtype = self._prepare_clip(clip)
        clip = self._apply_albumentations(clip)
        return self._restore_clip(clip, squeezed, dtype)


class AlbumentationsVideoTransform(AlbumentationsVideoTransformBase):
    """AlbumentationsX-backed video clip augmentation for grayscale V2N."""

    def __init__(
        self,
        spatial_jitter: bool = False,
        brightness_jitter: bool = False,
        rand_rotate: bool = False,
        rand_erase: bool = False,
        gaussian_noise: bool = False,
        spatial_jitter_scale: Sequence[float] = (0.96, 1.001),
        brightness: float = 0.1,
        brightness_p: float = 0.4,
        rotation_degrees: float = 0.2,
        rotation_p: float = 0.4,
        rand_erase_p: float = 0.5,
        erase_scale: Sequence[float] = (0.02, 0.33),
        erase_ratio: Sequence[float] = (0.3, 3.3),
        erase_value: float = 0.0,
        gaussian_noise_p: float = 0.4,
        gaussian_noise_sigma: float = 0.1,
    ):
        super().__init__()
        self.spatial_jitter = bool(spatial_jitter)
        self.brightness_jitter = bool(brightness_jitter)
        self.rand_rotate = bool(rand_rotate)
        self.rand_erase = bool(rand_erase)
        self.gaussian_noise = bool(gaussian_noise)
        self.spatial_jitter_scale = self._as_pair(spatial_jitter_scale, "spatial_jitter_scale")
        self.erase_scale = self._as_pair(erase_scale, "erase_scale")
        self.erase_ratio = self._as_pair(erase_ratio, "erase_ratio")
        self.brightness = float(brightness)
        self.brightness_p = float(brightness_p)
        self.rotation_degrees = float(rotation_degrees)
        self.rotation_p = float(rotation_p)
        self.rand_erase_p = float(rand_erase_p)
        self.erase_value = float(erase_value)
        self.gaussian_noise_p = float(gaussian_noise_p)
        self.gaussian_noise_sigma = float(gaussian_noise_sigma)

    @staticmethod
    def _as_pair(values: Sequence[float], name: str) -> tuple[float, float]:
        if len(values) != 2:
            raise ValueError(f"{name} must contain exactly 2 values, got {values}")
        lo, hi = float(values[0]), float(values[1])
        if lo <= 0 or hi <= 0 or lo > hi:
            raise ValueError(f"{name} must satisfy 0 < low <= high, got {values}")
        return lo, hi

    def _is_enabled(self) -> bool:
        return any([
            self.spatial_jitter,
            self.brightness_jitter,
            self.rand_rotate,
            self.rand_erase,
            self.gaussian_noise,
        ])

    def _build_ops(self, height: int, width: int, A: Any, cv2: Any) -> list[Any]:
        transforms = []
        if self.spatial_jitter:
            transforms.append(
                A.RandomScale(
                    scale_limit=(self.spatial_jitter_scale[0] - 1.0, self.spatial_jitter_scale[1] - 1.0),
                    interpolation=cv2.INTER_NEAREST,
                    mask_interpolation=cv2.INTER_NEAREST,
                    p=1.0,
                )
            )
            transforms.append(
                A.RandomCrop(
                    height=height,
                    width=width,
                    pad_if_needed=True,
                    pad_position="random",
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0.0,
                    fill_mask=0.0,
                    p=1.0,
                )
            )
        if self.brightness_jitter:
            transforms.append(
                A.RandomBrightnessContrast(
                    brightness_limit=(-self.brightness, self.brightness),
                    contrast_limit=(0.0, 0.0),
                    p=self.brightness_p,
                )
            )
        if self.rand_rotate:
            transforms.append(
                A.Rotate(
                    limit=(-self.rotation_degrees, self.rotation_degrees),
                    interpolation=cv2.INTER_NEAREST,
                    mask_interpolation=cv2.INTER_NEAREST,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0.0,
                    fill_mask=0.0,
                    crop_border=False,
                    p=self.rotation_p,
                )
            )
        if self.rand_erase:
            transforms.append(
                A.Erasing(
                    scale=self.erase_scale,
                    ratio=self.erase_ratio,
                    fill=self.erase_value,
                    p=self.rand_erase_p,
                )
            )
        if self.gaussian_noise:
            transforms.append(
                A.GaussNoise(
                    std_range=(0.0, self.gaussian_noise_sigma),
                    mean_range=(0.0, 0.0),
                    per_channel=False,
                    noise_scale_factor=1.0,
                    p=self.gaussian_noise_p,
                )
            )
        return transforms
