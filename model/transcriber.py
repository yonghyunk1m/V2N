"""
model/transcriber.py — Video-based piano transcription model.

Architecture (ex. Transcriber_OnsFra):
  1. VisualFeatureExtractor: timm backbone → (B, 1, T, D)
  2. Projection: Linear(D → dim) + Dropout
  3. Shared backbone: N x ConformerLayer (temporal context)
  4. Task-specific heads (OnsetsAndFrames-style connections):
     - onset:      BiLSTM → Linear
     - offset:     BiLSTM → Linear
     - activation: Linear  (raw activation, no sequence model)
     - frame:      concat(onset_probs.detach, offset_probs.detach, activation_probs) → BiLSTM → Linear
     - velocity:   BiLSTM → Linear

Output keys:
  - "*_logits": raw head outputs (for loss with BCEWithLogitsLoss)
  - "*_probs":  sigmoid-applied outputs (for decoder / visualization)
  - "velocity": raw regression value (no sigmoid, no _logits/_probs split)

Name mapping (OnsetsAndFrames → visual piano transcription):
  key_press  → frame   (visible key-down state)
  key_offset → offset  (visible key-up event)
"""

import torch
import torch.nn as nn

from model.module import (
    AudioFeatureExtractor, BiLSTM, ConformerLayer,
    S2SVisualFeatureExtractor, VisualFeatureExtractor,
)


class Transcriber_S2S(nn.Module):
    """Original S2S (Koepke et al., 2020) onset-only transcriber.

    Architecture: S2SVisualFeatureExtractor → FC(512, 88).
    No Conformer backbone, no BiLSTM heads — faithful to the original paper.

    Args:
        feature_extractor: S2SVisualFeatureExtractor instance.
        num_classes: Number of output classes per frame (default 88 piano keys).
    """

    def __init__(
        self,
        feature_extractor: S2SVisualFeatureExtractor,
        num_classes: int = 88,
        **kwargs,  # absorb unused config keys (dim, dropout, conformer_*, etc.)
    ):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.fc = nn.Linear(feature_extractor.output_dim, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.feature_extractor(pixel_values)  # (B, 1, T, 512)
        features = features.squeeze(1)                    # (B, T, 512)
        onset_logits = self.fc(features)                  # (B, T, 88)
        return {
            "onset_logits": onset_logits,
            "onset_probs": torch.sigmoid(onset_logits),
        }


class Transcriber_S2S_OnsetFrame(nn.Module):
    """Simple S2S-based onset + frame transcriber.

    Architecture: S2SVisualFeatureExtractor → parallel FC heads for onset and
    frame. No Conformer backbone, no BiLSTM heads.

    Args:
        feature_extractor: S2SVisualFeatureExtractor instance.
        num_classes: Number of output classes per frame (default 88 piano keys).
    """

    def __init__(
        self,
        feature_extractor: S2SVisualFeatureExtractor,
        num_classes: int = 88,
        **kwargs,  # absorb unused config keys (dim, dropout, conformer_*, etc.)
    ):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.onset_fc = nn.Linear(feature_extractor.output_dim, num_classes)
        self.frame_fc = nn.Linear(feature_extractor.output_dim, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        features = features.squeeze(1)                    # (B, T, D)
        onset_logits = self.onset_fc(features)            # (B, T, 88)
        frame_logits = self.frame_fc(features)            # (B, T, 88)
        return {
            "onset_logits": onset_logits,
            "onset_probs": torch.sigmoid(onset_logits),
            "frame_logits": frame_logits,
            "frame_probs": torch.sigmoid(frame_logits),
        }


class Transcriber_S2S_FrameOnly(nn.Module):
    """Simple S2S-based frame-only transcriber.

    Architecture: S2SVisualFeatureExtractor → FC for frame prediction.
    No Conformer backbone, no BiLSTM heads.

    Args:
        feature_extractor: S2SVisualFeatureExtractor instance.
        num_classes: Number of output classes per frame (default 88 piano keys).
    """

    def __init__(
        self,
        feature_extractor: S2SVisualFeatureExtractor,
        num_classes: int = 88,
        **kwargs,  # absorb unused config keys (dim, dropout, conformer_*, etc.)
    ):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.frame_fc = nn.Linear(feature_extractor.output_dim, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        features = features.squeeze(1)                    # (B, T, D)
        frame_logits = self.frame_fc(features)            # (B, T, 88)
        return {
            "frame_logits": frame_logits,
            "frame_probs": torch.sigmoid(frame_logits),
        }


class Transcriber_S2S_OnsetOffsetFrameVelocity(nn.Module):
    """Simple S2S-based onset + offset + frame + velocity transcriber.

    Architecture: S2SVisualFeatureExtractor -> parallel FC heads for onset,
    offset, frame, and velocity. By default, all heads read the same S2S
    features independently. Optionally, detached onset/offset probabilities can
    be concatenated into the frame head input.

    Args:
        feature_extractor: S2SVisualFeatureExtractor instance.
        num_classes: Number of output classes per frame (default 88 piano keys).
        cascade_onset_to_frame: If True, concat detached onset probabilities to
            the frame head input.
        cascade_offset_to_frame: If True, concat detached offset probabilities
            to the frame head input.
    """

    def __init__(
        self,
        feature_extractor: S2SVisualFeatureExtractor,
        num_classes: int = 88,
        cascade_onset_to_frame: bool = False,
        cascade_offset_to_frame: bool = False,
        **kwargs,  # absorb unused config keys (dim, dropout, conformer_*, etc.)
    ):
        super().__init__()
        self.cascade_onset_to_frame = cascade_onset_to_frame
        self.cascade_offset_to_frame = cascade_offset_to_frame

        self.feature_extractor = feature_extractor
        feature_dim = feature_extractor.output_dim

        self.onset_fc = nn.Linear(feature_dim, num_classes)
        self.offset_fc = nn.Linear(feature_dim, num_classes)

        frame_input_dim = feature_dim
        if self.cascade_onset_to_frame:
            frame_input_dim += num_classes
        if self.cascade_offset_to_frame:
            frame_input_dim += num_classes
        self.frame_fc = nn.Linear(frame_input_dim, num_classes)

        self.velocity_fc = nn.Linear(feature_dim, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        features = features.squeeze(1)                    # (B, T, D)

        onset_logits = self.onset_fc(features)            # (B, T, 88)
        offset_logits = self.offset_fc(features)          # (B, T, 88)
        velocity = self.velocity_fc(features)             # (B, T, 88)

        onset_probs = torch.sigmoid(onset_logits)
        offset_probs = torch.sigmoid(offset_logits)

        frame_inputs = [features]
        if self.cascade_onset_to_frame:
            frame_inputs.append(onset_probs.detach())
        if self.cascade_offset_to_frame:
            frame_inputs.append(offset_probs.detach())
        frame_logits = self.frame_fc(
            torch.cat(frame_inputs, dim=-1) if len(frame_inputs) > 1 else features
        )

        return {
            "onset_logits": onset_logits,
            "onset_probs": onset_probs,
            "offset_logits": offset_logits,
            "offset_probs": offset_probs,
            "frame_logits": frame_logits,
            "frame_probs": torch.sigmoid(frame_logits),
            "velocity": velocity,
        }


class Transcriber_OnsFra(nn.Module):
    """Video piano transcription model following OnsetsAndFrames' head design
    with shared Conformer backbone.

    Args:
        feature_extractor: VisualFeatureExtractor instance (instantiated by Hydra).
        num_classes: Number of output classes per frame (default 88 piano keys).
        dim: Hidden dimension for backbone and heads.
        dropout: Dropout rate for projection layer.
        conformer_depth: Number of ConformerLayer blocks in shared backbone.
        conformer_kernel_size: Depthwise conv kernel size in ConformerLayer.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim  # 768 for convnext_tiny

        # --- Projection ---
        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        # --- Shared backbone ---
        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        # --- Task-specific heads ---
        lstm_hidden = dim // 2

        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.offset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.activation_head = nn.Linear(dim, num_classes)
        self.velocity_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

        # Frame head combines onset/offset/activation probs → BiLSTM → Linear.
        # activation is NOT detached — it receives indirect supervision through
        # the frame loss, which is intentional (OnsetsAndFrames design).
        self.frame_head = nn.Sequential(
            BiLSTM(num_classes * 3, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            pixel_values: (B, T, H, W) grayscale video frames.
        Returns:
            Dict with *_logits, *_probs for onset/offset/activation/frame,
            plus "velocity" (raw regression, no sigmoid).
        """
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))        # (B, T, dim)
        shared = self.backbone(x)

        onset = self.onset_head(shared)
        offset = self.offset_head(shared)
        activation = self.activation_head(shared)
        velocity = self.velocity_head(shared)

        # Compute probs once (reused for frame_head input and output dict)
        onset_probs = torch.sigmoid(onset)
        offset_probs = torch.sigmoid(offset)
        activation_probs = torch.sigmoid(activation)

        frame = self.frame_head(torch.cat([
            onset_probs.detach(),
            offset_probs.detach(),
            activation_probs,       # intentionally not detached (#6)
        ], dim=-1))

        return {
            "onset_logits": onset,
            "onset_probs": onset_probs,
            "offset_logits": offset,
            "offset_probs": offset_probs,
            "activation_logits": activation,
            "activation_probs": activation_probs,
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
            "velocity": velocity,
        }


class Transcriber_OnsetOnly(nn.Module):
    """Single-task onset detection model. Same backbone as Transcriber_OnsFra,
    but only the onset head.

    Args:
        feature_extractor: VisualFeatureExtractor instance (instantiated by Hydra).
        num_classes: Number of output classes per frame (default 88 piano keys).
        dim: Hidden dimension for backbone and heads.
        dropout: Dropout rate for projection layer.
        conformer_depth: Number of ConformerLayer blocks in shared backbone.
        conformer_kernel_size: Depthwise conv kernel size in ConformerLayer.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            pixel_values: (B, T, H, W) grayscale video frames.
        Returns:
            Dict with onset_logits, onset_probs.
        """
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))        # (B, T, dim)
        shared = self.backbone(x)

        onset = self.onset_head(shared)
        return {
            "onset_logits": onset,
            "onset_probs": torch.sigmoid(onset),
        }

class Transcriber_FrameOnly(nn.Module):
    """Single-task frame detection model. Same backbone as Transcriber_OnsFra,
    but only the frame head.

    Args:
        feature_extractor: VisualFeatureExtractor instance (instantiated by Hydra).
        num_classes: Number of output classes per frame (default 88 piano keys).
        dim: Hidden dimension for backbone and heads.
        dropout: Dropout rate for projection layer.
        conformer_depth: Number of ConformerLayer blocks in shared backbone.
        conformer_kernel_size: Depthwise conv kernel size in ConformerLayer.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.frame_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            pixel_values: (B, T, H, W) grayscale video frames.
        Returns:
            Dict with frame_logits, frame_probs.
        """
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))        # (B, T, dim)
        shared = self.backbone(x)

        frame = self.frame_head(shared)
        return {
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
        }


class Transcriber_OffsetOnly(nn.Module):
    """Single-task offset detection model. Same backbone as Transcriber_OnsFra,
    but only the offset head.

    Args:
        feature_extractor: VisualFeatureExtractor instance (instantiated by Hydra).
        num_classes: Number of output classes per frame (default 88 piano keys).
        dim: Hidden dimension for backbone and heads.
        dropout: Dropout rate for projection layer.
        conformer_depth: Number of ConformerLayer blocks in shared backbone.
        conformer_kernel_size: Depthwise conv kernel size in ConformerLayer.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.offset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            pixel_values: (B, T, H, W) grayscale video frames.
        Returns:
            Dict with offset_logits, offset_probs.
        """
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))        # (B, T, dim)
        shared = self.backbone(x)

        offset = self.offset_head(shared)
        return {
            "offset_logits": offset,
            "offset_probs": torch.sigmoid(offset),
        }


class Transcriber_VelocityOnly(nn.Module):
    """Single-task velocity regression model. Same backbone as
    Transcriber_OnsFra, but only the velocity head.

    Args:
        feature_extractor: VisualFeatureExtractor instance (instantiated by Hydra).
        num_classes: Number of output classes per frame (default 88 piano keys).
        dim: Hidden dimension for backbone and heads.
        dropout: Dropout rate for projection layer.
        conformer_depth: Number of ConformerLayer blocks in shared backbone.
        conformer_kernel_size: Depthwise conv kernel size in ConformerLayer.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.velocity_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            pixel_values: (B, T, H, W) grayscale video frames.
        Returns:
            Dict with raw velocity regression output.
        """
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))        # (B, T, dim)
        shared = self.backbone(x)

        velocity = self.velocity_head(shared)
        return {
            "velocity": velocity,
        }


class Transcriber_FrameVelocity(nn.Module):
    """Frame + velocity model. Two independent heads, no cross-conditioning.

    Args:
        feature_extractor: VisualFeatureExtractor instance (instantiated by Hydra).
        num_classes: Number of output classes per frame (default 88 piano keys).
        dim: Hidden dimension for backbone and heads.
        dropout: Dropout rate for projection layer.
        conformer_depth: Number of ConformerLayer blocks in shared backbone.
        conformer_kernel_size: Depthwise conv kernel size in ConformerLayer.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.frame_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.velocity_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            pixel_values: (B, T, H, W) grayscale video frames.
        Returns:
            Dict with frame logits/probs, plus raw velocity regression.
        """
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))      # (B, T, dim)
        shared = self.backbone(x)

        frame = self.frame_head(shared)
        velocity = self.velocity_head(shared)

        return {
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
            "velocity": velocity,
        }


class Transcriber_OnsetFrame(nn.Module):
    """Onset + frame model. Two independent heads, no cross-conditioning.

    Args:
        feature_extractor: VisualFeatureExtractor instance (instantiated by Hydra).
        num_classes: Number of output classes per frame (default 88 piano keys).
        dim: Hidden dimension for backbone and heads.
        dropout: Dropout rate for projection layer.
        conformer_depth: Number of ConformerLayer blocks in shared backbone.
        conformer_kernel_size: Depthwise conv kernel size in ConformerLayer.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.frame_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            pixel_values: (B, T, H, W) grayscale video frames.
        Returns:
            Dict with onset/frame logits and probs.
        """
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))        # (B, T, dim)
        shared = self.backbone(x)

        onset = self.onset_head(shared)
        frame = self.frame_head(shared)

        return {
            "onset_logits": onset,
            "onset_probs": torch.sigmoid(onset),
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
        }


class Transcriber_OnsetFrameVelocity(nn.Module):
    """Onset + frame + velocity model. Three independent heads.

    Args:
        feature_extractor: VisualFeatureExtractor instance (instantiated by Hydra).
        num_classes: Number of output classes per frame (default 88 piano keys).
        dim: Hidden dimension for backbone and heads.
        dropout: Dropout rate for projection layer.
        conformer_depth: Number of ConformerLayer blocks in shared backbone.
        conformer_kernel_size: Depthwise conv kernel size in ConformerLayer.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.frame_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.velocity_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            pixel_values: (B, T, H, W) grayscale video frames.
        Returns:
            Dict with onset/frame logits and probs, plus raw velocity regression.
        """
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))        # (B, T, dim)
        shared = self.backbone(x)

        onset = self.onset_head(shared)
        frame = self.frame_head(shared)
        velocity = self.velocity_head(shared)

        return {
            "onset_logits": onset,
            "onset_probs": torch.sigmoid(onset),
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
            "velocity": velocity,
        }


class Transcriber_OnsetOffsetFrameVelocity(nn.Module):
    """Onset + offset + frame + velocity model with parallel task heads.

    By default, all four tasks are predicted from the same shared backbone
    without cross-conditioning between heads. Optionally, the frame head can be
    conditioned on detached onset/offset probabilities, following the cascade
    style used by the ``_Cascade`` variants.

    Args:
        feature_extractor: VisualFeatureExtractor instance (instantiated by Hydra).
        num_classes: Number of output classes per frame (default 88 piano keys).
        dim: Hidden dimension for backbone and heads.
        dropout: Dropout rate for projection layer.
        conformer_depth: Number of ConformerLayer blocks in shared backbone.
        conformer_kernel_size: Depthwise conv kernel size in ConformerLayer.
        cascade_onset_to_frame: If True, concat detached onset probabilities to
            the frame head input.
        cascade_offset_to_frame: If True, concat detached offset probabilities
            to the frame head input.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
        cascade_onset_to_frame: bool = False,
        cascade_offset_to_frame: bool = False,
    ):
        super().__init__()

        self.cascade_onset_to_frame = cascade_onset_to_frame
        self.cascade_offset_to_frame = cascade_offset_to_frame

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.offset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

        frame_input_dim = dim
        if self.cascade_onset_to_frame:
            frame_input_dim += num_classes
        if self.cascade_offset_to_frame:
            frame_input_dim += num_classes

        self.frame_head = nn.Sequential(
            BiLSTM(frame_input_dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.velocity_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            pixel_values: (B, T, H, W) grayscale video frames.
        Returns:
            Dict with onset/offset/frame logits and probs, plus raw velocity.
        """
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))      # (B, T, dim)
        shared = self.backbone(x)

        onset = self.onset_head(shared)
        offset = self.offset_head(shared)
        velocity = self.velocity_head(shared)

        onset_probs = torch.sigmoid(onset)
        offset_probs = torch.sigmoid(offset)

        frame_inputs = [shared]
        if self.cascade_onset_to_frame:
            frame_inputs.append(onset_probs.detach())
        if self.cascade_offset_to_frame:
            frame_inputs.append(offset_probs.detach())
        frame = self.frame_head(torch.cat(frame_inputs, dim=-1) if len(frame_inputs) > 1 else shared)

        return {
            "onset_logits": onset,
            "onset_probs": onset_probs,
            "offset_logits": offset,
            "offset_probs": offset_probs,
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
            "velocity": velocity,
        }


class Transcriber_OnsetOffsetFrameVelocity_SP(nn.Module):
    """HPPNet-style ``_sp`` variant with split onset vs OFV backbones.

    The visual feature extractor is shared, but the temporal transcription stack
    is split into two branches:

    - onset branch: projection -> backbone -> onset head
    - OFV branch: projection -> backbone -> offset/frame/velocity heads

    Following the ``_sp`` design, the detached onset-backbone representation is
    concatenated with the OFV-backbone representation before predicting offset,
    frame, and velocity.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.onset_proj = nn.Linear(visual_dim, dim)
        self.onset_proj_dropout = nn.Dropout(dropout)
        self.ofv_proj = nn.Linear(visual_dim, dim)
        self.ofv_proj_dropout = nn.Dropout(dropout)

        self.onset_backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )
        self.ofv_backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        conditioned_dim = dim * 2

        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.offset_head = nn.Sequential(
            BiLSTM(conditioned_dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.frame_head = nn.Sequential(
            BiLSTM(conditioned_dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.velocity_head = nn.Sequential(
            BiLSTM(conditioned_dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)

        onset_features = self.onset_proj_dropout(self.onset_proj(x))
        onset_features = self.onset_backbone(onset_features)

        ofv_features = self.ofv_proj_dropout(self.ofv_proj(x))
        ofv_features = self.ofv_backbone(ofv_features)

        onset = self.onset_head(onset_features)
        conditioned = torch.cat([ofv_features, onset_features.detach()], dim=-1)

        offset = self.offset_head(conditioned)
        frame = self.frame_head(conditioned)
        velocity = self.velocity_head(conditioned)

        return {
            "onset_logits": onset,
            "onset_probs": torch.sigmoid(onset),
            "offset_logits": offset,
            "offset_probs": torch.sigmoid(offset),
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
            "velocity": velocity,
        }


class Transcriber_OnsetFrameVelocity_Cascade(nn.Module):
    """Onset + frame + velocity model with onset→frame conditioning.

    Two conditioning modes controlled by ``cascade_mode``:

    - ``"concat"`` (default): Frame head receives backbone features
      concatenated with detached onset probabilities. This gives the frame
      head full backbone context plus an onset prior.
      Data flow: cat(shared, onset_probs.detach()) → BiLSTM → frame_logits

    - ``"activation"``: OnsetsAndFrames-style. Frame head receives detached
      onset probs + a raw activation signal (not detached, so frame loss
      trains activation_head and backbone through it).
      Data flow: cat(onset_probs.detach(), activation_probs) → BiLSTM → frame_logits

    Args:
        feature_extractor: VisualFeatureExtractor instance (instantiated by Hydra).
        num_classes: Number of output classes per frame (default 88 piano keys).
        dim: Hidden dimension for backbone and heads.
        dropout: Dropout rate for projection layer.
        conformer_depth: Number of ConformerLayer blocks in shared backbone.
        conformer_kernel_size: Depthwise conv kernel size in ConformerLayer.
        cascade_mode: ``"concat"`` or ``"activation"``.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
        cascade_mode: str = "concat",
    ):
        super().__init__()
        if cascade_mode not in ("concat", "activation"):
            raise ValueError(f"cascade_mode must be 'concat' or 'activation', got '{cascade_mode}'")
        self.cascade_mode = cascade_mode

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

        if cascade_mode == "concat":
            # Frame head: backbone features + onset probs
            frame_input_dim = dim + num_classes
        else:
            # Frame head: onset probs + activation probs (OnsetsAndFrames)
            self.activation_head = nn.Linear(dim, num_classes)
            frame_input_dim = num_classes * 2

        self.frame_head = nn.Sequential(
            BiLSTM(frame_input_dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.velocity_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))        # (B, T, dim)
        shared = self.backbone(x)

        onset = self.onset_head(shared)
        velocity = self.velocity_head(shared)
        onset_probs = torch.sigmoid(onset)

        if self.cascade_mode == "concat":
            # Concat backbone features + onset prior
            frame = self.frame_head(torch.cat([
                shared,
                onset_probs.detach(),
            ], dim=-1))
            return {
                "onset_logits": onset,
                "onset_probs": onset_probs,
                "frame_logits": frame,
                "frame_probs": torch.sigmoid(frame),
                "velocity": velocity,
            }
        else:
            # OnsetsAndFrames: activation + onset prior
            activation = self.activation_head(shared)
            activation_probs = torch.sigmoid(activation)
            frame = self.frame_head(torch.cat([
                onset_probs.detach(),
                activation_probs,
            ], dim=-1))
            return {
                "onset_logits": onset,
                "onset_probs": onset_probs,
                "activation_logits": activation,
                "activation_probs": activation_probs,
                "frame_logits": frame,
                "frame_probs": torch.sigmoid(frame),
                "velocity": velocity,
            }


class Transcriber_OnsetFrame_Cascade(nn.Module):
    """Onset + frame model with onset→frame conditioning.

    This mirrors ``Transcriber_OnsetFrameVelocity_Cascade`` but removes the
    velocity branch.

    Two conditioning modes controlled by ``cascade_mode``:

    - ``"concat"`` (default): Frame head receives backbone features
      concatenated with detached onset probabilities.
    - ``"activation"``: Frame head receives detached onset probs plus a raw
      activation signal, following the OnsetsAndFrames-style cascade.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
        cascade_mode: str = "concat",
    ):
        super().__init__()
        if cascade_mode not in ("concat", "activation"):
            raise ValueError(f"cascade_mode must be 'concat' or 'activation', got '{cascade_mode}'")
        self.cascade_mode = cascade_mode

        self.feature_extractor = feature_extractor
        visual_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(visual_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

        if cascade_mode == "concat":
            frame_input_dim = dim + num_classes
        else:
            self.activation_head = nn.Linear(dim, num_classes)
            frame_input_dim = num_classes * 2

        self.frame_head = nn.Sequential(
            BiLSTM(frame_input_dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.feature_extractor(pixel_values)  # (B, 1, T, D)
        x = x.squeeze(1)                          # (B, T, D)
        x = self.proj_dropout(self.proj(x))        # (B, T, dim)
        shared = self.backbone(x)

        onset = self.onset_head(shared)
        onset_probs = torch.sigmoid(onset)

        if self.cascade_mode == "concat":
            frame = self.frame_head(torch.cat([
                shared,
                onset_probs.detach(),
            ], dim=-1))
            return {
                "onset_logits": onset,
                "onset_probs": onset_probs,
                "frame_logits": frame,
                "frame_probs": torch.sigmoid(frame),
            }

        activation = self.activation_head(shared)
        activation_probs = torch.sigmoid(activation)
        frame = self.frame_head(torch.cat([
            onset_probs.detach(),
            activation_probs,
        ], dim=-1))
        return {
            "onset_logits": onset,
            "onset_probs": onset_probs,
            "activation_logits": activation,
            "activation_probs": activation_probs,
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
        }


# =====================================================================
# Audio-only transcribers
# =====================================================================

class AudioTranscriber_OnsetFrameVelocity(nn.Module):
    """Audio-only onset + frame + offset + velocity transcriber.

    Same architecture as video transcribers (proj → Conformer → BiLSTM heads)
    but takes audio mel spectrogram features as input.

    Audio offset = pedal release (conventional transcription).
    """

    def __init__(
        self,
        audio_feature_extractor: AudioFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = audio_feature_extractor
        audio_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(audio_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.offset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.frame_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.velocity_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, audio_features: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
        """
        Args:
            audio_features: (B, T, n_mels) mel spectrogram.
        """
        x = self.feature_extractor(audio_features)  # (B, 1, T, D)
        x = x.squeeze(1)                             # (B, T, D)
        x = self.proj_dropout(self.proj(x))
        shared = self.backbone(x)

        onset = self.onset_head(shared)
        offset = self.offset_head(shared)
        frame = self.frame_head(shared)
        velocity = self.velocity_head(shared)

        return {
            "onset_logits": onset,
            "onset_probs": torch.sigmoid(onset),
            "offset_logits": offset,
            "offset_probs": torch.sigmoid(offset),
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
            "velocity": velocity,
        }


class AudioTranscriber_OnsetsAndFrames(nn.Module):
    """Original OnsetsAndFrames architecture (Hawthorne et al. / jongwook).

    Each task has its own ConvStack (no shared backbone).
    Frame prediction uses onset/offset conditioning via combined_stack.
    No Conformer — only ConvStack + BiLSTM.

    Architecture:
        mel → onset_stack  (ConvStack + BiLSTM + Linear) → onset
        mel → offset_stack (ConvStack + BiLSTM + Linear) → offset
        mel → frame_stack  (ConvStack + Linear)          → activation (raw)
        cat(onset.detach, offset.detach, activation) → combined_stack (BiLSTM + Linear) → frame
        mel → velocity_stack (ConvStack + Linear)        → velocity
    """

    def __init__(
        self,
        audio_feature_extractor: AudioFeatureExtractor = None,
        num_classes: int = 88,
        n_mels: int = 229,
        model_complexity: int = 48,
        **kwargs,
    ):
        super().__init__()
        # audio_feature_extractor accepted for config compatibility but unused
        model_size = model_complexity * 16  # 768

        self.onset_stack = nn.Sequential(
            _OFConvStack(n_mels, model_size),
            BiLSTM(model_size, model_size // 2),
            nn.Linear(model_size, num_classes),
        )
        self.offset_stack = nn.Sequential(
            _OFConvStack(n_mels, model_size),
            BiLSTM(model_size, model_size // 2),
            nn.Linear(model_size, num_classes),
        )
        self.frame_stack = nn.Sequential(
            _OFConvStack(n_mels, model_size),
            nn.Linear(model_size, num_classes),
        )
        self.combined_stack = nn.Sequential(
            BiLSTM(num_classes * 3, model_size // 2),
            nn.Linear(model_size, num_classes),
        )
        self.velocity_stack = nn.Sequential(
            _OFConvStack(n_mels, model_size),
            nn.Linear(model_size, num_classes),
        )

    def forward(self, audio_features: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
        """
        Args:
            audio_features: (B, T, n_mels) mel spectrogram.
        """
        mel = audio_features  # (B, T, M)

        onset = self.onset_stack(mel)
        offset = self.offset_stack(mel)
        activation = self.frame_stack(mel)

        onset_probs = torch.sigmoid(onset)
        offset_probs = torch.sigmoid(offset)
        activation_probs = torch.sigmoid(activation)

        frame = self.combined_stack(torch.cat([
            onset_probs.detach(),
            offset_probs.detach(),
            activation_probs,
        ], dim=-1))

        return {
            "onset_logits": onset,
            "onset_probs": onset_probs,
            "offset_logits": offset,
            "offset_probs": offset_probs,
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
            "velocity": self.velocity_stack(mel),
        }


class _OFConvStack(nn.Module):
    """ConvStack from original OnsetsAndFrames (per-task feature extractor)."""

    def __init__(self, input_features: int, output_features: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, output_features // 16, (3, 3), padding=1),
            nn.BatchNorm2d(output_features // 16),
            nn.ReLU(),
            nn.Conv2d(output_features // 16, output_features // 16, (3, 3), padding=1),
            nn.BatchNorm2d(output_features // 16),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Dropout(0.25),
            nn.Conv2d(output_features // 16, output_features // 8, (3, 3), padding=1),
            nn.BatchNorm2d(output_features // 8),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Dropout(0.25),
        )
        self.fc = nn.Sequential(
            nn.Linear((output_features // 8) * (input_features // 4), output_features),
            nn.Dropout(0.5),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """(B, T, M) → (B, T, output_features)"""
        x = mel.unsqueeze(1)                      # (B, 1, T, M)
        x = self.cnn(x)                            # (B, C, T, M//4)
        x = x.permute(0, 2, 1, 3).flatten(2)      # (B, T, C * M//4)
        x = self.fc(x)                             # (B, T, output_features)
        return x


class AudioTranscriber_OnsetFrame(nn.Module):
    """Audio-only onset + frame + offset transcriber (no velocity)."""

    def __init__(
        self,
        audio_feature_extractor: AudioFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = audio_feature_extractor
        audio_dim = self.feature_extractor.output_dim

        self.proj = nn.Linear(audio_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.offset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.frame_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, audio_features: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
        x = self.feature_extractor(audio_features)
        x = x.squeeze(1)
        x = self.proj_dropout(self.proj(x))
        shared = self.backbone(x)

        onset = self.onset_head(shared)
        offset = self.offset_head(shared)
        frame = self.frame_head(shared)

        return {
            "onset_logits": onset,
            "onset_probs": torch.sigmoid(onset),
            "offset_logits": offset,
            "offset_probs": torch.sigmoid(offset),
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
        }


# =====================================================================
# AudioVisual transcribers (early fusion)
# =====================================================================

class AudioVisualTranscriber_OnsetFrameVelocity(nn.Module):
    """AudioVisual early-fusion transcriber.

    Projects video and audio features to the same dimension, adds them,
    then passes through shared Conformer backbone and task heads.

    Produces both key_release (visual) and offset (audio/pedal) heads.
    """

    def __init__(
        self,
        feature_extractor: VisualFeatureExtractor,
        audio_feature_extractor: AudioFeatureExtractor,
        num_classes: int = 88,
        dim: int = 768,
        dropout: float = 0.5,
        conformer_depth: int = 3,
        conformer_kernel_size: int = 31,
    ):
        super().__init__()

        self.feature_extractor = feature_extractor
        self.audio_feature_extractor = audio_feature_extractor

        visual_dim = self.feature_extractor.output_dim
        audio_dim = self.audio_feature_extractor.output_dim

        self.visual_proj = nn.Linear(visual_dim, dim)
        self.audio_proj = nn.Linear(audio_dim, dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),  # RMSNorm(dim)
            *[ConformerLayer(dim, conv_kernel_size=conformer_kernel_size)
              for _ in range(conformer_depth)],
        )

        lstm_hidden = dim // 2
        self.onset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.key_release_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.offset_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.frame_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )
        self.velocity_head = nn.Sequential(
            BiLSTM(dim, lstm_hidden),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, pixel_values: torch.Tensor,
                audio_features: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
        """
        Args:
            pixel_values:   (B, T, H, W) grayscale video frames.
            audio_features: (B, T, n_mels) mel spectrogram.
        """
        v = self.feature_extractor(pixel_values).squeeze(1)    # (B, T, D_v)
        a = self.audio_feature_extractor(audio_features).squeeze(1)  # (B, T, D_a)

        # Early fusion: project + add
        fused = self.visual_proj(v) + self.audio_proj(a)       # (B, T, dim)
        fused = self.proj_dropout(fused)
        shared = self.backbone(fused)

        onset = self.onset_head(shared)
        key_release = self.key_release_head(shared)
        offset = self.offset_head(shared)
        frame = self.frame_head(shared)
        velocity = self.velocity_head(shared)

        return {
            "onset_logits": onset,
            "onset_probs": torch.sigmoid(onset),
            "key_release_logits": key_release,
            "key_release_probs": torch.sigmoid(key_release),
            "offset_logits": offset,
            "offset_probs": torch.sigmoid(offset),
            "frame_logits": frame,
            "frame_probs": torch.sigmoid(frame),
            "velocity": velocity,
        }
