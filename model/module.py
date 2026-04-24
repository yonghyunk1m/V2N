"""
model/module.py — Reusable sub-modules for video piano transcription.

Components:
  - BiLSTM: Bidirectional LSTM wrapper
  - ConvStack: 2D convolutional feature processor
  - VisualFeatureExtractor: timm backbone for frame-level visual features
  - S2SVisualFeatureExtractor: S2S-style local temporal visual encoder
  - RMSNorm: Root Mean Square Layer Normalization
  - FeedForward: SwiGLU feed-forward network
  - ConformerConvModule: Conformer-style convolution module
  - ConformerLayer: Conv + FFN block (attention-free variant)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import timm
from torchvision.models.resnet import BasicBlock, ResNet


def _sample_shared_time_perm(time_steps: int, device: torch.device) -> torch.Tensor:
    """Sample one time permutation and share it across DDP ranks."""
    perm = torch.empty(time_steps, device=device, dtype=torch.long)
    if dist.is_available() and dist.is_initialized():
        if dist.get_rank() == 0:
            perm.copy_(torch.randperm(time_steps, device=device))
        dist.broadcast(perm, src=0)
        return perm
    return torch.randperm(time_steps, device=device)

class VisualFeatureExtractor(nn.Module):
    """Extract frame-level features from grayscale video using a timm backbone.

    Input:  (B, T, H, W) grayscale video frames
    Output: (B, 1, T, D) where D = backbone's last feature channel count

    Uses grad_sampling during training: only backpropagates through a random
    subset of frames to reduce memory, while the rest are processed with
    torch.no_grad().
    """

    def __init__(self, backbone_name: str = "convnext_tiny.fb_in22k",
                 pretrained: bool = True, grad_sampling: float = 0.2):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, in_chans=1,
            features_only=True, drop_path_rate=0.0,
        )
        self.grad_sampling = grad_sampling
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 64, 64)
            self.output_dim = int(self.backbone(dummy)[-1].shape[1])

    def _extract(self, x: torch.Tensor) -> torch.Tensor:
        """Run backbone on (B, T, H, W) frames, return (B, 1, T, D)."""
        B, T, H, W = x.shape
        features = self.backbone(x.view(B * T, 1, H, W))[-1]   # last stage
        return features.mean((-2, -1)).view(B, T, -1).unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.grad_sampling >= 1.0:
            return self._extract(x)

        # Grad sampling: backprop through random subset only
        T = x.shape[1]
        num_grad = max(1, int(T * self.grad_sampling))
        perm = _sample_shared_time_perm(T, x.device)
        grad_idx, nograd_idx = perm[:num_grad], perm[num_grad:]

        feat_grad = self._extract(x[:, grad_idx])
        with torch.no_grad():
            feat_nograd = self._extract(x[:, nograd_idx])

        B, C, _, D = feat_grad.shape
        output = torch.empty(B, C, T, D, device=x.device, dtype=feat_grad.dtype)
        output[:, :, grad_idx] = feat_grad
        output[:, :, nograd_idx] = feat_nograd
        return output


class S2SAggregationModule(nn.Module):
    """Temporal aggregation from S2SNet using channel-wise 3D convolution."""

    def __init__(self, window_size: int = 5):
        super().__init__()
        self.window_size = window_size
        self.conv = nn.Conv3d(
            64,
            64,
            kernel_size=(window_size, 1, 1),
            stride=1,
            padding=0,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] != self.window_size:
            raise ValueError(
                f"Expected {self.window_size} frames per window, got {x.shape[2]}."
            )
        return self.conv(x).squeeze(2)


class S2SSlopeModule(nn.Module):
    """S2S-inspired slope prior adapted to arbitrary feature map sizes."""

    def __init__(self):
        super().__init__()
        self.conv11 = nn.Conv1d(1, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv12 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(320, 256, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x: torch.Tensor, slope: torch.Tensor) -> torch.Tensor:
        slope_features = self.conv12(self.conv11(slope)).unsqueeze(2)
        slope_features = F.interpolate(
            slope_features,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.conv2(torch.cat([x, slope_features], dim=1))


class S2SVisualFeatureExtractor(nn.Module):
    """Extract per-frame local features with an S2S-style temporal encoder.

    Input:  (B, T, H, W) grayscale video frames
    Output: (B, 1, T, D) where D = 512 for the default ResNet-18 backbone

    Unlike the original clip-level S2SNet, this variant applies the S2S
    aggregation window around every frame so it can feed AVAPT's sequence
    transcribers. The slope prior is preserved, but resized dynamically to match
    the feature-map resolution used in this project.
    """

    def __init__(
        self,
        window_size: int = 5,
        pretrained: bool = False,
        grad_sampling: float = 1.0,
        layers: tuple[int, int, int, int] = (2, 2, 2, 2),
    ):
        super().__init__()
        if pretrained:
            raise ValueError("S2SVisualFeatureExtractor does not provide pretrained weights.")
        if window_size <= 0 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer.")

        backbone = ResNet(BasicBlock, list(layers), num_classes=1000)
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        self.window_size = window_size
        self.grad_sampling = grad_sampling
        self.pad = window_size // 2

        self.block0 = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.aggregation = S2SAggregationModule(window_size=window_size)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.slope = S2SSlopeModule()
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.output_dim = backbone.fc.in_features

    @staticmethod
    def _make_slope_vector(batch_size: int, device: torch.device) -> torch.Tensor:
        slope = torch.arange(1, 89, device=device, dtype=torch.float32) / 88.0
        return slope.view(1, 1, 88).repeat(batch_size, 1, 1)

    def _extract_positions(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = x.shape
        num_positions = int(positions.numel())
        if num_positions == 0:
            return x.new_empty(batch_size, 1, 0, self.output_dim)

        padded = F.pad(x.unsqueeze(1), (0, 0, 0, 0, self.pad, self.pad), mode="replicate")
        padded = padded.squeeze(1)

        offsets = torch.arange(self.window_size, device=x.device)
        window_indices = positions.unsqueeze(1) + offsets.unsqueeze(0)
        windows = padded[:, window_indices].contiguous()

        windows = windows.view(batch_size * num_positions * self.window_size, 1, height, width)
        stem = self.block0(windows)
        _, channels, stem_height, stem_width = stem.shape

        stem = stem.view(
            batch_size,
            num_positions,
            self.window_size,
            channels,
            stem_height,
            stem_width,
        )
        stem = stem.permute(0, 1, 3, 2, 4, 5).reshape(
            batch_size * num_positions,
            channels,
            self.window_size,
            stem_height,
            stem_width,
        )

        features = self.aggregation(stem)
        features = self.layer1(features)
        features = self.layer2(features)
        features = self.layer3(features)
        features = self.slope(
            features,
            self._make_slope_vector(batch_size * num_positions, x.device),
        )
        features = self.layer4(features)
        features = self.avgpool(features)
        features = torch.flatten(features, 1)
        return features.view(batch_size, num_positions, -1).unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        time_steps = x.shape[1]
        all_positions = torch.arange(time_steps, device=x.device)

        if not self.training or self.grad_sampling >= 1.0:
            return self._extract_positions(x, all_positions)

        num_grad = min(time_steps, max(1, int(time_steps * self.grad_sampling)))
        perm = _sample_shared_time_perm(time_steps, x.device)
        grad_idx = perm[:num_grad]
        nograd_idx = perm[num_grad:]

        feat_grad = self._extract_positions(x, grad_idx)
        if nograd_idx.numel() == 0:
            return feat_grad

        with torch.no_grad():
            feat_nograd = self._extract_positions(x, nograd_idx)

        batch_size, channels, _, dim = feat_grad.shape
        output = torch.empty(batch_size, channels, time_steps, dim, device=x.device, dtype=feat_grad.dtype)
        output[:, :, grad_idx] = feat_grad
        output[:, :, nograd_idx] = feat_nograd
        return output

class BiLSTM(nn.Module):
    """Bidirectional LSTM.

    Input:  (B, T, input_features)
    Output: (B, T, recurrent_features * 2)
    """

    def __init__(self, input_features: int, recurrent_features: int):
        super().__init__()
        self.rnn = nn.LSTM(
            input_features, recurrent_features,
            batch_first=True, bidirectional=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rnn(x)[0]

# ---------------------------------------------------------------------------
# Conformer building blocks
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).type_as(x) * self.weight


class FeedForward(nn.Module):
    """SwiGLU feed-forward network.

    Hidden dim is rounded up to the nearest multiple of 256 for hardware efficiency.

    Input/Output: (B, T, dim)
    """

    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.1):
        super().__init__()
        hidden_dim = int(2 * (dim * mult) / 3)
        hidden_dim = 256 * ((hidden_dim + 255) // 256)

        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class ConformerConvModule(nn.Module):
    """Conformer convolution module: pointwise → GLU → depthwise → norm → SiLU → pointwise.

    Input/Output: (B, C, T)  (channel-first)
    """

    def __init__(self, dim: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(dim, 2 * dim, kernel_size=1),
            nn.GLU(dim=1),
            nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, padding="same"),
        )
        self.norm = nn.LayerNorm(dim)#RMSNorm(dim)
        self.proj = nn.Conv1d(dim, dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)                                    # (B, C, T)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)   # norm over C
        x = F.silu(x)
        x = self.proj(x)
        return self.dropout(x)


class AudioFeatureExtractor(nn.Module):
    """Extract frame-level features from mel spectrogram using a Conv2D stack.

    Input:  (B, T, n_mels) mel spectrogram frames
    Output: (B, 1, T, D) matching VisualFeatureExtractor output format

    Architecture: Conv2D stack processes (B*T, 1, n_mels, 1) slices with
    frequency-axis pooling, then a linear projection to output_dim.
    """

    def __init__(self, n_mels: int = 229, output_dim: int = 768,
                 conv_channels: int = 48, dropout: float = 0.1):
        super().__init__()
        self.output_dim = output_dim

        # Conv stack: (B*T, 1, n_mels, 1) → (B*T, C*2, n_mels//4, 1)
        self.conv = nn.Sequential(
            nn.Conv2d(1, conv_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(conv_channels),
            nn.ReLU(),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(conv_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),       # n_mels // 2
            nn.Dropout(dropout),
            nn.Conv2d(conv_channels, conv_channels * 2, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(conv_channels * 2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),       # n_mels // 4
            nn.Dropout(dropout),
        )

        fc_input_dim = conv_channels * 2 * (n_mels // 4)
        self.fc = nn.Linear(fc_input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, n_mels) mel spectrogram frames.
        Returns:
            (B, 1, T, D) feature tensor.
        """
        B, T, M = x.shape
        # Process each frame independently through conv stack
        x = x.view(B * T, 1, M, 1)             # (B*T, 1, n_mels, 1)
        x = self.conv(x)                         # (B*T, C*2, n_mels//4, 1)
        x = x.squeeze(-1)                        # (B*T, C*2, n_mels//4)
        x = x.view(B * T, -1)                    # (B*T, C*2 * n_mels//4)
        x = self.fc(x)                           # (B*T, D)
        return x.view(B, T, -1).unsqueeze(1)     # (B, 1, T, D)


class ConformerLayer(nn.Module):
    """Single Conformer layer: Conv → FFN (attention-free variant).

    Input/Output: (B, T, dim)
    """

    def __init__(self, dim: int, ffn_mult: int = 4, conv_kernel_size: int = 31,
                 dropout: float = 0.1):
        super().__init__()
        self.conv_norm = nn.LayerNorm(dim)#RMSNorm(dim)
        self.conv = ConformerConvModule(dim, kernel_size=conv_kernel_size, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(dim)#RMSNorm(dim)
        self.ffn = FeedForward(dim, mult=ffn_mult, dropout=dropout)
        # self.final_norm = nn.LayerNorm(dim)#RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.conv(self.conv_norm(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.ffn(self.ffn_norm(x))
        return x #self.final_norm(x)
