"""
criterions/multitask.py — Config-driven multi-task loss for transcription models.

Model output contains "*_logits" keys (e.g. "onset_logits", "frame_logits").
Label dicts contain plain keys (e.g. "onset", "frame").
The loss maps config weight keys to "{key}_logits" in model output and "{key}" in labels.

Loss functions per task:
  - Default (onset, offset, frame, ...): BCEWithLogitsLoss.
  - velocity: Masked MSE — velocity labels are onset-only. The loss uses
    ``velocity_mask`` when present; otherwise it falls back to an all-ones mask
    (plain MSE over the full tensor). Velocity head output is treated as a raw
    regression value (no sigmoid), and label is in [0, 1].

Return protocol (all loss classes must follow):
    forward(logits, labels) → dict[str, Tensor]
      - "loss": scalar backprop target (required).
      - Any other keys: detached scalars for logging (optional).

Available classes:
  - MultiTaskLoss: Static config-driven weights.
  - CenterMaskedMultiTaskLoss: Same per-task losses, but only on the centered
    temporal window. Accepts center-only labels of shape (B, N, C) for logits
    of shape (B, T, C), and ignores the left/right context outside that window.
  - AutoBalancedMultiTaskLoss: Learnable uncertainty-based auto-balancing
    (Kendall et al., "Multi-Task Learning Using Uncertainty to Weigh Losses").
    Loss = Σ( 0.5 * exp(-s_i) * L_i + 0.5 * s_i ), where s_i is a learnable
    log-variance parameter per task.

Example config (train/default.yaml):
    loss:
      # Static weights
      weights:
        onset: 1.0
        offset: 1.0
        frame: 1.0
        velocity: 1.0

      # Or auto-balancing (same weights dict, values are ignored)
      auto_balance:
        weights:
          onset: 1.0
          offset: 1.0
          frame: 1.0
          velocity: 1.0

    # Or centered supervision on only the middle N frames
    loss:
      _target_: criterions.multitask.CenterMaskedMultiTaskLoss
      center_frames: 51
      weights:
        onset: 1.0
        offset: 1.0
        frame: 1.0
        velocity: 1.0
"""

import torch
import torch.nn as nn


class MultiTaskLoss(nn.Module):
    """Weighted multi-task loss.

    Args:
        weights: {task_key: float weight}. Keys are plain names (e.g. "onset").
                 Model output is looked up as "{key}_logits", labels as "{key}".
                 Exception: "velocity" uses the plain "velocity" key in both.
    """

    def __init__(self, weights: dict[str, float]):
        super().__init__()
        self.weights = dict(weights)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        logits: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            logits: Model outputs containing "*_logits" and "velocity" keys.
            labels: Ground-truth labels with plain keys (onset, frame, etc.).

        Returns:
            Dict with "loss" (backprop target) and per-task scalars for logging.
        """
        result: dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=next(iter(logits.values())).device)

        for key, weight in self.weights.items():
            task_loss = self._compute_task_loss(key, logits, labels)
            if task_loss is None:
                continue

            result[key] = task_loss.detach()
            total = total + weight * task_loss

        result["loss"] = total
        return result

    def _compute_task_loss(
        self,
        key: str,
        logits: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
    ) -> torch.Tensor | None:
        prediction = self._get_prediction(key, logits)
        if prediction is None:
            return None

        if key == "velocity":
            return self._velocity_loss(
                prediction,
                labels["velocity"],
                labels.get("velocity_mask"),
            )

        return self.bce(prediction, labels[key])

    @staticmethod
    def _get_prediction(
        key: str,
        logits: dict[str, torch.Tensor],
    ) -> torch.Tensor | None:
        logit_key = key if key == "velocity" else f"{key}_logits"
        return logits.get(logit_key)

    @staticmethod
    def _velocity_loss(
        velocity_pred: torch.Tensor,
        velocity_label: torch.Tensor,
        velocity_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Masked MSE for velocity.

        Returns 0 if the mask is empty.

        ``velocity_label`` is expected to be onset-only under the current
        labeler contract.
        velocity_pred is raw (no sigmoid applied).
        """
        if velocity_mask is None:
            velocity_mask = torch.ones_like(velocity_label)
        denominator = velocity_mask.sum()
        if denominator.item() == 0:
            return torch.tensor(0.0, device=velocity_pred.device, dtype=velocity_pred.dtype)
        return (velocity_mask * (velocity_label - velocity_pred) ** 2).sum() / denominator


class CenterMaskedMultiTaskLoss(MultiTaskLoss):
    """Multi-task loss that supervises only the centered temporal window.

    Args:
        weights: Same semantics as MultiTaskLoss.
        center_frames: Number of centered frames to supervise.

    Labels may be provided either as full-length tensors with the same temporal
    size as the model output, or as already-cropped centered tensors of shape
    ``(B, center_frames, C)``. In both cases, the loss is computed only on the
    centered window of the prediction.
    """

    def __init__(self, weights: dict[str, float], center_frames: int):
        super().__init__(weights)
        if center_frames <= 0:
            raise ValueError(f"center_frames must be positive, got {center_frames}.")
        self.center_frames = int(center_frames)

    def _compute_task_loss(
        self,
        key: str,
        logits: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
    ) -> torch.Tensor | None:
        prediction = self._get_prediction(key, logits)
        if prediction is None:
            return None

        label_key = "velocity" if key == "velocity" else key
        aligned_prediction, aligned_target, full_frames = self._align_prediction_and_target(
            prediction,
            labels[label_key],
            key,
        )

        if key == "velocity":
            velocity_mask = self._align_optional_tensor(
                labels.get("velocity_mask"),
                full_frames=full_frames,
                key=key,
                tensor_name="velocity_mask",
            )
            return self._velocity_loss(aligned_prediction, aligned_target, velocity_mask)

        return self.bce(aligned_prediction, aligned_target)

    def _align_prediction_and_target(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        key: str,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        full_frames = prediction.shape[1]
        aligned_prediction = self._center_crop(
            prediction,
            target_frames=self.center_frames,
            key=key,
            tensor_name="prediction",
        )

        if target.shape[1] == full_frames:
            target = self._center_crop(
                target,
                target_frames=self.center_frames,
                key=key,
                tensor_name="label",
            )
        elif target.shape[1] != self.center_frames:
            raise ValueError(
                f"{key} label has {target.shape[1]} frames, but expected either "
                f"{full_frames} (full) or {self.center_frames} (centered).",
            )

        return aligned_prediction, target, full_frames

    def _align_optional_tensor(
        self,
        tensor: torch.Tensor | None,
        *,
        full_frames: int,
        key: str,
        tensor_name: str,
    ) -> torch.Tensor | None:
        if tensor is None:
            return None

        if tensor.shape[1] == self.center_frames:
            return tensor

        if tensor.shape[1] == full_frames:
            return self._center_crop(
                tensor,
                target_frames=self.center_frames,
                key=key,
                tensor_name=tensor_name,
            )

        raise ValueError(
            f"{key} {tensor_name} has {tensor.shape[1]} frames, but expected either "
            f"{full_frames} (full) or {self.center_frames} (centered).",
        )

    @staticmethod
    def _center_crop(
        tensor: torch.Tensor,
        *,
        target_frames: int,
        key: str,
        tensor_name: str,
    ) -> torch.Tensor:
        if tensor.dim() < 2:
            raise ValueError(
                f"{key} {tensor_name} must have a temporal axis at dim 1, got shape {tuple(tensor.shape)}.",
            )

        total_frames = tensor.shape[1]
        if total_frames < target_frames:
            raise ValueError(
                f"{key} {tensor_name} has only {total_frames} frames, but center_frames={target_frames}.",
            )

        start = (total_frames - target_frames) // 2
        end = start + target_frames
        return tensor[:, start:end, ...]


class AutoBalancedMultiTaskLoss(MultiTaskLoss):
    """Uncertainty-based auto-balancing multi-task loss.

    Extends MultiTaskLoss by replacing static weights with learnable
    log-variance parameters (Kendall et al., 2018).

    Loss = Σ( 0.5 * exp(-s_i) * L_i + 0.5 * s_i )

    When a task loss is large, its s_i increases (reducing precision exp(-s_i)),
    effectively down-weighting that task. The regularization term 0.5 * s_i
    prevents all s_i from going to infinity.

    Args:
        weights: {task_key: float} — keys define tasks (values are ignored,
                 auto-balancing replaces them). Passed through to MultiTaskLoss.
    """

    def __init__(self, weights: dict[str, float]):
        super().__init__(weights)
        # Learnable log-variance per task, initialized to 0 (= equal precision of 1.0)
        self.log_vars = nn.Parameter(torch.zeros(len(weights)))

    def forward(
        self,
        logits: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=next(iter(logits.values())).device)

        for i, key in enumerate(self.weights):
            logit_key = key if key == "velocity" else f"{key}_logits"

            if logit_key not in logits:
                continue

            if key == "velocity":
                task_loss = self._velocity_loss(
                    logits["velocity"],
                    labels["velocity"],
                    labels.get("velocity_mask"),
                )
            else:
                task_loss = self.bce(logits[logit_key], labels[key])

            # Auto-balancing: 0.5 * exp(-s) * L + 0.5 * s
            precision = torch.exp(-self.log_vars[i])
            total = total + 0.5 * precision * task_loss + 0.5 * self.log_vars[i]

            result[key] = task_loss.detach()
            result[f"{key}_log_var"] = self.log_vars[i].detach()

        result["loss"] = total
        return result
