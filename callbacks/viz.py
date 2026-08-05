"""
callbacks/viz.py — Pianoroll visualization callback for HF Trainer.

Logs side-by-side prediction vs ground-truth pianoroll images to wandb
during validation.  For each sampled validation song:
  - Binary tasks (onset, offset, frame): TP (blue) / FP (red) overlay.
  - Velocity: predicted, ground-truth, and absolute-error heatmaps.

Runs every ``every_n_evals`` trainer evaluations, sampling up to
``max_songs`` songs from the validation set.
"""

import gc
import io

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from transformers.trainer_callback import TrainerCallback
from data.dataset import VPTCollator, VPTDataset


# Keys to visualize and how to extract probabilities from model output.
# Model output has "*_probs" (already sigmoided) and "velocity" (raw).
_VIZ_TASKS = ("onset", "offset", "key_release", "frame", "velocity")


class VizCallback(TrainerCallback):
    """Pianoroll wandb visualization callback.

    Args:
        model_unwrapped: The raw transcriber (not the HF wrapper).
        val_dataset:     VPTDataset instance.
        fps:             Frames per second (unused, kept for shared-arg injection).
        min_midi:        Lowest MIDI note (unused, kept for shared-arg injection).
        decoder:         Decoder instance (unused, kept for shared-arg injection).
        every_n_evals:   Log images every N trainer evaluations.
        max_songs:       Maximum number of songs to visualize per eval.
    """

    def __init__(
        self,
        model_unwrapped: torch.nn.Module,
        val_dataset: VPTDataset,
        fps: float = 25.0,
        min_midi: int = 21,
        decoder=None,
        every_n_evals: int = 2,
        max_songs: int = 4,
    ):
        self.model = model_unwrapped
        self.val_dataset = val_dataset
        self.every_n_evals = every_n_evals
        self.max_songs = max_songs
        self._eval_count = 0

        try:
            import wandb
            self._wandb = wandb
        except ImportError:
            self._wandb = None

    # ── Main callback ──────────────────────────────────────────────────

    def on_evaluate(self, args, state, control, **kwargs):
        if not getattr(state, "is_world_process_zero", True):
            return

        self._eval_count += 1
        if self._eval_count % self.every_n_evals != 0:
            return
        if self._wandb is None or self._wandb.run is None:
            return

        device = args.device
        images = None
        batch = None
        model_out = None
        labels = None
        meta = None
        was_training = self.model.training
        self.model.eval()
        try:
            collator = VPTCollator()

            # Collect images per task key
            images: dict[str, list] = {}

            for i in range(min(len(self.val_dataset), self.max_songs)):
                sample = self.val_dataset[i]
                batch = collator([sample])

                # Forward all tensor inputs (pixel_values, audio_features, etc.)
                model_kwargs = {}
                for k, v in batch.items():
                    if k in ("labels", "meta"):
                        continue
                    if isinstance(v, torch.Tensor):
                        model_kwargs[k] = v.to(device)

                with torch.no_grad():
                    model_out = self.model(**model_kwargs)

                labels = batch["labels"]
                meta = batch["meta"]
                song_name = meta["record_time"][0]

                for key in _VIZ_TASKS:
                    # Extract prediction: *_probs for binary tasks, raw for velocity
                    if key == "velocity":
                        pred_key = "velocity"
                    else:
                        pred_key = f"{key}_probs"

                    if pred_key not in model_out:
                        continue

                    pred = model_out[pred_key][0].cpu()

                    # Label may not exist for all tasks (e.g. activation)
                    if key not in labels:
                        continue
                    label = labels[key][0].cpu().float()

                    if key == "velocity":
                        onset_label = labels.get("onset")
                        onset = onset_label[0].cpu().float() if onset_label is not None else None
                        img = _velocity_image(pred, label, onset, title=f"{song_name} ({key})")
                    else:
                        img = _pianoroll_image(pred, label, title=f"{song_name} ({key})")

                    if img is not None:
                        viz_key = f"viz/{key}"
                        images.setdefault(viz_key, [])
                        images[viz_key].append(
                            self._wandb.Image(img, caption=f"{song_name} {key}")
                        )

            if images:
                self._wandb.log(images, step=state.global_step)
        finally:
            images = None
            batch = None
            model_out = None
            labels = None
            meta = None
            if was_training:
                self.model.train()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────────────

def _pianoroll_image(
    pred: torch.Tensor,
    label: torch.Tensor,
    title: str = "",
    threshold: float = 0.5,
) -> Image.Image | None:
    """Create a pred-vs-GT pianoroll comparison image.

    Top subplot: prediction overlay (TP=blue, FP=red).
    Bottom subplot: ground truth (grayscale).
    """
    fig = None
    try:
        pred_np = (pred.numpy() > threshold).astype(np.uint8)
        label_np = label.numpy()

        tp = (pred_np == 1) & (label_np > 0.5)
        fp = (pred_np == 1) & (label_np <= 0.5)

        # RGB image (T × pitch → pitch × T × 3), white background
        rgb = np.ones((pred_np.shape[1], pred_np.shape[0], 3), dtype=np.uint8) * 255
        rgb[tp.T] = [0, 0, 255]     # blue = TP
        rgb[fp.T] = [255, 0, 0]     # red  = FP

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 10), sharex=True)
        fig.suptitle(title, fontsize=16)

        ax1.imshow(rgb, aspect="auto", origin="lower", interpolation="nearest")
        ax1.set_ylabel("Pitch")
        ax1.set_title("Prediction (TP: Blue, FP: Red)")

        ax2.imshow(label_np.T, aspect="auto", origin="lower", cmap="gray_r", interpolation="nearest")
        ax2.set_ylabel("Pitch")
        ax2.set_xlabel("Frame")
        ax2.set_title("Ground Truth")

        return _fig_to_pil(fig)
    except Exception as e:
        print(f"[VizCallback] Failed to create pianoroll image: {e}")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def _velocity_image(
    pred: torch.Tensor,
    label: torch.Tensor,
    onset_label: torch.Tensor | None,
    title: str = "",
) -> Image.Image | None:
    """Create a velocity comparison image (pred / GT / error).

    Masked to onset positions when onset labels are available.
    """
    fig = None
    try:
        pred_np = pred.numpy()
        label_np = label.numpy()

        if onset_label is not None:
            mask = onset_label.numpy() > 0.5
            pred_np = np.where(mask, pred_np, 0)
            label_np = np.where(mask, label_np, 0)

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(20, 12), sharex=True)
        fig.suptitle(title, fontsize=16)

        im1 = ax1.imshow(pred_np.T, aspect="auto", origin="lower", cmap="jet", vmin=0, vmax=1, interpolation="nearest")
        ax1.set_ylabel("Pitch")
        ax1.set_title("Predicted Velocity")
        fig.colorbar(im1, ax=ax1, label="Velocity")

        im2 = ax2.imshow(label_np.T, aspect="auto", origin="lower", cmap="jet", vmin=0, vmax=1, interpolation="nearest")
        ax2.set_ylabel("Pitch")
        ax2.set_title("Ground Truth Velocity")
        fig.colorbar(im2, ax=ax2, label="Velocity")

        error = np.abs(pred_np - label_np)
        im3 = ax3.imshow(error.T, aspect="auto", origin="lower", cmap="hot", vmin=0, vmax=0.5, interpolation="nearest")
        ax3.set_ylabel("Pitch")
        ax3.set_xlabel("Frame")
        ax3.set_title("Absolute Error")
        fig.colorbar(im3, ax=ax3, label="Error")

        return _fig_to_pil(fig)
    except Exception as e:
        print(f"[VizCallback] Failed to create velocity image: {e}")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def _fig_to_pil(fig) -> Image.Image:
    """Render a matplotlib figure to a PIL Image."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    img = Image.open(buf)
    img.load()  # force read so buffer can be freed
    buf.close()
    return img
