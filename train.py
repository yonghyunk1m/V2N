"""
train.py — Training pipeline using HuggingFace Trainer.

Usage:
    python train.py --config-path configs/oofv_1s

Data flow:
    pixel_values → model → logits (dict, keys match label keys)
                             ↓
                   MultiTaskLoss(logits, labels) → total_loss
                             ↓  (eval only, every N evals)
                   logits → decoder → NoteEvents → mir_eval
"""

import inspect
import gc
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import hydra
import torch
from accelerate.utils import DistributedDataParallelKwargs
from omegaconf import DictConfig, ListConfig, OmegaConf
from transformers import Trainer, TrainingArguments
from transformers.training_args import ParallelMode

from data.dataset import AudioDataset, AudioVisualDataset, VPTCollator, VPTDataset
from utils.wandb_run import ensure_wandb_id, ensure_wandb_run, finish_wandb_run, wandb_enabled


# ─────────────────────────────────────────────────────────────────────────
# Model wrapper (makes HF Trainer happy)
# ─────────────────────────────────────────────────────────────────────────

class VPTModelForTraining(torch.nn.Module):
    """Thin wrapper that stores loss_fn and returns loss in forward().

    loss_fn must follow the dict protocol:
        forward(logits, labels) → {"loss": Tensor, ...extra logging keys}
    """

    def __init__(self, transcriber: torch.nn.Module, loss_fn: torch.nn.Module):
        super().__init__()
        self.transcriber = transcriber
        self.loss_fn = loss_fn

    def forward(self, labels=None, meta=None, **kwargs):
        # Forward all non-labels/meta keys to the transcriber
        logits = self.transcriber(**kwargs)

        loss_dict: dict[str, torch.Tensor] = {}
        if labels is not None:
            loss_dict = self.loss_fn(logits, labels)

        return _TrainerOutput(
            loss=loss_dict.get("loss"),
            logits=logits,
            loss_dict=loss_dict,
        )


class _TrainerOutput:
    """Minimal output container compatible with HF Trainer."""

    def __init__(self, loss, logits, loss_dict=None):
        self.loss = loss
        self.logits = logits
        # All keys except "loss" are extra metrics for logging.
        self.loss_extras = {
            k: v for k, v in (loss_dict or {}).items() if k != "loss"
        }


# ─────────────────────────────────────────────────────────────────────────
# Custom Trainer
# ─────────────────────────────────────────────────────────────────────────

class VPTTrainer(Trainer):
    """HF Trainer subclass for multi-task transcription.

    Overrides compute_loss, prediction_step, log, and evaluate to handle
    dict labels and loss_extras logging.

    The loss_fn returns {"loss": Tensor, ...extras}.  Keys other than "loss"
    are treated as logging-only metrics and are prefixed automatically:
        Train: loss_{key}      (e.g. loss_onset)
        Eval:  eval_loss_{key} (e.g. eval_loss_onset)
    """

    def _reset_extras(self):
        self._extras_accum: dict[str, float] = {}
        self._extras_count = 0

    def _wrap_model(self, model, training=True, dataloader=None):
        wrapped = super()._wrap_model(model, training=training, dataloader=dataloader)

        if (
            training
            and self.args.parallel_mode == ParallelMode.DISTRIBUTED
            and bool(getattr(self.args, "torch_compile", False))
            and self.accelerator.ddp_handler is not None
        ):
            kwargs = self.accelerator.ddp_handler.to_kwargs()
            kwargs["static_graph"] = True
            kwargs["find_unused_parameters"] = False
            self.accelerator.ddp_handler = DistributedDataParallelKwargs(**kwargs)

        return wrapped

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Forward all input keys (pixel_values, audio_features, etc.)
        model_inputs = {
            k: v for k, v in inputs.items() if k != "meta"
        }
        outputs: _TrainerOutput = model(**model_inputs)
        # Accumulate extra loss metrics for train logging
        if not hasattr(self, "_extras_accum"):
            self._reset_extras()
        for k, v in outputs.loss_extras.items():
            self._extras_accum[k] = self._extras_accum.get(k, 0.0) + v.item()
        self._extras_count += 1

        if return_outputs:
            return outputs.loss, outputs
        return outputs.loss

    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        # Inject averaged extra loss metrics at HF Trainer's logging_steps
        if self._extras_count > 0 and "loss" in logs:
            for k, total in self._extras_accum.items():
                logs[f"loss_{k}"] = total / self._extras_count
            self._reset_extras()
        super().log(logs, *args, **kwargs)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # Move all tensor inputs to device
        model_inputs = {}
        for k, v in inputs.items():
            if k == "meta":
                continue
            elif k == "labels":
                if not isinstance(v, dict):
                    raise TypeError("inputs['labels'] must be a dict[str, Tensor].")
                model_inputs[k] = {lk: lv.to(self.args.device) for lk, lv in v.items()}
            elif isinstance(v, torch.Tensor):
                model_inputs[k] = v.to(self.args.device)
            else:
                model_inputs[k] = v

        with torch.no_grad():
            outputs: _TrainerOutput = model(**model_inputs)

        # Accumulate extra loss metrics for eval logging
        for k, v in outputs.loss_extras.items():
            self._eval_extras[k] = self._eval_extras.get(k, 0.0) + v.item()
        self._eval_extras_count += 1

        return (outputs.loss, None, None)

    def evaluate(self, *args, **kwargs):
        self._eval_extras: dict[str, float] = {}
        self._eval_extras_count = 0
        metrics = super().evaluate(*args, **kwargs)
        if self._eval_extras_count > 0:
            extra = {
                f"eval_loss_{k}": total / self._eval_extras_count
                for k, total in self._eval_extras.items()
            }
            metrics.update(extra)
            # super().evaluate() already called self.log() before returning,
            # so we log the extra eval losses separately.
            self.log(extra)
        return metrics


# ─────────────────────────────────────────────────────────────────────────
# Build helpers
# ─────────────────────────────────────────────────────────────────────────

def build_model(cfg: DictConfig) -> tuple[torch.nn.Module, torch.nn.Module, VPTModelForTraining]:
    """Instantiate feature_extractor(s) → transcriber → loss → wrapper."""
    extractors = {}

    # Visual feature extractor (optional — not used in audio-only)
    if "feature_extractor" in cfg.model:
        extractors["feature_extractor"] = hydra.utils.instantiate(cfg.model.feature_extractor)

    # Audio feature extractor (optional — not used in video-only)
    if "audio_feature_extractor" in cfg.model:
        extractors["audio_feature_extractor"] = hydra.utils.instantiate(cfg.model.audio_feature_extractor)

    transcriber = hydra.utils.instantiate(
        cfg.model.transcriber, **extractors,
    )

    loss_fn = hydra.utils.instantiate(cfg.train.loss)

    wrapped = VPTModelForTraining(transcriber, loss_fn)
    return transcriber, loss_fn, wrapped


def build_training_args(cfg: DictConfig) -> TrainingArguments:
    """Build HF TrainingArguments from config.

    Reads from cfg.train.trainer (HF args) + cfg.output_dir + cfg.dataset.dataloader.
    """
    ta = cfg.train.trainer
    optional_kwargs: dict[str, Any] = {}
    training_args_signature = inspect.signature(TrainingArguments.__init__)

    ddp_find_unused_parameters = ta.get("ddp_find_unused_parameters")
    if ddp_find_unused_parameters is not None:
        optional_kwargs["ddp_find_unused_parameters"] = bool(ddp_find_unused_parameters)

    ddp_backend = ta.get("ddp_backend")
    if ddp_backend is not None:
        optional_kwargs["ddp_backend"] = str(ddp_backend)

    eval_strategy_key = "evaluation_strategy"
    if "evaluation_strategy" not in training_args_signature.parameters:
        if "eval_strategy" in training_args_signature.parameters:
            eval_strategy_key = "eval_strategy"
        else:
            raise TypeError(
                "TrainingArguments does not support either 'evaluation_strategy' or 'eval_strategy'."
            )

    optional_kwargs[eval_strategy_key] = str(ta.eval_strategy)

    # Optional: optimizer selection (default: adamw_torch)
    optim = ta.get("optim")
    if optim is not None:
        optional_kwargs["optim"] = str(optim)

    # Optional: num_train_epochs (alternative to max_steps)
    num_train_epochs = ta.get("num_train_epochs")

    return TrainingArguments(
        output_dir=str(cfg.output_dir),
        max_steps=int(ta.max_steps) if num_train_epochs is None else -1,
        num_train_epochs=float(num_train_epochs) if num_train_epochs is not None else 3.0,
        per_device_train_batch_size=int(cfg.dataset.train.batch_size),
        per_device_eval_batch_size=int(cfg.dataset.val.batch_size),
        gradient_accumulation_steps=int(ta.gradient_accumulation_steps),
        learning_rate=float(ta.learning_rate),
        weight_decay=float(ta.weight_decay),
        max_grad_norm=float(ta.max_grad_norm),
        warmup_ratio=float(ta.warmup_ratio),
        lr_scheduler_type=str(ta.lr_scheduler_type),
        bf16=bool(ta.bf16),
        eval_steps=int(ta.eval_steps),
        save_strategy=str(ta.save_strategy),
        save_steps=int(ta.save_steps),
        save_total_limit=int(ta.save_total_limit),
        load_best_model_at_end=bool(ta.load_best_model_at_end),
        metric_for_best_model=str(ta.metric_for_best_model),
        greater_is_better=bool(ta.greater_is_better),
        logging_steps=int(ta.logging_steps),
        dataloader_num_workers=int(cfg.dataset.dataloader.num_workers),
        dataloader_pin_memory=bool(cfg.dataset.dataloader.pin_memory),
        dataloader_persistent_workers=bool(cfg.dataset.dataloader.persistent_workers),
        remove_unused_columns=False,
        report_to=list(ta.get("report_to", ["wandb"])),
        torch_compile=bool(ta.get("torch_compile", False)),
        **optional_kwargs,
    )


def build_callbacks(cfg, transcriber, val_dataset):
    """Build trainer callbacks from config.

    Each entry in cfg.train.callbacks is a dict with ``_target_`` and params.
    Special keys (model_unwrapped, decoder, val_dataset, gt_dir, fps, min_midi) are
    injected automatically — the config only needs callback-specific params.
    """
    callback_cfgs = cfg.train.get("callbacks", [])
    if not callback_cfgs:
        return []
    if not is_primary_process():
        return []

    # Shared resources for callbacks that need them
    decoder = hydra.utils.instantiate(
        cfg.eval.decoding, fps=float(cfg.dataset.fps),
    )
    shared = {
        "model_unwrapped": transcriber,
        "decoder": decoder,
        "val_dataset": val_dataset,
        "gt_dir": str(cfg.eval.gt_dir),
        "fps": float(cfg.dataset.fps),
        "min_midi": int(cfg.dataset.min_midi),
        "batch_size": int(cfg.dataset.val.batch_size),
    }

    callbacks = []
    for cb_cfg in callback_cfgs:
        target = cb_cfg.get("_target_")
        if target is None:
            raise ValueError("Each callback config must define '_target_'")

        cb_cls = hydra.utils.get_class(target)
        sig = inspect.signature(cb_cls.__init__)
        accepts_var_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        )

        if accepts_var_kwargs:
            injected = shared
        else:
            injected = {
                key: value
                for key, value in shared.items()
                if key in sig.parameters
            }

        cb = hydra.utils.instantiate(cb_cfg, **injected)
        callbacks.append(cb)

    return callbacks


def setup_wandb(cfg: DictConfig) -> None:
    """Initialize wandb if report_to includes 'wandb'."""
    if not is_primary_process():
        return
    if not wandb_enabled(cfg):
        return
    ensure_wandb_run(cfg)


def is_primary_process() -> bool:
    """Return True on the main process for single- or multi-process training."""
    return int(os.environ.get("RANK", "0")) == 0


def _normalize_visible_devices(raw_devices) -> str | None:
    if raw_devices is None:
        return None
    if isinstance(raw_devices, (list, tuple, ListConfig)):
        return ",".join(str(device) for device in raw_devices)
    return str(raw_devices)


def maybe_launch_distributed(cfg: DictConfig) -> bool:
    """Relaunch training under torch.distributed when requested by config."""
    launcher = cfg.train.get("launcher")
    if launcher is None:
        return False

    num_processes = int(launcher.get("num_processes", 1))
    if num_processes <= 1:
        return False

    if int(os.environ.get("WORLD_SIZE", "1")) > 1 or os.environ.get("LOCAL_RANK") is not None:
        return False

    if not torch.cuda.is_available():
        raise RuntimeError("Multi-GPU training was requested, but CUDA is not available.")

    visible_devices = _normalize_visible_devices(launcher.get("cuda_visible_devices"))
    if visible_devices is not None:
        n_visible = len([device for device in visible_devices.split(",") if device.strip()])
        if n_visible < num_processes:
            raise ValueError(
                "train.launcher.cuda_visible_devices must expose at least "
                f"{num_processes} GPU(s); got {n_visible}."
            )
    elif torch.cuda.device_count() < num_processes:
        raise ValueError(
            f"Requested {num_processes} GPU(s), but only {torch.cuda.device_count()} are visible."
        )

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_wandb_id(cfg)
    launch_cfg_path = output_dir / "distributed_train_config.yaml"
    OmegaConf.save(
        config=OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)),
        f=str(launch_cfg_path),
    )

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={num_processes}",
    ]

    master_port = launcher.get("master_port")
    if master_port is not None:
        command.append(f"--master_port={int(master_port)}")

    command.extend([
        str(Path(__file__).resolve()),
        "--config-path",
        str(launch_cfg_path.parent),
        "--config-name",
        launch_cfg_path.stem,
    ])

    env = os.environ.copy()
    if visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible_devices

    print(
        f"Launching distributed training with {num_processes} process(es)"
        + (f" on CUDA_VISIBLE_DEVICES={visible_devices}" if visible_devices else "")
    )
    subprocess.run(command, check=True, cwd=str(Path(__file__).resolve().parent), env=env)
    return True


def teardown_training(*objects: object) -> None:
    pending_exception = sys.exc_info()[0] is not None
    dist = torch.distributed

    def best_effort(action: Callable[[], None], label: str) -> None:
        try:
            action()
        except Exception as exc:
            print(f"  Skipping {label}: {exc}")

    if torch.cuda.is_available():
        best_effort(torch.cuda.synchronize, "CUDA synchronize during cleanup")

    if dist.is_available() and dist.is_initialized():
        if not pending_exception:
            best_effort(dist.barrier, "distributed barrier during cleanup")
        best_effort(dist.destroy_process_group, "destroy_process_group")

    finish_wandb_run()

    for obj in objects:
        del obj

    gc.collect()

    if torch.cuda.is_available():
        best_effort(torch.cuda.empty_cache, "CUDA empty_cache during cleanup")


# ─────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────

def resolve_resume_ckpt(cfg: DictConfig) -> str | None:
    """Resolve the checkpoint to resume training from.

    Resolution order:
      1. cfg.train.resume_ckpt (explicit path) — used as-is.
      2. Auto-detect last checkpoint in output_dir (if exists).
      3. None — training starts from scratch.
    """
    from transformers.trainer_utils import get_last_checkpoint

    explicit = cfg.train.get("resume_ckpt")
    if explicit:
        return str(explicit)

    output_dir = Path(cfg.output_dir)
    if output_dir.exists():
        last = get_last_checkpoint(str(output_dir))
        if last is not None:
            print(f"  Auto-detected resume checkpoint: {last}")
            return last

    return None


def _resolve_dataset_cls(cfg: DictConfig):
    """Select the dataset class based on config.

    Uses cfg.dataset._target_ if present; otherwise infers from model config.
    """
    target = cfg.dataset.get("_target_")
    if target:
        return hydra.utils.get_class(target)

    has_visual = "feature_extractor" in cfg.model
    has_audio = "audio_feature_extractor" in cfg.model

    if has_visual and has_audio:
        return AudioVisualDataset
    elif has_audio:
        return AudioDataset
    else:
        return VPTDataset


def train(cfg: DictConfig) -> None:
    """Run the full training pipeline (callable from run.py)."""
    if maybe_launch_distributed(cfg):
        return

    ensure_wandb_id(cfg)

    # ── Data ────────────────────────────────────────────────────────────
    dataset_cls = _resolve_dataset_cls(cfg)
    train_dataset = dataset_cls(cfg, split_key="train")
    val_dataset = dataset_cls(cfg, split_key="val")

    # ── Wandb ───────────────────────────────────────────────────────────
    setup_wandb(cfg)
    collator = VPTCollator()

    # ── Model + Loss ────────────────────────────────────────────────────
    transcriber, _, model = build_model(cfg)

    # ── Training args ───────────────────────────────────────────────────
    training_args = build_training_args(cfg)

    # ── Callbacks (from config) ─────────────────────────────────────────
    callbacks = build_callbacks(cfg, transcriber, val_dataset)

    # ── Trainer ─────────────────────────────────────────────────────────
    trainer = VPTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        callbacks=callbacks,
    )

    resume_from = resolve_resume_ckpt(cfg)
    try:
        trainer.train(resume_from_checkpoint=resume_from)
    finally:
        teardown_training(trainer, model, transcriber, val_dataset, train_dataset)


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
