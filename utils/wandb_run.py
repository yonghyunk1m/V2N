from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf, open_dict


def wandb_enabled(cfg: DictConfig) -> bool:
    report_to = list(cfg.train.trainer.get("report_to", ["wandb"]))
    return "wandb" in report_to


def ensure_wandb_id(cfg: DictConfig) -> str | None:
    if not wandb_enabled(cfg):
        return None

    if cfg.get("wandb") is None:
        with open_dict(cfg):
            cfg.wandb = OmegaConf.create({})

    wandb_id = cfg.wandb.get("id") or os.environ.get("WANDB_RUN_ID")

    if not wandb_id:
        latest_link = Path(str(cfg.output_dir)) / "wandb" / "latest-run"
        if latest_link.is_symlink() or latest_link.exists():
            run_dir_name = latest_link.resolve().name
            parts = run_dir_name.split("-")
            if len(parts) >= 3:
                wandb_id = parts[-1]

    if not wandb_id:
        wandb_id = uuid.uuid4().hex[:8]

    with open_dict(cfg):
        cfg.wandb.id = str(wandb_id)

    os.environ.setdefault("WANDB_RUN_ID", str(wandb_id))
    os.environ.setdefault("WANDB_RESUME", "allow")
    return str(wandb_id)


def ensure_wandb_run(cfg: DictConfig):
    if not wandb_enabled(cfg):
        return None

    import wandb

    if wandb.run is not None:
        return wandb.run

    wandb_id = ensure_wandb_id(cfg)
    wandb_cfg = cfg.get("wandb", {})

    output_dir = Path(str(cfg.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    project = str(wandb_cfg.get("project", "v2n"))
    name = str(wandb_cfg.get("name", cfg.name))
    config_dict = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))

    wandb.login()
    return wandb.init(
        project=project,
        name=name,
        config=config_dict,
        dir=str(output_dir),
        id=wandb_id,
        resume="allow",
    )


def finish_wandb_run() -> None:
    try:
        import wandb
    except ImportError:
        return

    if wandb.run is not None:
        wandb.finish()


def log_test_summary(cfg: DictConfig, summary: dict[str, Any]) -> bool:
    if not summary or not wandb_enabled(cfg):
        return False

    try:
        import wandb
    except ImportError:
        return False

    ensure_wandb_id(cfg)
    ensure_wandb_run(cfg)
    if wandb.run is None:
        return False

    wandb.log({f"test/{k}": v["mean"] for k, v in summary.items()})
    wandb.finish()
    return True
