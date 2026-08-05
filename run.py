"""
run.py — Single entry point for the full V2N pipeline.

Hydra composes the config, then stages listed in cfg.stages are executed
in pipeline order.

Usage:
    python run.py --config-path configs/oofv_1s
"""

from pathlib import Path

import hydra
from omegaconf import DictConfig, ListConfig

from utils.wandb_run import ensure_wandb_id, log_test_summary


STAGE_ORDER = ("download", "preprocess", "train", "predict", "midi_eval")


def resolve_stages(cfg: DictConfig) -> list[str]:
    """Normalize configured stages into ordered pipeline stage names.

    Preferred config shape:
        stages: [train, predict, midi_eval]

    Legacy dict-based stage toggles are still accepted so older configs do not
    break immediately.
    """
    raw_stages = cfg.get("stages", [])

    if isinstance(raw_stages, (list, tuple, ListConfig)):
        requested = [str(stage) for stage in raw_stages]
    elif isinstance(raw_stages, DictConfig):
        requested = [stage for stage in STAGE_ORDER if bool(raw_stages.get(stage, False))]
    else:
        raise TypeError(
            "cfg.stages must be a list of stage names or a legacy stage-toggle mapping"
        )

    unknown = sorted(set(requested) - set(STAGE_ORDER))
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}. Valid stages: {list(STAGE_ORDER)}")

    requested_set = set(requested)
    return [stage for stage in STAGE_ORDER if stage in requested_set]


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig) -> None:
    stages = resolve_stages(cfg)
    stage_set = set(stages)

    if "download" in stage_set:
        print("=== [1/5] Download ===")
        from data.download import download
        download(cfg.data_dir)

    if "preprocess" in stage_set:
        print("=== [2/5] Preprocess Video → HDF5 ===")
        from data.preprocess_video import preprocess_video
        preprocess_video(cfg.preprocess.video, cfg.data_dir)

    if "train" in stage_set:
        print("=== [3/5] Train ===")
        from train import train
        ensure_wandb_id(cfg)
        train(cfg)

    if "predict" in stage_set:
        print("=== [4/5] Predict ===")
        from predict import predict
        predict(cfg)

    if "midi_eval" in stage_set:
        print("=== [5/5] MIDI Evaluate ===")
        from midi_eval import run_eval

        eval_cfg = cfg.eval
        result = run_eval(
            pred_dir=Path(eval_cfg.pred_dir),
            gt_dir=Path(eval_cfg.gt_dir),
            onset_tolerance=float(eval_cfg.onset_tolerance),
            offset_ratio=float(eval_cfg.offset_ratio),
            offset_min_tolerance=float(eval_cfg.offset_min_tolerance),
            velocity_tolerance=float(eval_cfg.velocity_tolerance),
            fps=float(eval_cfg.get("fps", 60.0)),
            offset_mode=str(eval_cfg.get("offset_mode", "key_press")),
            output_path=Path(eval_cfg.midi_eval_output),
            coverage_manifest_path=(
                Path(eval_cfg.coverage_manifest)
                if eval_cfg.get("coverage_manifest")
                else None
            ),
        )

        # Log test metrics to wandb, reattaching to the shared run if needed.
        summary = result.get("summary", {})
        if log_test_summary(cfg, summary):
            print("  Logged to wandb (test/...)")

    print("=== Done ===")


if __name__ == "__main__":
    main()
