"""
data/download.py — Download dataset via huggingface_hub.

Standalone:
    python data/download.py --dataset-root /path/to/dataset
"""

import argparse

from huggingface_hub import snapshot_download


def download(data_dir: str):
    """Download PianoVAM dataset to data_dir."""
    snapshot_download(
        repo_id="PianoVAM/PianoVAM_v1",
        repo_type="dataset",
        local_dir=data_dir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download PianoVAM dataset")
    parser.add_argument("--dataset-root", required=True, help="Download destination")
    args = parser.parse_args()
    download(args.dataset_root)
