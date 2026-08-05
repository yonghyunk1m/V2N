#!/usr/bin/env python3
"""Merge R3s + R3x Zenodo data into combined directories for PPAN training.

Creates:
    R3_zenodo/processed_r3combined/train/r3s_processed.hdf5  (R3s + R3x train)
    R3_zenodo/processed_r3combined/test/r3s_processed.hdf5   (R3s + R3x test)
    + per-video .midi and _video_details.txt files (symlinks)

PPAN trains on combined train (714 videos), evaluates on combined test (181 videos).
"""
import argparse
from pathlib import Path
import h5py
import os
import shutil


def merge_hdf5(input_files, output_file):
    """Merge multiple HDF5 files into one."""
    print(f"  Merging {len(input_files)} files -> {output_file}")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_file, "w") as out:
        total = 0
        for in_path in input_files:
            with h5py.File(in_path, "r") as f:
                for key in f.keys():
                    f.copy(key, out)
                    total += 1
        print(f"  Total videos: {total}")


def link_metadata(input_dirs, output_dir):
    """Symlink .midi and _video_details.txt files from input dirs to output dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for in_dir in input_dirs:
        for f in in_dir.iterdir():
            if f.suffix in (".midi",) or f.name.endswith("_video_details.txt"):
                target = output_dir / f.name
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(f.resolve(), target)
                count += 1
    print(f"  Linked {count} metadata files")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zenodo-dir",
                        default="./data/R3_zenodo",
                        help="Root of extracted Zenodo R3 data")
    args = parser.parse_args()

    root = Path(args.zenodo_dir)
    out = root / "processed_r3combined"

    print("=== Merging R3s + R3x train ===")
    merge_hdf5(
        [root / "processed_r3s/train/r3s_processed.hdf5",
         root / "processed_r3x/train/r3s_processed.hdf5"],
        out / "train/r3s_processed.hdf5"
    )
    link_metadata(
        [root / "processed_r3s/train", root / "processed_r3x/train"],
        out / "train"
    )

    print("\n=== Merging R3s + R3x test ===")
    merge_hdf5(
        [root / "processed_r3s/test/r3s_processed.hdf5",
         root / "processed_r3x/test/r3s_processed.hdf5"],
        out / "test/r3s_processed.hdf5"
    )
    link_metadata(
        [root / "processed_r3s/test", root / "processed_r3x/test"],
        out / "test"
    )

    print(f"\nDone. Combined data at: {out}")
    print("Train PPAN on this with: --dataset-dir {out}")


if __name__ == "__main__":
    main()
