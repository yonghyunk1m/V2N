#!/usr/bin/env python3
"""Create TSV directories with sync-corrected TRAIN + original TEST.

Test files always use original (uncorrected) labels for fair evaluation.
Train files use sync-corrected labels where available.

Usage:
    python create_synccorrected_train.py --target ./data
"""
import argparse
import os
from pathlib import Path

import h5py


def get_split_files(hdf5_path: str) -> set[str]:
    """Get record_time keys from an HDF5 file."""
    with h5py.File(hdf5_path, "r") as f:
        return set(f.keys())


def create_merged_tsv_dir(
    output_dir: Path,
    original_dir: Path,
    corrected_dir: Path,
    test_keys: set[str],
):
    """Create merged TSV directory: corrected for train, original for test."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Clear existing symlinks
    for f in output_dir.iterdir():
        if f.is_symlink():
            f.unlink()

    original_files = sorted(original_dir.glob("*.tsv"))
    n_train_corrected = 0
    n_test_original = 0

    for orig_tsv in original_files:
        stem = orig_tsv.stem
        corrected_tsv = corrected_dir / orig_tsv.name

        # Check if this file is in any test split
        is_test = stem in test_keys

        if is_test:
            # Test: always use original
            os.symlink(orig_tsv, output_dir / orig_tsv.name)
            n_test_original += 1
        elif corrected_tsv.exists():
            # Train: use corrected if available
            os.symlink(corrected_tsv, output_dir / orig_tsv.name)
            n_train_corrected += 1
        else:
            # Train but no corrected version: use original
            os.symlink(orig_tsv, output_dir / orig_tsv.name)

    return n_train_corrected, n_test_original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="./data", help="Data root directory")
    args = parser.parse_args()

    target = Path(args.target)

    # Get test file keys from HDF5
    r3s_test_keys = get_split_files(target / "R3combined/test/r3.hdf5")
    r3x_test_keys = get_split_files(target / "R3combined/r3x_test/r3.hdf5")

    print(f"R3s test files: {len(r3s_test_keys)}")
    print(f"R3x test files: {len(r3x_test_keys)}")

    # R3s: create merged directory
    r3_orig = Path(target / "R3/TSV").resolve()
    r3_corr = Path(target / "R3/TSV_corrected").resolve()
    r3_merged = target / "R3/TSV_synccorrected_train"

    n_corr, n_test = create_merged_tsv_dir(r3_merged, r3_orig, r3_corr, r3s_test_keys)
    print(f"\nR3s merged: {n_corr} train (corrected), {n_test} test (original)")

    # R3x: create merged directory
    r3x_orig = Path(target / "R3x/TSV").resolve()
    r3x_corr = Path(target / "R3x/TSV_corrected").resolve()
    r3x_merged = target / "R3x/TSV_synccorrected_train"

    n_corr, n_test = create_merged_tsv_dir(r3x_merged, r3x_orig, r3x_corr, r3x_test_keys)
    print(f"R3x merged: {n_corr} train (corrected), {n_test} test (original)")

    # Update active TSV symlinks
    tsv_r3 = target / "R3/TSV"
    tsv_r3x = target / "R3x/TSV"

    if tsv_r3.is_symlink():
        tsv_r3.unlink()
    os.symlink(r3_merged.resolve(), tsv_r3)

    if tsv_r3x.is_symlink():
        tsv_r3x.unlink()
    os.symlink(r3x_merged.resolve(), tsv_r3x)

    print(f"\nActive TSV directories updated:")
    print(f"  {tsv_r3} -> {r3_merged}")
    print(f"  {tsv_r3x} -> {r3x_merged}")
    print(f"\nTest files always use ORIGINAL labels. Train files use CORRECTED where available.")
    print(f"To revert: bash setup_r3_data.sh {target}")


if __name__ == "__main__":
    main()
