#!/usr/bin/env python3
"""
Create all demographics datasets (age, height, weight) for datasets that have demographics info.
"""
import os

import pandas as pd
import numpy as np
import shutil
from pathlib import Path

# Base data path: same prepped-data root that datasets/prep_all.py writes to.
BASE_DATA_PATH = Path("./datasets/fm_movement_data/processed_data/")

# Datasets with demographics information and which demographic types they support.
# Keys are glob patterns matched against the prepared-data directories that
# prep_all.py produces. prep_all.py emits per-position variants (pamap2_wrist,
# pamap2_chest, ...) and never a bare base directory, so each pattern below is
# expanded to every matching variant and a demographics dataset is built per
# variant (e.g. pamap2_wrist_demographics_age). Demographic labels are
# subject-level, but the signal differs per sensor position, so one dataset per
# position is the correct granularity.
DEMOGRAPHICS_AVAILABLE = {
    'pamap2_*': ['age', 'weight'],
    'wesad_*': ['age', 'height', 'weight'],
    'sisfall_*': ['age'],
    'uschad_*': ['age', 'height', 'weight'],
}


def create_demographics_dataset(base_path, output_path, demographic_type):
    """
    Create a demographics dataset from a base dataset.

    Args:
        base_path: Path to base dataset (e.g., 'wesad')
        output_path: Path to output dataset (e.g., 'wesad_demographics_age')
        demographic_type: One of 'age', 'height', or 'weight'
    """
    base_path = Path(base_path)
    output_path = Path(output_path)

    print(f"\n{'='*80}")
    print(f"Creating {demographic_type} dataset")
    print(f"From: {base_path}")
    print(f"To: {output_path}")
    print(f"{'='*80}")

    # Check if base dataset exists
    if not base_path.exists():
        print(f"  ❌ Base dataset not found at {base_path}")
        return False

    # Check if output already exists
    if output_path.exists():
        print(f"  ⚠️  Output path already exists: {output_path}")
        print(f"  Removing existing directory...")
        shutil.rmtree(output_path)

    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)

    # Load the dataframe
    df_path = base_path / "df_memmap.pkl"
    if not df_path.exists():
        print(f"  ❌ df_memmap.pkl not found at {df_path}")
        return False

    print(f"  Loading dataframe from {df_path}...")
    df = pd.read_pickle(df_path)
    print(f"  Loaded {len(df)} samples")

    # Determine the label column and create the label
    label_col = None

    if demographic_type == 'age':
        # Try different column names
        if 'age_label' in df.columns:
            label_col = 'age_label'
        elif 'subject_age' in df.columns:
            label_col = 'subject_age'
            df['age_label'] = df['subject_age'].astype(float)
        else:
            print(f"  ❌ No age column found. Available columns: {df.columns.tolist()}")
            return False

    elif demographic_type == 'height':
        if 'height_label' in df.columns:
            label_col = 'height_label'
        elif 'subject_height' in df.columns:
            label_col = 'subject_height'
            df['height_label'] = df['subject_height'].astype(float)
        else:
            print(f"  ❌ No height column found. Available columns: {df.columns.tolist()}")
            return False

    elif demographic_type == 'weight':
        if 'weight_label' in df.columns:
            label_col = 'weight_label'
        elif 'subject_weight' in df.columns:
            label_col = 'subject_weight'
            df['weight_label'] = df['subject_weight'].astype(float)
        else:
            print(f"  ❌ No weight column found. Available columns: {df.columns.tolist()}")
            return False

    else:
        print(f"  ❌ Unknown demographic type: {demographic_type}")
        return False

    # Update the label column to point to the demographic label
    print(f"  Using label column: {label_col}")
    print(f"  Label statistics before cleaning:")
    print(df[label_col].describe())

    # Store original label and update to demographic label
    if 'original_activity_label' not in df.columns:
        df['original_activity_label'] = df['label'].copy()
    df['label'] = df[label_col].copy()

    df['label'] = df['label'].astype(float)

    # Remove any NaN values
    if df['label'].isna().any():
        n_nan = df['label'].isna().sum()
        print(f"  ⚠️  Found {n_nan} NaN values in labels, removing...")
        df = df[~df['label'].isna()].copy()

    if 'strat_fold' in df.columns and ('split' not in df.columns or df['split'].isna().any()):
        print(f"  Adding/updating split column...")
        max_fold = df['strat_fold'].max()
        n_folds = max_fold + 1

        df['split'] = 'unknown'

        # Use same logic as base datasets: 7:1:2 for 10 folds, adaptive for others
        if n_folds == 10:
            # 7:1:2 split
            df.loc[df['strat_fold'].isin([0, 1, 2, 3, 4, 5, 6]), 'split'] = 'train'
            df.loc[df['strat_fold'] == 7, 'split'] = 'val'
            df.loc[df['strat_fold'].isin([8, 9]), 'split'] = 'test'
            print(f"    Using 7:1:2 split (folds 0-6=train, 7=val, 8-9=test)")
        elif n_folds < 4:
            # LOSO with few subjects
            df.loc[df['strat_fold'] < max_fold, 'split'] = 'train'
            df.loc[df['strat_fold'] == max_fold - 1, 'split'] = 'val'
            df.loc[df['strat_fold'] == max_fold, 'split'] = 'test'
            print(f"    Using LOSO-style split: {n_folds} folds")
        else:
            # Standard split for other fold counts
            df.loc[df['strat_fold'] < max_fold - 2, 'split'] = 'train'
            df.loc[df['strat_fold'] == max_fold - 2, 'split'] = 'val'
            df.loc[df['strat_fold'] >= max_fold - 1, 'split'] = 'test'
            print(f"    Using adaptive split for {n_folds} folds")

        print(f"  Split distribution: {df['split'].value_counts().to_dict()}")

    print(f"  Final dataset size: {len(df)} samples")
    print(f"  Final label statistics:")
    print(df['label'].describe())

    # Save the modified dataframe
    output_df_path = output_path / "df_memmap.pkl"
    print(f"  Saving dataframe to {output_df_path}...")
    df.to_pickle(output_df_path)

    # Copy the memmap file(s)
    memmap_file = base_path / "memmap.npy"
    if memmap_file.exists():
        print(f"  Copying memmap file...")
        shutil.copy(memmap_file, output_path / "memmap.npy")

    # Copy memmap_meta if it exists
    memmap_meta_file = base_path / "memmap_meta.npz"
    if memmap_meta_file.exists():
        print(f"  Copying memmap metadata...")
        shutil.copy(memmap_meta_file, output_path / "memmap_meta.npz")

    # Copy mean and std files
    for filename in ['mean.npy', 'std.npy']:
        src_file = base_path / filename
        if src_file.exists():
            print(f"  Copying {filename}...")
            shutil.copy(src_file, output_path / filename)

    print(f"  ✅ Successfully created {output_path.name}")
    return True


def main():
    """Create all demographics datasets for datasets that have demographics info."""
    import argparse

    parser = argparse.ArgumentParser(description="Create demographics datasets from base datasets")
    parser.add_argument("--only", type=str, default=None,
                        help="Only create datasets whose variant name starts with this "
                             "prefix (e.g., 'uschad' matches uschad_front_right_hip; "
                             "'pamap2_wrist' matches just that variant)")
    args = parser.parse_args()

    print("="*80)
    print("CREATING ALL DEMOGRAPHICS DATASETS")
    print("="*80)
    print(f"Base path: {BASE_DATA_PATH}")
    if args.only:
        print(f"Filter: only '{args.only}'")
    print("="*80)

    # Build list of datasets to create
    datasets_to_create = []

    for pattern, demo_types in DEMOGRAPHICS_AVAILABLE.items():
        # Expand the glob pattern (e.g. 'pamap2_*') into the concrete prepared
        # position variants that prep_all.py wrote. Exclude any previously
        # generated demographics outputs so re-runs stay idempotent, and require
        # a df_memmap.pkl so we only pick up fully prepared directories.
        variants = sorted(
            p.name for p in BASE_DATA_PATH.glob(pattern)
            if p.is_dir()
            and "_demographics_" not in p.name
            and (p / "df_memmap.pkl").exists()
        )

        if not variants:
            print(f"\n⚠️  No prepared datasets match pattern: {pattern}")
            continue

        for variant in variants:
            if args.only and not variant.startswith(args.only):
                continue
            for demo_type in demo_types:
                output_name = f"{variant}_demographics_{demo_type}"
                datasets_to_create.append((variant, demo_type, output_name))

    if not datasets_to_create:
        print("\n❌ No base datasets found!")
        return 1

    print(f"\nDatasets to create: {len(datasets_to_create)}")
    for base_dataset, demo_type, output_name in datasets_to_create:
        print(f"  - {output_name}")
    print()

    # Create datasets
    results = []
    for base_dataset, demographic_type, output_name in datasets_to_create:
        base_path = BASE_DATA_PATH / base_dataset
        output_path = BASE_DATA_PATH / output_name

        success = create_demographics_dataset(base_path, output_path, demographic_type)
        results.append((output_name, success))

    # Print summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")

    successful = sum(1 for _, success in results if success)
    failed = sum(1 for _, success in results if not success)

    print(f"\nSuccessfully created {successful}/{len(results)} datasets:\n")

    for output_name, success in results:
        status = "✅" if success else "❌"
        print(f"  {status} {output_name}")

    print(f"\n{'='*80}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
