"""
Utility functions for dataset preparation.

This module contains helper functions for:
- Demographics dataset preparation (age, gender, height, weight)
- Stratified fold creation based on demographic variables
- Dataset loader factory function
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Dict, Any
import pickle
import shutil

# Import all dataset loaders
from .har70plus import HAR70PlusDataLoader
from .harth import HARTHDataLoader
from .dualsleep import DualSleepDataLoader
from .kfall import KFallDataLoader
from .pamap2 import PAMAP2DataLoader
from .uschad import USCHADDataLoader
from .wesad import WESADDataLoader
from .sisfall import SisfallDataLoader
from .realworld import RealworldDataLoader
from .wisdm2019 import WISDM2019DataLoader
from .base import UnifiedMemmapDataLoader


# Demographics dataset preparation functions
def add_demographic_stratified_folds(df, task_name, dataset_name):
    """
    Add subject-based stratified folds based on the demographic variable being predicted.

    For gender: Stratify by gender (if enough subjects per class)
    For age/weight: Stratify by binned values (quartiles)

    All samples from the same subject go in the same fold to avoid data leakage.
    """
    from sklearn.model_selection import StratifiedKFold, KFold

    print(f"\n=== Creating demographic-aware folds for {task_name} ===")

    if 'subject_id' not in df.columns:
        raise ValueError("subject_id column required for stratification")

    # Get unique subjects
    unique_subjects = df['subject_id'].unique()
    n_subjects = len(unique_subjects)
    print(f"Total subjects: {n_subjects}")

    # Determine stratification variable per subject
    if task_name == "gender":
        if 'subject_sex' not in df.columns and 'gender_label' not in df.columns:
            raise ValueError(f"Gender information not available for {dataset_name}")

        # Get gender per subject
        gender_col = 'subject_sex' if 'subject_sex' in df.columns else 'gender_label'
        subject_gender = df.groupby('subject_id')[gender_col].first()

        # Check if stratification is possible
        gender_counts = subject_gender.value_counts()
        print(f"Gender distribution: {gender_counts.to_dict()}")

        min_class_count = gender_counts.min()
        n_splits = min(10, n_subjects)

        # If minority class has fewer subjects than n_splits, reduce n_splits
        if min_class_count < n_splits:
            n_splits = max(2, min_class_count)
            print(f"WARNING: Minority class has only {min_class_count} subjects. Reducing to {n_splits} folds.")

        if min_class_count < 2:
            print(f"WARNING: Cannot stratify by gender (minority class has <2 subjects). Using regular subject-based K-Fold.")
            # Fall back to regular KFold
            kf = KFold(n_splits=max(2, min(5, n_subjects)), shuffle=True, random_state=42)
            df['strat_fold'] = -1

            for fold, (train_idx, val_idx) in enumerate(kf.split(unique_subjects)):
                fold_subjects = unique_subjects[val_idx]
                df.loc[df['subject_id'].isin(fold_subjects), 'strat_fold'] = fold
        else:
            # Stratify by gender
            # Map to numeric if needed
            if subject_gender.dtype == 'object':
                gender_numeric = subject_gender.map({'Male': 0, 'Female': 1, 'male': 0, 'female': 1}).values
            else:
                gender_numeric = subject_gender.values

            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            df['strat_fold'] = -1

            for fold, (train_idx, val_idx) in enumerate(skf.split(unique_subjects, gender_numeric)):
                fold_subjects = unique_subjects[val_idx]
                df.loc[df['subject_id'].isin(fold_subjects), 'strat_fold'] = fold

    elif task_name in ["age", "weight", "height"]:
        # Bin age/weight/height into quartiles for stratification
        demo_col_map = {'age': 'subject_age', 'weight': 'subject_weight', 'height': 'subject_height'}
        demo_col = demo_col_map.get(task_name)

        if demo_col not in df.columns:
            raise ValueError(f"{demo_col} column not found")

        # Get demographic value per subject
        subject_demo = df.groupby('subject_id')[demo_col].first()
        print(f"{task_name.capitalize()} distribution: min={subject_demo.min():.1f}, max={subject_demo.max():.1f}, mean={subject_demo.mean():.1f}")

        # Bin into quartiles (or fewer bins if not enough subjects)
        n_bins = min(4, n_subjects // 2)
        bins = pd.qcut(subject_demo, q=n_bins, labels=False, duplicates='drop')

        print(f"Binned into {bins.nunique()} bins: {bins.value_counts().sort_index().to_dict()}")

        # Check if we can stratify
        min_bin_count = bins.value_counts().min()
        n_splits = min(10, n_subjects)

        if min_bin_count < 2:
            print(f"WARNING: Cannot stratify by {task_name} bins (smallest bin has <2 subjects). Using regular subject-based K-Fold.")
            kf = KFold(n_splits=max(2, min(5, n_subjects)), shuffle=True, random_state=42)
            df['strat_fold'] = -1

            for fold, (train_idx, val_idx) in enumerate(kf.split(unique_subjects)):
                fold_subjects = unique_subjects[val_idx]
                df.loc[df['subject_id'].isin(fold_subjects), 'strat_fold'] = fold
        else:
            # Stratify by bins
            if min_bin_count < n_splits:
                n_splits = max(2, min_bin_count)
                print(f"Reducing to {n_splits} folds due to small bin sizes.")

            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            df['strat_fold'] = -1

            for fold, (train_idx, val_idx) in enumerate(skf.split(unique_subjects, bins.values)):
                fold_subjects = unique_subjects[val_idx]
                df.loc[df['subject_id'].isin(fold_subjects), 'strat_fold'] = fold

    # Verify fold assignment
    fold_counts = df['strat_fold'].value_counts().sort_index()
    print(f"Fold distribution (samples per fold): {fold_counts.to_dict()}")

    # Print subject distribution per fold
    subject_fold_dist = df.groupby('strat_fold')['subject_id'].nunique()
    print(f"Subjects per fold: {subject_fold_dist.to_dict()}")

    # For gender and age/weight, show distribution per fold
    if task_name == "gender" and 'subject_sex' in df.columns:
        print("\nGender distribution per fold:")
        for fold in sorted(df['strat_fold'].unique()):
            fold_subjects = df[df['strat_fold'] == fold]['subject_id'].unique()
            gender_dist = df[df['subject_id'].isin(fold_subjects)].groupby('subject_id')['subject_sex'].first().value_counts()
            print(f"  Fold {fold}: {gender_dist.to_dict()}")
    elif task_name in ["age", "weight", "height"]:
        print(f"\n{task_name.capitalize()} distribution per fold:")
        demo_col_map = {'age': 'subject_age', 'weight': 'subject_weight', 'height': 'subject_height'}
        demo_col = demo_col_map.get(task_name)
        for fold in sorted(df['strat_fold'].unique()):
            fold_subjects = df[df['strat_fold'] == fold]['subject_id'].unique()
            demo_vals = df[df['subject_id'].isin(fold_subjects)].groupby('subject_id')[demo_col].first()
            print(f"  Fold {fold}: mean={demo_vals.mean():.1f}, std={demo_vals.std():.1f}, min={demo_vals.min():.1f}, max={demo_vals.max():.1f}")

    return df


def prepare_demographics_dataset(dataset_name, data_path, task_name):
    """
    Prepare dataset with demographic labels.

    This creates a modified version of the dataset where the labels are replaced
    with demographic labels (age, gender, weight, or height).

    Args:
        dataset_name: Name of the dataset (e.g., "pamap2", "wesad", "sisfall", "realworld2016", "wisdm")
        data_path: Path to the dataset
        task_name: Demographics task ("age", "gender", "weight", or "height")

    Returns:
        Path to prepared dataset directory
    """
    from clinical_ts.data.time_series_dataset_utils import load_dataset
    import pickle
    import shutil

    print(f"\nPreparing {dataset_name} for {task_name} prediction...")

    # Check if already prepared
    output_dir = Path(data_path).parent / f"{dataset_name}_demographics_{task_name}"
    if output_dir.exists() and (output_dir / "df_memmap.pkl").exists():
        print(f"Using existing prepared dataset: {output_dir}")
        return str(output_dir)

    # Load original dataset
    df_mapped, lbl_itos, mean, std = load_dataset(Path(data_path))

    # Check if dataset already has demographics in segments (new datasets)
    if 'subject_age' in df_mapped.columns or 'subject_gender' in df_mapped.columns:
        print(f"Dataset {dataset_name} has demographics already embedded in segments.")

        # Standardize column names
        if 'subject_gender' in df_mapped.columns and 'subject_sex' not in df_mapped.columns:
            df_mapped['subject_sex'] = df_mapped['subject_gender']

        # Handle gender task
        if task_name == "gender":
            if 'subject_sex' not in df_mapped.columns and 'subject_gender' not in df_mapped.columns:
                raise ValueError(f"Dataset {dataset_name} does not have gender information available.")

            gender_col = 'subject_sex' if 'subject_sex' in df_mapped.columns else 'subject_gender'
            df_mapped['gender_label'] = df_mapped[gender_col].map({'Male': 0, 'Female': 1, 'M': 0, 'F': 1, 'male': 0, 'female': 1})
            df_mapped['label'] = df_mapped['gender_label'].values
            lbl_itos = {0: 'Male', 1: 'Female'}

        elif task_name == "age":
            if 'subject_age' not in df_mapped.columns:
                raise ValueError(f"Dataset {dataset_name} does not have age information available.")
            df_mapped['label'] = df_mapped['subject_age'].values.astype(float)
            lbl_itos = None

        elif task_name == "weight":
            if 'subject_weight' not in df_mapped.columns:
                raise ValueError(f"Dataset {dataset_name} does not have weight information available.")
            df_mapped['label'] = df_mapped['subject_weight'].values.astype(float)
            lbl_itos = None

        elif task_name == "height":
            if 'subject_height' not in df_mapped.columns:
                raise ValueError(f"Dataset {dataset_name} does not have height information available.")
            df_mapped['label'] = df_mapped['subject_height'].values.astype(float)
            lbl_itos = None

        # Print demographics statistics
        print(f"\nDemographics statistics for {dataset_name}:")
        if task_name == "gender":
            print(f"Gender distribution: {df_mapped[gender_col].value_counts().to_dict()}")
        else:
            demo_col_map = {'age': 'subject_age', 'weight': 'subject_weight', 'height': 'subject_height'}
            demo_col = demo_col_map.get(task_name)
            print(f"{task_name.capitalize()} range: {df_mapped[demo_col].min():.1f} - {df_mapped[demo_col].max():.1f}")
            print(f"{task_name.capitalize()} mean: {df_mapped[demo_col].mean():.1f}")

    elif dataset_name in ["pamap", "pamap2"]:
        # Legacy PAMAP2 handling (demographics not in segments)
        subject_demographics = {
            101: {'sex': 'Male', 'age': 27, 'height': 182, 'weight': 83},
            102: {'sex': 'Female', 'age': 25, 'height': 169, 'weight': 78},
            103: {'sex': 'Male', 'age': 31, 'height': 187, 'weight': 92},
            104: {'sex': 'Male', 'age': 24, 'height': 194, 'weight': 95},
            105: {'sex': 'Male', 'age': 26, 'height': 180, 'weight': 73},
            106: {'sex': 'Male', 'age': 26, 'height': 183, 'weight': 69},
            107: {'sex': 'Male', 'age': 23, 'height': 173, 'weight': 86},
            108: {'sex': 'Male', 'age': 32, 'height': 179, 'weight': 87},
            109: {'sex': 'Male', 'age': 31, 'height': 168, 'weight': 65},
        }

        # Extract subject IDs and add demographic labels
        demographic_data = []
        import re

        for idx, row in df_mapped.iterrows():
            subject_id = 101  # Default fallback

            # Try to extract subject ID from path/data columns
            possible_paths = []
            if 'data' in row:
                possible_paths.append(str(row['data']))
            if 'path' in row:
                possible_paths.append(str(row['path']))
            if 'filename' in row:
                possible_paths.append(str(row['filename']))

            # Try to extract subject ID from any available path
            for path_str in possible_paths:
                match = re.search(r'[Ss]ubject(\d+)|/(\d+)_|(\d+)\.', path_str)
                if match:
                    subject_id = int(match.group(1) or match.group(2) or match.group(3))
                    break

            # Fallback: infer from index patterns
            if subject_id == 101 and hasattr(row, 'name'):
                if idx < len(df_mapped) // 9:
                    subject_id = 101
                elif idx < 2 * len(df_mapped) // 9:
                    subject_id = 102
                elif idx < 3 * len(df_mapped) // 9:
                    subject_id = 103
                elif idx < 4 * len(df_mapped) // 9:
                    subject_id = 104
                elif idx < 5 * len(df_mapped) // 9:
                    subject_id = 105
                elif idx < 6 * len(df_mapped) // 9:
                    subject_id = 106
                elif idx < 7 * len(df_mapped) // 9:
                    subject_id = 107
                elif idx < 8 * len(df_mapped) // 9:
                    subject_id = 108
                else:
                    subject_id = 109

            # Get demographics for this subject
            if subject_id in subject_demographics:
                demo = subject_demographics[subject_id]
                demographic_data.append({
                    'subject_id': subject_id,
                    'subject_sex': demo['sex'],
                    'subject_age': demo['age'],
                    'subject_weight': demo['weight'],
                    'subject_height': demo['height'],
                    'gender_label': 0 if demo['sex'] == 'Male' else 1,
                    'age_label': float(demo['age']),
                    'weight_label': float(demo['weight']),
                    'height_label': float(demo['height'])
                })
            else:
                print(f"Warning: Subject ID {subject_id} not found, skipping sample")
                continue

        demographic_df = pd.DataFrame(demographic_data)

        # Trim df_mapped to match demographic_df length
        df_mapped = df_mapped.iloc[:len(demographic_df)].reset_index(drop=True)

        # Add demographic labels
        df_mapped['subject_id'] = demographic_df['subject_id'].values
        df_mapped['subject_sex'] = demographic_df['subject_sex'].values
        df_mapped['subject_age'] = demographic_df['subject_age'].values
        df_mapped['subject_weight'] = demographic_df['subject_weight'].values
        df_mapped['subject_height'] = demographic_df['subject_height'].values
        df_mapped['gender_label'] = demographic_df['gender_label'].values
        df_mapped['age_label'] = demographic_df['age_label'].values
        df_mapped['weight_label'] = demographic_df['weight_label'].values
        df_mapped['height_label'] = demographic_df['height_label'].values

        print(f"Gender distribution: {demographic_df['subject_sex'].value_counts()}")
        print(f"Age range: {demographic_df['subject_age'].min()} - {demographic_df['subject_age'].max()}")
        print(f"Age mean: {demographic_df['subject_age'].mean():.1f}")
        print(f"Weight range: {demographic_df['subject_weight'].min()} - {demographic_df['subject_weight'].max()} kg")
        print(f"Weight mean: {demographic_df['subject_weight'].mean():.1f} kg")

        # Replace original labels with demographic labels
        if task_name == "age":
            df_mapped['label'] = df_mapped['age_label'].values
            lbl_itos = None
        elif task_name == "gender":
            df_mapped['label'] = df_mapped['gender_label'].values
            lbl_itos = {0: 'Male', 1: 'Female'}
        elif task_name == "weight":
            df_mapped['label'] = df_mapped['weight_label'].values
            lbl_itos = None
        elif task_name == "height":
            df_mapped['label'] = df_mapped['height_label'].values
            lbl_itos = None

    else:
        raise ValueError(f"Dataset {dataset_name} is not supported for demographics prediction. "
                        f"Supported datasets: pamap2, wesad, sisfall, realworld2016, wisdm")

    # Add demographic-aware stratified folds
    df_mapped = add_demographic_stratified_folds(df_mapped, task_name, dataset_name)

    # Create output directory for demographics dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save modified dataset
    df_mapped.to_pickle(output_dir / "df_memmap.pkl")

    # Save label mapping if it exists
    if lbl_itos is not None:
        with open(output_dir / "lbl_itos.pkl", 'wb') as f:
            pickle.dump(lbl_itos, f)

    # Save mean/std
    if mean is not None:
        np.save(output_dir / "mean.npy", mean)
    if std is not None:
        np.save(output_dir / "std.npy", std)

    # Copy/symlink memmap file and all related metadata files
    src_dir = Path(data_path)

    # List of files to copy/symlink
    files_to_link = [
        "memmap.npy",
        "memmap_meta.npz",
    ]

    for filename in files_to_link:
        src_file = src_dir / filename
        dst_file = output_dir / filename

        if src_file.exists() and not dst_file.exists():
            try:
                shutil.copy2(src_file, dst_file)
                print(f"Copied: {filename}")
            except Exception as e:
                print(f"Warning: Could not copy {filename}: {e}")

    print(f"Prepared demographics dataset saved to: {output_dir}")
    return str(output_dir)


# Factory function
def create_dataloader(dataset_name: str, data_path: Union[str, Path], **kwargs) -> UnifiedMemmapDataLoader:
    """Factory function to create unified memmap data loaders."""
    loaders = {
        'har70plus': HAR70PlusDataLoader,
        'harth': HARTHDataLoader,
        'dualsleep': DualSleepDataLoader,
        'kfall': KFallDataLoader,
        'pamap2': PAMAP2DataLoader,
        'uschad': USCHADDataLoader,
        'wesad': WESADDataLoader,
        'sisfall': SisfallDataLoader,
        'realworld': RealworldDataLoader,
        'wisdm2019' : WISDM2019DataLoader
    }

    if dataset_name.lower() not in loaders:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(loaders.keys())}")

    loader_class = loaders[dataset_name.lower()]

