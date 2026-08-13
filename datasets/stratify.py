#!/usr/bin/env python3
"""
Stratification utilities for subject-wise cross-validation.

Based on Sechidis 2011 algorithm for multi-label stratification.
Adapted from https://vict0rs.ch/2018/05/24/sample-multilabel-dataset/

This ensures proper label distribution across folds while respecting subject boundaries.
"""
import numpy as np
from tqdm.auto import tqdm

__all__ = ['stratify', 'stratified_subsets']


def stratified_subsets(df, col_label, subset_ratios, col_group=None, label_multi_hot=False, random_seed=0):
    """
    Partition df into n subsets keeping label distribution intact while respecting group assignments.

    Args:
        df: DataFrame with samples
        col_label: Column name containing labels
        subset_ratios: List of ratios for each subset (must sum to 1.0)
        col_group: Column name for group/subject IDs (for subject-wise splitting)
        label_multi_hot: If True, labels are multi-hot encoded
        random_seed: Random seed for reproducibility

    Returns:
        List of subset assignments for each row (0, 1, 2, ...)
    """
    # Trivial cases
    if len(subset_ratios) == 2 and subset_ratios[1] == 1.0:
        return np.ones(len(df), dtype=np.int8)
    elif len(subset_ratios) == 2 and subset_ratios[1] == 0.0:
        return np.zeros(len(df), dtype=np.int8)

    multi_label = isinstance(df.iloc[0][col_label], list) or isinstance(df.iloc[0][col_label], np.ndarray)

    # Find unique classes
    if not multi_label:
        classes = np.unique(df[col_label])
    else:
        if label_multi_hot:
            classes = range(len(df.iloc[0][col_label]))
            df[col_label + "_tmp"] = df[col_label].apply(lambda x: np.where(x)[0])
            col_label = col_label + "_tmp"
        else:
            classes = np.unique([item for sublist in list(df[col_label]) for item in sublist])

    if col_group is not None:  # Group-based stratification (e.g., by subject)
        df_group = df.groupby(col_group)[col_label].apply(lambda x: list(x)).to_frame()
        if multi_label:  # Turn into flat list
            df_group[col_label] = df_group[col_label].apply(lambda x: [item for sublist in x for item in sublist])
        df_group["samples_per_group"] = df_group[col_label].apply(lambda x: len(x))

        group_ids = stratify(
            list(df_group[col_label]),
            classes,
            subset_ratios,
            list(df_group["samples_per_group"]),
            random_seed=random_seed
        )

        # int32 so we don't overflow when n_subjects > 127 (e.g. Capture-24).
        group_ids_lst = np.zeros(len(df_group), dtype=np.int32)
        ktoi = {k: i for i, k in enumerate(df_group.index.values)}
        for i in range(len(group_ids) - 1):
            for group_idx in group_ids[i + 1]:
                group_ids_lst[group_idx] = i + 1

        return list(df[col_group].apply(lambda x: group_ids_lst[ktoi[x]]))
    else:
        ids_subsets = stratify(
            list(df[col_label]) if multi_label else list(df[col_label].apply(lambda x: [x])),
            classes,
            subset_ratios
        )
        ids_lst = np.zeros(len(df), dtype=np.int8)
        for i in range(len(ids_subsets) - 1):
            for idx in ids_subsets[i + 1]:
                ids_lst[idx] = i + 1
        return ids_lst


def stratify(data, classes, ratios, samples_per_group=None, random_seed=0, verbose=False):
    """
    Stratifying procedure based on Sechidis 2011.

    Args:
        data: List of lists - labels for each sample/group (possibly containing duplicates)
        classes: List of possible class labels
        ratios: List summing to 1.0 specifying split ratios
        samples_per_group: List with number of samples per group
        random_seed: Random seed for reproducibility
        verbose: Whether to print progress

    Returns:
        List of lists containing indices for each subset
    """
    np.random.seed(random_seed)

    if samples_per_group is None:
        samples_per_group = np.ones(len(data), dtype=np.int32)

    # Total number of samples
    size = np.sum(samples_per_group)

    # Organize data per label: for each label, list of group indices that have this label
    per_label_data = {c: [] for c in classes}
    for i, d in enumerate(data):
        for l in d:
            per_label_data[l].append(i)

    # Target sizes for each subset
    subset_sizes = [r * size for r in ratios]
    per_label_subset_sizes = {c: [r * len(per_label_data[c]) for r in ratios] for c in classes}

    # Initialize empty subsets
    stratified_data_ids = [set() for _ in range(len(ratios))]

    # Iteratively assign groups to subsets
    iterator = tqdm(list(range(len(classes)))) if verbose else range(len(classes))

    for _ in iterator:
        if size == 0:
            break

        # Compute label frequencies
        lengths = {l: len(label_data) for l, label_data in per_label_data.items()}

        try:
            # Find label with smallest number of remaining groups
            label = min({k: v for k, v in lengths.items() if v > 0}, key=lengths.get)
        except ValueError:
            # No more labeled samples
            break

        # Get groups with this label, sorted by count (descending)
        unique_samples, unique_counts = np.unique(per_label_data[label], return_counts=True)
        idxs_sorted = np.argsort(unique_counts, kind='stable')[::-1]
        unique_samples = unique_samples[idxs_sorted]
        unique_counts = unique_counts[idxs_sorted]

        # Assign each group to the subset most in need
        for current_id, current_count in zip(unique_samples, unique_counts):
            subset_sizes_for_label = per_label_subset_sizes[label]

            # Find subset(s) in greatest need of this label
            largest_subsets = np.argwhere(
                subset_sizes_for_label == np.amax(subset_sizes_for_label)
            ).flatten()

            if len(largest_subsets) == 1:
                subset = largest_subsets[0]
            else:
                # Break ties by choosing subset in greatest need overall
                largest_subsets2 = np.argwhere(
                    np.array(subset_sizes)[largest_subsets] == np.amax(np.array(subset_sizes)[largest_subsets])
                ).flatten()
                subset = largest_subsets[np.random.choice(largest_subsets2)]

            # Assign group to selected subset
            stratified_data_ids[subset].add(current_id)

            # Update counts
            size -= samples_per_group[current_id]
            subset_sizes[subset] -= samples_per_group[current_id]

            for l in data[current_id]:
                per_label_subset_sizes[l][subset] -= 1

            # Remove group from all label lists
            for x in per_label_data.keys():
                per_label_data[x] = [y for y in per_label_data[x] if y != current_id]

    # Convert sets to sorted lists
    stratified_data_ids = [sorted(list(strat)) for strat in stratified_data_ids]

    return stratified_data_ids
