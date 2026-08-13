#!/usr/bin/env python3
"""
Comprehensive results analysis for foundation model benchmarking.

Adapted for the restructured FM-benchmarking pipeline with:
  - Per-position acc-only dataset variants (e.g., pamap2_chest, kfall_waist)
  - 10 datasets, 9 models, 3 evaluation modes
  - Position-aware prediction directory discovery

This script:
1. Discovers all experiment predictions from the results directory
2. Performs statistical comparisons using bootstrap hypothesis testing
3. Computes sequential, significance-aware model rankings
4. Exports results to Excel with formatting
5. Generates radar plots showing model rankings
6. Exports LaTeX tables for the paper

Usage:
    python bin/generate_results_report.py

    # Custom prediction/output directory:
    python bin/generate_results_report.py --pred-dir /path/to/predictions --output-dir results_report

    # Generate plots/tables from existing Excel results:
    python bin/generate_results_report.py existing_results.xlsx
    python bin/generate_results_report.py existing_results.xlsx --latex-only
    python bin/generate_results_report.py existing_results.xlsx --ranking
"""

import sys
import os
import re
import argparse
from pathlib import Path

# Add code/ to path
CODE_DIR = str(Path(__file__).parent.parent)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl.styles import Font, PatternFill
import warnings
warnings.filterwarnings("ignore")

from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from clinical_ts.utils.bootstrap_utils import empirical_bootstrap
from clinical_ts.utils.eval_utils_cafa import multiclass_roc_curve


# =========================
# CONFIGURATION
# =========================

# Default prediction directories for the MAIN ranking report.
# NOTE: sensor_position is deliberately NOT here. Its variants
# (realworld2016_<position>_<model>) all strip to base "realworld2016" — the
# same bucket as full_benchmark's realworld2016 — so including it would pool 7
# body positions per model into one realworld2016 row (treated as CV folds) and
# corrupt that ranking. The position sweep has its own report:
# bin/generate_position_report.py.
DEFAULT_PRED_DIRS = [
    "/dss/work/zert4934/FM_EXPERIMENTS/fm-benchmarking/results/full_benchmark/predictions",
    "/dss/work/zert4934/FM_EXPERIMENTS/fm-benchmarking/results/demographics_benchmark/predictions",
]

N_BOOTSTRAP_ITERATIONS = 1000
USE_AGGREGATED = True
MAX_PARALLEL_WORKERS = 27
BOOTSTRAP_THREADS_PER_WORKER = 4

BASELINE_MODELS = ["tinyhar", "inception1d", "s4", "xresnet1d50"]

# Known positions for stripping from dataset variant names
KNOWN_POSITIONS = {
    "wrist", "chest", "ankle", "thigh", "lower_back", "waist",
    "front_right_hip", "phone",
}

# All models in the benchmark
KNOWN_MODELS = [
    "normwear", "unimts", "oxfordssl", "eldernet",
    "tinyhar", "inception1d", "s4", "xresnet1d50",
]

KNOWN_STRATEGIES = ["frozen_linear", "frozen_query", "full_finetune"]

# Model display names
MODEL_NAMES = {
    "normwear": "NormWear",
    "unimts": "UniMTS",
    "oxfordssl": "Oxford SSL",
    "eldernet": "ElderNet",
    "tinyhar": "TinyHAR",
    "inception1d": "Inception1D",
    "s4": "S4",
    "xresnet1d50": "XResNet1D",
}

# Model display order (foundation models first, then baselines)
MODEL_ORDER = [
    "normwear", "unimts", "oxfordssl", "eldernet",
    "tinyhar", "inception1d", "s4", "xresnet1d50",
]

# Radar plot task groups
RADAR_PLOT_GROUPS = {
    "PAMAP2": ["pamap2"],
    "HARTH": ["harth"],
    "HAR70+": ["har70plus"],
    "WISDM": ["wisdm"],
    "USC-HAD": ["uschad"],
    "RealWorld": ["realworld2016"],
    "WESAD": ["wesad"],
    "Dualsleep": ["dualsleep"],
    "KFall": ["kfall"],
    "SisFall": ["sisfall"],
    "Fall Binary": ["kfall_binary", "sisfall_binary"],
    "Age": ["pamap2_demographics_age", "sisfall_demographics_age", "wisdm_demographics_age",
            "wesad_demographics_age", "uschad_demographics_age"],
    "Weight": ["pamap2_demographics_weight", "wesad_demographics_weight", "wisdm_demographics_weight",
               "uschad_demographics_weight"],
    "Height": ["wesad_demographics_height", "wisdm_demographics_height", "uschad_demographics_height"],
}

# Task category colors for radar plot label coloring
TASK_CATEGORY_COLORS = {
    "HAR": "#d7191c",
    "Stress": "#abd9e9",
    "Sleep": "#2c7bb6",
    "Fall": "#fdae61",
    "Demographics": "#000000",
}

# Map radar groups to coarse categories
RADAR_GROUP_TO_CATEGORY = {
    "PAMAP2": "HAR",
    "HARTH": "HAR",
    "HAR70+": "HAR",
    "WISDM": "HAR",
    "USC-HAD": "HAR",
    "RealWorld": "HAR",
    "WESAD": "Stress",
    "Dualsleep": "Sleep",
    "KFall": "Fall",
    "SisFall": "Fall",
    "Fall Binary": "Fall",
    "Age": "Demographics",
    "Weight": "Demographics",
    "Height": "Demographics",
}

# Demographic age/weight/height are regression (scored by MAE, lower is better).
# Everything else — HAR detection and gender — is classification (macro-AUROC,
# higher is better). Deriving this from the name suffix instead of an enumerated
# set keeps it from drifting out of sync with demographics_benchmark.yaml (e.g.
# adding sisfall_demographics_weight/height, or dropping wisdm demographics).
REGRESSION_SUFFIXES = ("_demographics_age", "_demographics_weight", "_demographics_height")


def is_regression_task(dataset_name):
    """True for demographic age/weight/height regression targets."""
    return str(dataset_name).endswith(REGRESSION_SUFFIXES)

# LaTeX model column order
LATEX_MODEL_ORDER = [
    "normwear", "unimts", "oxfordssl", "eldernet",
    "tinyhar", "inception1d", "s4", "xresnet1d50",
]

# Dataset display names for LaTeX
LATEX_DATASET_NAMES = {
    "pamap2": "PAMAP2",
    "har70plus": "HAR70+",
    "harth": "HARTH",
    "uschad": "USC-HAD",
    "wisdm": "WISDM",
    "realworld2016": "RealWorld",
    "dualsleep": "Dualsleep",
    "kfall": "KFall",
    "kfall_binary": "KFall binary",
    "sisfall": "SisFall",
    "sisfall_binary": "SisFall binary",
    "wesad": "WESAD",
    "pamap2_demographics_age": "PAMAP2",
    "sisfall_demographics_age": "SisFall",
    "uschad_demographics_age": "USC-HAD",
    "wesad_demographics_age": "WESAD",
    "wisdm_demographics_age": "WISDM",
    "pamap2_demographics_weight": "PAMAP2",
    "uschad_demographics_weight": "USC-HAD",
    "wesad_demographics_weight": "WESAD",
    "wisdm_demographics_weight": "WISDM",
    "uschad_demographics_height": "USC-HAD",
    "wesad_demographics_height": "WESAD",
    "wisdm_demographics_height": "WISDM",
}

# Dataset ordering and grouping for LaTeX tables
LATEX_DATASET_GROUPS = [
    ("HAR", [
        "pamap2", "har70plus", "harth", "uschad", "wisdm", "realworld2016",
    ]),
    ("Sleep", [
        "dualsleep",
    ]),
    ("Fall", [
        "kfall", "kfall_binary", "sisfall", "sisfall_binary",
    ]),
    ("Stress", [
        "wesad",
    ]),
    ("Demographics", []),
    ("Age [years]", [
        "pamap2_demographics_age", "sisfall_demographics_age",
        "uschad_demographics_age", "wesad_demographics_age",
        "wisdm_demographics_age",
    ]),
    ("Weight [kg]", [
        "pamap2_demographics_weight", "uschad_demographics_weight",
        "wesad_demographics_weight", "wisdm_demographics_weight",
    ]),
    ("Height [cm]", [
        "uschad_demographics_height", "wesad_demographics_height",
        "wisdm_demographics_height",
    ]),
]

# Category groupings for median rank summary
MEDIAN_RANK_CATEGORIES = {
    "HAR": ["pamap2", "har70plus", "harth", "uschad", "wisdm", "realworld2016"],
    "Fall": ["kfall", "kfall_binary", "sisfall", "sisfall_binary"],
    "Sleep": ["dualsleep"],
    "Stress": ["wesad"],
    "Demographics": [
        "pamap2_demographics_age", "sisfall_demographics_age",
        "uschad_demographics_age", "wesad_demographics_age", "wisdm_demographics_age",
        "pamap2_demographics_weight", "uschad_demographics_weight",
        "wesad_demographics_weight", "wisdm_demographics_weight",
        "uschad_demographics_height", "wesad_demographics_height",
        "wisdm_demographics_height",
    ],
}


# =========================
# DATASET NAME UTILITIES
# =========================

def strip_position_suffix(variant_name):
    """Strip position suffix from a dataset variant name.

    Handles binary/multiclass and demographics suffixes around the position.

    Examples:
        'pamap2_chest' -> 'pamap2'
        'kfall_waist' -> 'kfall'
        'kfall_waist_binary' -> 'kfall_binary'
        'uschad_front_right_hip' -> 'uschad'
        'wisdm_thigh' -> 'wisdm'
        'wisdm_wrist' -> 'wisdm'
        'pamap2_wrist_demographics_age' -> 'pamap2_demographics_age'
        'sisfall_waist_demographics_gender' -> 'sisfall_demographics_gender'
    """
    import re
    # Capture and strip trailing _binary/_multiclass suffix
    task_suffix = ""
    match = re.search(r'_(binary|multiclass)$', variant_name)
    if match:
        task_suffix = match.group(0)
        variant_name = variant_name[:match.start()]

    # Capture and strip trailing _demographics_* suffix
    demo_suffix = ""
    match = re.search(r'_demographics_\w+$', variant_name)
    if match:
        demo_suffix = match.group(0)
        variant_name = variant_name[:match.start()]

    for pos in sorted(KNOWN_POSITIONS, key=len, reverse=True):
        suffix = f"_{pos}"
        if variant_name.endswith(suffix):
            return variant_name[:-len(suffix)] + demo_suffix + task_suffix
    return variant_name + demo_suffix + task_suffix


# =========================
# METRICS
# =========================

def _macro_auroc_from_binary(targs_bin, preds):
    """Mean of per-class ROC-AUC, computed directly via the rank (Mann-Whitney)
    identity — no ROC-curve construction.

    For one column, ``AUC = (sum_of_pos_ranks - n_pos*(n_pos+1)/2) / (n_pos*n_neg)``
    which is mathematically identical to the trapezoidal ROC area. ``rankdata``
    uses average ranks, so ties are handled exactly as sklearn's ``roc_auc``.
    A column with no positives or no negatives is undefined → 0.5 (the same
    conservative fallback ``multiclass_roc_curve`` used for NaN classes).

    This is ~100x faster than building full per-class + micro + interpolated
    macro curves and throwing all but the scalar mean away, and — unlike the
    old argmax path — it scores every active class of a *multi-label* target
    instead of collapsing each window to a single class.
    """
    n, c = targs_bin.shape
    total = 0.0
    for j in range(c):
        y = targs_bin[:, j]
        n_pos = int(y.sum())
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            total += 0.5
            continue
        r = rankdata(preds[:, j])  # average ranks → correct tie handling
        total += (r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return total / c


# Ground-truth presence threshold for AUROC. Detection targets are SOFT
# (fraction of the window in which a class is active), so a class counts as
# present iff that fraction is > 0 — "present in any crop". This MUST match the
# training-time eval in lite/movement.py (eval_scores: `targs > 0.0`), which is
# the metric the checkpoints were selected on. Using 0.5 instead silently drops
# brief events: e.g. KFall falls occupy ~8-25% of a 30 s window, never cross
# 0.5, so the entire positive class vanishes and every model scores 0.5.
PRESENCE_THRESHOLD = 0.0


def get_macro_auroc(targs, preds, classes):
    targs = np.asarray(targs)
    if targs.ndim == 2:
        # Multi-label detection targets are soft/multi-hot — score every class
        # present anywhere (> 0). (Single-label one-hot is the 1-per-row case and
        # is handled identically here.)
        targs_bin = (targs > PRESENCE_THRESHOLD).astype(np.int8)
    else:
        # 1-D integer labels (e.g. gender) → one-hot.
        targs_bin = np.zeros((len(targs), len(classes)), dtype=np.int8)
        targs_bin[np.arange(len(targs)), targs.astype(int)] = 1
    return _macro_auroc_from_binary(targs_bin, preds)


def get_event_auroc(targs, preds, pos_index=1):
    """AUROC of a single positive/event class — used for binary fall detection.

    The binary fall datasets are multi-label sigmoid with classes
    {0: non_fall, 1: fall}. ``non_fall`` is the trivial near-ubiquitous
    complement (e.g. KFall: present in 164/169 windows → only ~5 negatives), so
    its per-class AUROC is essentially noise. Averaging it into a macro score
    makes the ranking jitter randomly. The meaningful, stable quantity is the
    AUROC of the *event* class (fall, index 1), which is what fall detection is
    actually scored on — so for binary tasks we report that single-class AUROC
    instead of the {non_fall, fall} macro.
    """
    targs = np.asarray(targs)
    if targs.ndim == 1:
        tb = (targs.astype(int) == pos_index).astype(np.int8)[:, None]
    else:
        tb = (targs[:, [pos_index]] > PRESENCE_THRESHOLD).astype(np.int8)
    return _macro_auroc_from_binary(tb, preds[:, [pos_index]])


def get_mae(targs, preds):
    return np.mean(np.abs(targs.flatten() - preds.flatten()))


# =========================
# GENERIC SEQUENTIAL RANKING
# =========================

def compute_sequential_statistical_ranks(
    y_true,
    model_preds_dict,
    score_fn,
    higher_is_better=True,
    score_fn_kwargs=None,
    n_iterations=1000,
    score_decimals=3,
):
    """Compute statistical ranks for all models on a dataset.

    Algorithm:
    1. Sort models by score (best first).
    2. The best model is rank 1 (bold_underline).
    3. Compare rank-1 leader vs 2nd model: if not significantly different,
       2nd model is also rank 1 (bold). Continue testing leader vs 3rd, etc.
    4. When a model IS significantly different from the current rank leader,
       it starts a new rank group. That model becomes the new leader.
    5. Repeat: test new leader vs next model, etc.

    Models with the same rounded score are automatically tied (no bootstrap).
    """
    if score_fn_kwargs is None:
        score_fn_kwargs = {}

    # Compute point scores
    scores = {}
    for model, preds in model_preds_dict.items():
        try:
            scores[model] = score_fn(y_true, preds, **score_fn_kwargs)
        except Exception:
            scores[model] = np.nan

    scores = {k: v for k, v in scores.items() if not np.isnan(v)}
    if not scores:
        return {}, {}, []

    # Round to display precision
    rounded = {m: round(s, score_decimals) for m, s in scores.items()}

    # Sort models by rounded score (best first)
    sorted_models = sorted(
        rounded.keys(),
        key=lambda m: rounded[m],
        reverse=higher_is_better,
    )

    # --- Bootstrap, computed ONCE per cell with a shared resample set ---
    # Previously each pairwise leader-vs-challenger test called empirical_bootstrap
    # separately, re-resampling and spawning a fresh multiprocessing.Pool every 50
    # iterations — with the outer ProcessPoolExecutor that means hundreds of nested
    # pools and massive CPU oversubscription. Instead: draw the n_iterations
    # resample index sets ONCE (seeded → reproducible), score every model on them a
    # single time, and reduce each pairwise comparison to a difference of the two
    # precomputed score vectors. Same paired-bootstrap CI as before (all models
    # share the same resamples, so leader/challenger remain paired), no nested
    # multiprocessing, and each model's bootstrap scores are computed once instead
    # of being recomputed as it is re-encountered as leader.
    n = len(y_true)
    rng = np.random.default_rng(0)
    ids = rng.integers(0, n, size=(n_iterations, n))  # bootstrap resamples (with replacement)
    boot = {}
    for model in sorted_models:
        preds = model_preds_dict[model]
        bs = np.empty(n_iterations, dtype=np.float64)
        for b in range(n_iterations):
            idx = ids[b]
            bs[b] = score_fn(y_true[idx], preds[idx], **score_fn_kwargs)
        boot[model] = bs

    alpha = 0.95
    lo_pct = (1.0 - alpha) / 2.0 * 100.0
    hi_pct = (alpha + (1.0 - alpha) / 2.0) * 100.0

    # Sequential hierarchical ranking:
    # 1. Best model = rank-1 leader. Compare all others against it.
    # 2. Not significant → rank 1. Significant → "remaining" group.
    # 3. Best of remaining = rank-2 leader. Compare rest against it.
    # 4. Repeat until all models ranked.
    ranks = {}
    comparisons = []  # list of dicts for CSV export
    current_leader = sorted_models[0]
    current_rank = 1
    ranks[current_leader] = 1

    # Add rank-1 model to comparisons for completeness
    comparisons.append({
        "leader": current_leader,
        "leader_score": rounded[current_leader],
        "model": current_leader,
        "model_score": rounded[current_leader],
        "ci_low": None,
        "ci_high": None,
        "significant": False,
        "reason": "rank_1_leader",
        "leader_rank": 1,
        "model_rank": 1,
    })

    for i in range(1, len(sorted_models)):
        model = sorted_models[i]

        # Same rounded score as current leader → automatically tied
        if rounded[model] == rounded[current_leader]:
            ranks[model] = current_rank
            comparisons.append({
                "leader": current_leader,
                "leader_score": rounded[current_leader],
                "model": model,
                "model_score": rounded[model],
                "ci_low": None,
                "ci_high": None,
                "significant": False,
                "reason": "same_rounded_score",
                "leader_rank": current_rank,
                "model_rank": current_rank,
            })
            continue

        # Bootstrap test: is this model significantly different from current leader?
        # Paired difference over the shared resamples; empirical-bootstrap CI is
        # point_diff + percentile(resampled_diff - point_diff), exactly as before.
        point_diff = scores[model] - scores[current_leader]
        diff = boot[model] - boot[current_leader]
        centred = diff - point_diff
        score_low = point_diff + np.percentile(centred, lo_pct)
        score_high = point_diff + np.percentile(centred, hi_pct)

        is_significant = not (score_low <= 0 <= score_high)

        # Capture leader info before potential reassignment
        prev_leader = current_leader
        prev_rank = current_rank

        if not is_significant:
            # Not significantly different → same rank as current leader
            ranks[model] = current_rank
        else:
            # Significantly different → new rank group, this model becomes leader
            current_rank = i + 1
            ranks[model] = current_rank
            current_leader = model

        comparisons.append({
            "leader": prev_leader,
            "leader_score": rounded[prev_leader],
            "model": model,
            "model_score": rounded[model],
            "ci_low": float(score_low),
            "ci_high": float(score_high),
            "significant": is_significant,
            "reason": "bootstrap",
            "leader_rank": prev_rank,
            "model_rank": ranks[model],
        })

    return ranks, rounded, comparisons


def build_table_content(scores, ranks, higher_is_better=True):
    best_rank = min(ranks.values())

    rank1_models = [m for m, r in ranks.items() if r == best_rank]
    if higher_is_better:
        best_model = max(rank1_models, key=lambda m: scores[m])
    else:
        best_model = min(rank1_models, key=lambda m: scores[m])

    table = {}
    for model, score in scores.items():
        if model == best_model:
            style = "bold_underline"
        elif ranks[model] == best_rank:
            style = "bold"
        else:
            style = "plain"
        table[model] = [score, style]

    return table


# =========================
# DATA LOADING
# =========================

def load_predictions_new_format(pred_file):
    data = np.load(pred_file, allow_pickle=True)
    return {
        "preds": data["preds"],
        "targs": data["targs"],
        "idmap": data["idmap"],
    }


def discover_experiments(pred_base_dirs):
    """Discover all experiments from one or more prediction directories.

    Args:
        pred_base_dirs: single path (str/Path) or list of paths

    Handles both flat and double-nested directory structures:
      Flat:   pred_base_dir/{variant}_{model}_{strategy}/agg/test_*.npz
      Nested: pred_base_dir/{variant}_{model}_{strategy}/{variant}_{model}_{strategy}/agg/test_*.npz

    Returns:
        dict: {base_dataset: {strategy: {model: (pred_folder_path, variant_name)}}}
    """
    if isinstance(pred_base_dirs, (str, Path)):
        pred_base_dirs = [pred_base_dirs]

    dataset_model_map = {}

    for pred_base_dir in pred_base_dirs:
        pred_base = Path(pred_base_dir)
        if not pred_base.exists():
            print(f"WARNING: Prediction directory not found: {pred_base}")
            continue

        for folder in sorted(pred_base.iterdir()):
            if not folder.is_dir():
                continue

            folder_name = folder.name

            # Strip a trailing CV-fold suffix (_fold0 .. _fold9) before parsing.
            # Small datasets (<10 subjects) run K-fold CV and emit one dir per
            # fold: {variant}_{model}_{strategy}_fold{i}. All folds of a cell are
            # grouped and pooled at load time (see load_predictions).
            m = re.match(r"^(.*)_fold(\d+)$", folder_name)
            parse_name = m.group(1) if m else folder_name

            # Try to parse: {dataset_variant}_{model}_{strategy}
            for strategy in KNOWN_STRATEGIES:
                if not parse_name.endswith(f"_{strategy}"):
                    continue

                prefix = parse_name[:-(len(strategy) + 1)]

                for model in KNOWN_MODELS:
                    if prefix.endswith(f"_{model}"):
                        variant = prefix[:-(len(model) + 1)]
                        base_dataset = strip_position_suffix(variant)

                        # Verify agg predictions exist (check both flat and nested)
                        agg_dir = _find_agg_dir(folder)
                        if agg_dir is None:
                            break

                        # Group folds into a list (single entry for non-CV cells).
                        dataset_model_map.setdefault(base_dataset, {}).setdefault(
                            strategy, {}
                        ).setdefault(model, []).append((folder, variant))
                        break

    return dataset_model_map


def _find_agg_dir(top_folder):
    """Find the 'agg' directory, handling both flat and nested structures."""
    # Flat: top_folder/agg/
    agg = top_folder / "agg"
    if agg.exists() and list(agg.glob("test_*.npz")):
        return agg

    # Nested: top_folder/subfolder/agg/
    for sub in sorted(top_folder.iterdir()):
        if sub.is_dir():
            candidate = sub / "agg"
            if candidate.exists() and list(candidate.glob("test_*.npz")):
                return candidate

    return None


def load_predictions(dataset_model_map, base_dataset, strategy, use_agg=True):
    """Load predictions for all models on a dataset/strategy combination."""
    agg_folder = "agg" if use_agg else "noagg"
    out = {}

    strategy_data = dataset_model_map.get(base_dataset, {}).get(strategy, {})

    for model, folder_list in strategy_data.items():
        # folder_list: list of (top_folder, variant). >1 entry => CV folds to
        # pool. Folds are sorted (by folder name, i.e. _fold0.._foldK) so the
        # fold index is consistent across models for paired comparison.
        pooled_preds, pooled_targs, pooled_ids = [], [], []
        for fold_idx, (top_folder, variant) in enumerate(sorted(folder_list)):
            # Find the agg/noagg directory (flat or nested).
            folder = top_folder / agg_folder
            if not folder.exists():
                folder = None
                for sub in sorted(top_folder.iterdir()):
                    if sub.is_dir() and (sub / agg_folder).exists():
                        folder = sub / agg_folder
                        break
                if folder is None:
                    continue

            files = sorted(folder.glob("test_0_epoch_*_*.npz"))
            if not files:
                continue

            d = load_predictions_new_format(files[-1])
            pooled_preds.append(d["preds"])
            pooled_targs.append(d["targs"])
            # Offset each fold's window-ids into a disjoint range so they don't
            # collide when pooled. Same (fold_idx, local_id) -> same global id
            # across models (all share the fold split), so cross-model alignment
            # by id still works. For non-CV cells (one fold) this is a no-op.
            pooled_ids.append(np.asarray(d["idmap"], dtype=np.int64)
                              + fold_idx * 10_000_000)

        if not pooled_preds:
            continue

        # Pool the disjoint test folds into one set: each subject is tested
        # exactly once across the K folds, so the concatenation is a full
        # leave-one-fold-out test set -> a single, stable AUROC per cell.
        out[model] = {
            "preds": np.concatenate(pooled_preds, axis=0),
            "targs": np.concatenate(pooled_targs, axis=0),
            "idmap": np.concatenate(pooled_ids, axis=0),
        }

    return out


def align_predictions_by_id(output_dict):
    """Align predictions across models using common sample IDs."""
    models = list(output_dict.keys())

    common_ids = None
    for model in models:
        ids = set(output_dict[model]["idmap"].tolist())
        common_ids = ids if common_ids is None else common_ids & ids

    if not common_ids:
        return {}

    common_ids_sorted = np.array(sorted(common_ids))

    aligned = {}
    for model in models:
        idmap = output_dict[model]["idmap"]
        mask = np.isin(idmap, common_ids_sorted)
        filtered_idmap = idmap[mask]
        order = np.argsort(filtered_idmap)
        aligned[model] = {
            "preds": output_dict[model]["preds"][mask][order],
            "targs": output_dict[model]["targs"][mask][order],
        }

    return aligned


# =========================
# DATASET PROCESSING
# =========================

def process_single_dataset(base_dataset, dataset_model_map, strategy, n_bootstrap=None):
    """Process a single dataset-strategy combination: load, align, rank."""
    if n_bootstrap is None:
        n_bootstrap = N_BOOTSTRAP_ITERATIONS
    result = {"success": False}

    preds = load_predictions(dataset_model_map, base_dataset, strategy, USE_AGGREGATED)

    # For frozen strategies, include baseline models from full_finetune
    if strategy in ["frozen_linear", "frozen_query"]:
        full = load_predictions(dataset_model_map, base_dataset, "full_finetune", USE_AGGREGATED)
        for m in BASELINE_MODELS:
            if m in full:
                preds[m] = full[m]

    if not preds:
        return result

    aligned = align_predictions_by_id(preds)
    if not aligned:
        return result

    y_true = next(iter(aligned.values()))["targs"]
    model_preds = {m: v["preds"] for m, v in aligned.items()}

    is_regression = is_regression_task(base_dataset)
    is_binary = str(base_dataset).endswith("_binary")

    if is_regression:
        ranks, scores, comparisons = compute_sequential_statistical_ranks(
            y_true,
            model_preds,
            score_fn=get_mae,
            higher_is_better=False,
            n_iterations=n_bootstrap,
        )
        metric_name = "MAE"
    elif is_binary:
        # Binary fall detection {non_fall=0, fall=1}: rank on the event (fall)
        # class AUROC, not the {non_fall, fall} macro — the non_fall complement
        # is near-degenerate and only adds noise (see get_event_auroc).
        ranks, scores, comparisons = compute_sequential_statistical_ranks(
            y_true,
            model_preds,
            score_fn=get_event_auroc,
            higher_is_better=True,
            score_fn_kwargs={"pos_index": 1},
            n_iterations=n_bootstrap,
        )
        metric_name = "Macro_AUROC"
    else:
        n_classes = model_preds[next(iter(model_preds))].shape[1]
        ranks, scores, comparisons = compute_sequential_statistical_ranks(
            y_true,
            model_preds,
            score_fn=get_macro_auroc,
            higher_is_better=True,
            score_fn_kwargs={"classes": list(range(n_classes))},
            n_iterations=n_bootstrap,
        )
        metric_name = "Macro_AUROC"

    if not ranks:
        return result

    table = build_table_content(scores, ranks, higher_is_better=not is_regression)

    rows = []
    for model, (score, style) in table.items():
        rows.append({
            "Dataset": base_dataset,
            "Model": model,
            metric_name: score,
            "Rank": ranks[model],
            "Significance": style,
        })

    # Add dataset/strategy to each comparison record
    for comp in comparisons:
        comp["dataset"] = base_dataset
        comp["strategy"] = strategy

    result["rows"] = rows
    result["comparisons"] = comparisons
    result["success"] = True
    return result


# =========================
# RADAR PLOT GENERATION
# =========================

def aggregate_ranks_by_group(all_ranks, radar_groups):
    grouped_ranks = {}
    for group_name, datasets_in_group in radar_groups.items():
        grouped_ranks[group_name] = {}

        strategies_set = set()
        for strategy_name, strategy_data in all_ranks.items():
            for dataset in datasets_in_group:
                if dataset in strategy_data:
                    strategies_set.add(strategy_name)

        for strategy in strategies_set:
            model_ranks_in_group = {}
            for dataset in datasets_in_group:
                if strategy not in all_ranks or dataset not in all_ranks[strategy]:
                    continue
                for model, rank in all_ranks[strategy][dataset].items():
                    model_ranks_in_group.setdefault(model, []).append(rank)

            if model_ranks_in_group:
                grouped_ranks[group_name][strategy] = {
                    model: np.mean(ranks) for model, ranks in model_ranks_in_group.items()
                }

    return grouped_ranks


def create_radar_plot(rank_data, model_name, groups, ax, colors, max_rank=9,
                      labels=None, label_colors=None):
    num_vars = len(groups)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    display_labels = labels if labels is not None else [g.replace(" ", "\n") for g in groups]
    ax.set_xticklabels(display_labels, fontsize=8)
    ax.tick_params(axis='x', which='major', pad=8)
    ax.set_ylim(0, max_rank)
    ax.set_yticks(list(range(1, max_rank + 1)))
    ax.set_yticklabels([str(i) for i in range(max_rank, 0, -1)], fontsize=7)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)

    if label_colors:
        for tick_label, color in zip(ax.get_xticklabels(), label_colors):
            tick_label.set_color(color)
            tick_label.set_fontweight("semibold")

    strategies = ["frozen_linear", "frozen_query", "full_finetune"]
    strategy_labels = {"frozen_linear": "Linear", "frozen_query": "Frozen", "full_finetune": "Finetune"}
    for strategy_idx, strategy in enumerate(strategies):
        values = []
        for group in groups:
            if group in rank_data and strategy in rank_data[group]:
                original_rank = rank_data[group][strategy]
                inverted_rank = max_rank - original_rank + 1
                values.append(inverted_rank)
            else:
                values.append(np.nan)

        values += values[:1]

        if not all(np.isnan(v) for v in values):
            ax.plot(
                angles, values, "o-", linewidth=2,
                label=strategy_labels[strategy],
                color=colors[strategy_idx], markersize=5,
            )
            ax.fill(angles, values, alpha=0.15, color=colors[strategy_idx])

    ax.set_title(model_name, fontsize=12, fontweight="bold", pad=20)


def generate_radar_plots(all_ranks, output_file, radar_groups=None):
    print("\nCreating radar plots...")

    if radar_groups is None:
        radar_groups = RADAR_PLOT_GROUPS

    grouped_ranks = aggregate_ranks_by_group(all_ranks, radar_groups)

    all_models = set()
    for group_data in grouped_ranks.values():
        for strategy_data in group_data.values():
            all_models.update(strategy_data.keys())

    ordered_models = [m for m in MODEL_ORDER if m in all_models]
    remaining = sorted(m for m in all_models if m not in set(MODEL_ORDER))
    all_models = ordered_models + remaining

    plot_groups = [g for g in radar_groups if g in grouped_ranks and grouped_ranks[g]]

    plot_labels = []
    plot_label_colors = []
    for g in plot_groups:
        n_datasets = len(radar_groups[g])
        label = g.replace(" ", "\n")
        if n_datasets > 1:
            label += f"\n(n={n_datasets})"
        plot_labels.append(label)
        cat = RADAR_GROUP_TO_CATEGORY.get(g, g)
        plot_label_colors.append(TASK_CATEGORY_COLORS.get(cat, "black"))

    print(f"  Task groups: {len(plot_groups)}")
    print(f"  Models: {len(all_models)}")

    model_ranks = {model: {} for model in all_models}
    for group_name, group_data in grouped_ranks.items():
        for strategy, model_strategy_ranks in group_data.items():
            for model, rank in model_strategy_ranks.items():
                model_ranks[model].setdefault(group_name, {})[strategy] = rank

    strategy_colors = ["#ff7f0e", "#1f77b4", "#2ca02c"]

    n_models = len(all_models)
    n_cols = min(4, n_models)
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(20, 6 * n_rows), subplot_kw=dict(projection="polar")
    )

    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()

    for idx, model in enumerate(all_models):
        if idx >= len(axes):
            break
        model_display_name = MODEL_NAMES.get(model, model)
        create_radar_plot(
            rank_data=model_ranks[model],
            max_rank=n_models,
            model_name=model_display_name,
            groups=plot_groups,
            ax=axes[idx],
            colors=strategy_colors,
            labels=plot_labels,
            label_colors=plot_label_colors,
        )

    for idx in range(len(all_models), len(axes)):
        fig.delaxes(axes[idx])

    best_handles, best_labels_leg = [], []
    for ax in axes[:len(all_models)]:
        h, l = ax.get_legend_handles_labels()
        if len(h) > len(best_handles):
            best_handles, best_labels_leg = h, l

    if best_handles:
        fig.legend(
            best_handles, best_labels_leg,
            loc="upper center", ncol=len(best_labels_leg),
            fontsize=10, bbox_to_anchor=(0.5, 1.02),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=3.0)
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"  Saved to: {output_file}")
    plt.close()


# =========================
# LATEX TABLE EXPORT
# =========================

def _fmt_val(score, style, is_regression):
    s = f"{score:.3f}"
    if style == "bold_underline":
        return f"\\textbf{{\\underline{{{s}}}}}"
    elif style == "bold":
        return f"\\textbf{{{s}}}"
    return s


def generate_latex_tables(all_results, out_prefix="model_comparison"):
    for strategy, df in all_results.items():
        if df.empty:
            continue

        lookup = {}
        for _, row in df.iterrows():
            ds = row["Dataset"]
            model = row["Model"]
            is_reg = is_regression_task(ds)
            metric_col = "MAE" if is_reg else "Macro_AUROC"
            lookup.setdefault(ds, {})[model] = (row[metric_col], row["Significance"])

        lines = []
        for group_idx, (section_header, datasets) in enumerate(LATEX_DATASET_GROUPS):
            if section_header is not None:
                if group_idx > 0:
                    lines.append("\\midrule")
                lines.append(f"\\textbf{{{section_header}}}\\\\")
                if not datasets:
                    continue

            for ds in datasets:
                if ds not in lookup:
                    continue
                is_reg = is_regression_task(ds)
                display = LATEX_DATASET_NAMES.get(ds, ds)

                cells = [display]
                for model in LATEX_MODEL_ORDER:
                    if model in lookup[ds]:
                        score, style = lookup[ds][model]
                        cells.append(_fmt_val(score, style, is_reg))
                    else:
                        cells.append("--")
                lines.append(" & ".join(cells) + " \\\\")

        out_file = f"{out_prefix}_{strategy}_latex.txt"
        with open(out_file, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"LaTeX table written to: {out_file}")


def generate_ranking_latex_table(excel_file, out_file=None):
    STRATEGY_ORDER = ["full_finetune", "frozen_linear", "frozen_query"]

    if out_file is None:
        out_file = excel_file.replace(".xlsx", "_ranking_latex.txt")

    all_ranks = load_ranks_from_excel(excel_file)

    lookup = {}
    for strat_idx, strat in enumerate(STRATEGY_ORDER):
        for dataset, model_ranks in all_ranks.get(strat, {}).items():
            for model, rank in model_ranks.items():
                lookup.setdefault(dataset, {}).setdefault(model, [None, None, None])
                lookup[dataset][model][strat_idx] = int(rank)

    def _fmt_rank_cell(rank_list):
        return "/".join(str(r) if r is not None else "" for r in rank_list)

    lines = []
    for group_idx, (section_header, datasets) in enumerate(LATEX_DATASET_GROUPS):
        if section_header is not None:
            if group_idx > 0:
                lines.append("\\midrule")
            lines.append(f"\\textbf{{{section_header}}}\\\\")
            if not datasets:
                continue

        for ds in datasets:
            if ds not in lookup:
                continue
            display = LATEX_DATASET_NAMES.get(ds, ds)
            cells = [display]
            for model in LATEX_MODEL_ORDER:
                if model in lookup[ds]:
                    cells.append(_fmt_rank_cell(lookup[ds][model]))
                else:
                    cells.append("--")
            lines.append(" & ".join(cells) + " \\\\")

    with open(out_file, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Ranking LaTeX table written to: {out_file}")


def generate_median_ranking_latex_table(excel_file, out_file=None):
    STRATEGY_ORDER = ["full_finetune", "frozen_linear", "frozen_query"]

    if out_file is None:
        out_file = excel_file.replace(".xlsx", "_median_ranking_latex.txt")

    all_ranks = load_ranks_from_excel(excel_file)

    cat_data = {}
    for cat_name, ds_list in MEDIAN_RANK_CATEGORIES.items():
        cat_data[cat_name] = {}
        for strat_idx, strat in enumerate(STRATEGY_ORDER):
            strat_ranks = all_ranks.get(strat, {})
            for ds in ds_list:
                if ds not in strat_ranks:
                    continue
                for model, rank in strat_ranks[ds].items():
                    cat_data[cat_name].setdefault(model, {}).setdefault(strat_idx, []).append(rank)

    def _fmt_median_cell(model_strat_ranks):
        parts = []
        for strat_idx in range(len(STRATEGY_ORDER)):
            ranks = model_strat_ranks.get(strat_idx, [])
            if ranks:
                med = np.median(ranks)
                parts.append(f"{med:.0f}" if med == int(med) else f"{med:.1f}")
            else:
                parts.append("")
        return "/".join(parts)

    lines = []
    for cat_name in MEDIAN_RANK_CATEGORIES:
        if cat_name not in cat_data:
            continue
        cells = [cat_name]
        for model in LATEX_MODEL_ORDER:
            if model in cat_data[cat_name]:
                cells.append(_fmt_median_cell(cat_data[cat_name][model]))
            else:
                cells.append("--")
        lines.append(" & ".join(cells) + " \\\\")

    # Total row
    lines.append("\\midrule")
    total_data = {}
    for cat_model_data in cat_data.values():
        for model, strat_ranks in cat_model_data.items():
            for strat_idx, ranks in strat_ranks.items():
                total_data.setdefault(model, {}).setdefault(strat_idx, []).extend(ranks)

    cells = ["\\textbf{Total}"]
    for model in LATEX_MODEL_ORDER:
        if model in total_data:
            cells.append(_fmt_median_cell(total_data[model]))
        else:
            cells.append("--")
    lines.append(" & ".join(cells) + " \\\\")

    with open(out_file, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Median ranking LaTeX table written to: {out_file}")


def load_ranks_from_excel(excel_file):
    all_ranks = {}
    xl = pd.ExcelFile(excel_file)
    for sheet in xl.sheet_names:
        df = pd.read_excel(xl, sheet_name=sheet)
        if "Rank" not in df.columns or "Dataset" not in df.columns or "Model" not in df.columns:
            continue
        strategy_ranks = {}
        for _, row in df.iterrows():
            dataset = row["Dataset"]
            model = row["Model"]
            rank = row["Rank"]
            if pd.notna(rank):
                strategy_ranks.setdefault(dataset, {})[model] = int(rank)
        all_ranks[sheet] = strategy_ranks
    return all_ranks


# =========================
# MAIN EXECUTION
# =========================

def _write_excel(all_results, out_name):
    """Write results DataFrames to Excel with formatting."""
    with pd.ExcelWriter(out_name, engine="openpyxl") as writer:
        for strategy, df in all_results.items():
            if df.empty:
                continue
            df.to_excel(writer, sheet_name=strategy, index=False)

            ws = writer.sheets[strategy]
            for i, row in enumerate(df.itertuples(), start=2):
                if row.Significance == "bold_underline":
                    for c in range(1, len(df.columns) + 1):
                        ws.cell(row=i, column=c).font = Font(bold=True, underline="single")
                        ws.cell(row=i, column=c).fill = PatternFill("solid", fgColor="FFD700")
                elif row.Significance == "bold":
                    for c in range(1, len(df.columns) + 1):
                        ws.cell(row=i, column=c).font = Font(bold=True)
                        ws.cell(row=i, column=c).fill = PatternFill("solid", fgColor="FFFFE0")
    print(f"\nExcel file written to: {out_name}")


def _generate_all_outputs(all_results, out_name):
    """Generate LaTeX tables and radar plots from results."""
    generate_latex_tables(all_results, out_prefix=out_name.replace(".xlsx", ""))
    generate_ranking_latex_table(out_name)
    generate_median_ranking_latex_table(out_name)

    all_ranks = {strategy: {} for strategy in all_results}
    for strategy, df in all_results.items():
        if df.empty:
            continue
        for _, row in df.iterrows():
            dataset = row["Dataset"]
            model = row["Model"]
            rank = row["Rank"]
            if pd.notna(rank):
                all_ranks[strategy].setdefault(dataset, {})[model] = int(rank)

    output_dir = Path(out_name).parent
    radar_file = str(output_dir / "model_performance_radar.pdf")
    generate_radar_plots(all_ranks, radar_file, radar_groups=RADAR_PLOT_GROUPS)

    radar_grouped_file = str(output_dir / "model_performance_radar_grouped.pdf")
    generate_radar_plots(all_ranks, radar_grouped_file, radar_groups=MEDIAN_RANK_CATEGORIES)


def _run_bootstrap_jobs(jobs, dataset_model_map, n_bootstrap=None):
    """Run bootstrap ranking for a list of (dataset, strategy) jobs."""
    if n_bootstrap is None:
        n_bootstrap = N_BOOTSTRAP_ITERATIONS
    all_strategies = sorted({s for _, s in jobs})
    results = {s: [] for s in all_strategies}

    print(f"\nProcessing {len(jobs)} dataset-strategy pairs with {n_bootstrap} bootstrap iterations...")

    all_comparisons = []

    with ProcessPoolExecutor(max_workers=MAX_PARALLEL_WORKERS, max_tasks_per_child=4) as ex:
        futures = {
            ex.submit(process_single_dataset, d, dataset_model_map, s, n_bootstrap): (d, s)
            for d, s in jobs
        }
        for f in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            d, s = futures[f]
            try:
                r = f.result()
                if r.get("success"):
                    results[s].extend(r["rows"])
                    all_comparisons.extend(r.get("comparisons", []))
                else:
                    print(f"  No results for {d} / {s}")
            except Exception as e:
                print(f"  ERROR processing {d} / {s}: {e}")

    result_dfs = {s: pd.DataFrame(rows) for s, rows in results.items()}
    return result_dfs, all_comparisons


def append_to_existing(excel_file, pred_dirs=None):
    """Append new dataset results to an existing Excel file.

    Only runs bootstrap for datasets not already in the Excel file.
    Then regenerates all LaTeX tables and radar plots.
    """
    if pred_dirs is None:
        pred_dirs = DEFAULT_PRED_DIRS

    # Load existing results
    xl = pd.ExcelFile(excel_file)
    existing_results = {}
    existing_datasets = set()
    for sheet in xl.sheet_names:
        df = pd.read_excel(xl, sheet_name=sheet)
        if "Dataset" in df.columns:
            existing_results[sheet] = df
            existing_datasets.update(df["Dataset"].unique())

    print(f"Existing datasets in Excel: {sorted(existing_datasets)}")

    # Discover all experiments
    dataset_model_map = discover_experiments(pred_dirs)
    all_datasets = sorted(dataset_model_map.keys())
    all_strategies = sorted({s for d in dataset_model_map.values() for s in d})

    # Find new datasets
    new_datasets = sorted(set(all_datasets) - existing_datasets)
    if not new_datasets:
        print("No new datasets found. Regenerating outputs from existing data...")
        out_name = excel_file
        _generate_all_outputs(existing_results, out_name)
        print(f"\nDone! Outputs regenerated from: {out_name}")
        return

    print(f"\nNew datasets to process: {new_datasets}")

    # Build jobs only for new datasets
    jobs = []
    for strategy in all_strategies:
        for d in new_datasets:
            if d in dataset_model_map and strategy in dataset_model_map[d]:
                jobs.append((d, strategy))

    # Run bootstrap for new datasets only
    new_results, _ = _run_bootstrap_jobs(jobs, dataset_model_map)

    # Merge: append new rows to existing DataFrames
    merged_results = {}
    for strategy in set(list(existing_results.keys()) + list(new_results.keys())):
        dfs = []
        if strategy in existing_results and not existing_results[strategy].empty:
            dfs.append(existing_results[strategy])
        if strategy in new_results and not new_results[strategy].empty:
            dfs.append(new_results[strategy])
        merged_results[strategy] = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    # Write merged Excel
    _write_excel(merged_results, excel_file)

    # Regenerate all outputs
    _generate_all_outputs(merged_results, excel_file)

    print(f"\nDone! Appended {len(new_datasets)} datasets to: {excel_file}")


def main(pred_dirs=None, output_dir=None, strategies_filter=None, n_bootstrap=None):
    global N_BOOTSTRAP_ITERATIONS
    if n_bootstrap is not None:
        N_BOOTSTRAP_ITERATIONS = n_bootstrap
        print(f"Using {N_BOOTSTRAP_ITERATIONS} bootstrap iterations")
    if pred_dirs is None:
        pred_dirs = DEFAULT_PRED_DIRS
    if output_dir is None:
        from datetime import datetime
        output_dir = f"results_report_{datetime.now().strftime('%Y%m%d')}"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Prediction directories: {pred_dirs}")
    print(f"Output directory: {output_dir}")

    # Discover experiments from all prediction directories
    dataset_model_map = discover_experiments(pred_dirs)

    all_datasets = sorted(dataset_model_map.keys())
    all_strategies = sorted({s for d in dataset_model_map.values() for s in d})

    if strategies_filter:
        all_strategies = [s for s in all_strategies if s in strategies_filter]
        print(f"\nFiltered to strategies: {all_strategies}")

    print(f"\nDiscovered {len(all_datasets)} datasets: {all_datasets}")
    print(f"Strategies: {all_strategies}")

    # Show dataset-model coverage
    for ds in all_datasets:
        for strat in all_strategies:
            models = list(dataset_model_map.get(ds, {}).get(strat, {}).keys())
            if models:
                print(f"  {ds} / {strat}: {len(models)} models")

    # Build all (dataset, strategy) jobs
    jobs = []
    for strategy in all_strategies:
        for d in all_datasets:
            if strategy in dataset_model_map[d]:
                jobs.append((d, strategy))

    # Run bootstrap for all datasets
    all_results, all_comparisons = _run_bootstrap_jobs(jobs, dataset_model_map, n_bootstrap=n_bootstrap)

    # Save bootstrap comparisons CSV
    if all_comparisons:
        comp_df = pd.DataFrame(all_comparisons)
        comp_csv = str(output_dir / "bootstrap_comparisons.csv")
        comp_df.to_csv(comp_csv, index=False)
        print(f"Bootstrap comparisons saved to: {comp_csv} ({len(comp_df)} comparisons)")

    # Write Excel and generate all outputs
    out_name = str(output_dir / "model_comparison_all_experiments.xlsx")
    _write_excel(all_results, out_name)
    _generate_all_outputs(all_results, out_name)

    print(f"\nDone! All outputs in: {output_dir}")


def rerank_excel(excel_file, decimals=3):
    """Re-rank an existing Excel file by correcting ranks using rounded scores.

    Preserves original bootstrap-derived ranks but fixes inconsistencies:
    - Models with the same rounded score must have the same rank (use the best
      original rank among them).
    - Then re-derive formatting: bold_underline = best score at rank 1,
      bold = rank 1 but not the best score, plain = rank > 1.
    """
    xl = pd.ExcelFile(excel_file)
    all_results = {}

    for sheet in xl.sheet_names:
        df = pd.read_excel(xl, sheet_name=sheet)
        if df.empty or "Dataset" not in df.columns:
            all_results[sheet] = df
            continue

        new_rows = []
        for dataset in df["Dataset"].unique():
            mask = df["Dataset"] == dataset
            sub = df[mask].copy()

            is_reg = is_regression_task(dataset)
            metric_col = "MAE" if is_reg else "Macro_AUROC"
            higher_is_better = not is_reg

            # Round scores
            sub[metric_col] = sub[metric_col].round(decimals)

            # Build model -> rounded score and model -> original rank
            scores = dict(zip(sub["Model"], sub[metric_col]))
            orig_ranks = dict(zip(sub["Model"], sub["Rank"]))

            # Group models by rounded score
            from collections import defaultdict
            score_groups = defaultdict(list)
            for model, score in scores.items():
                score_groups[score].append(model)

            # For each group of same-score models, assign the best (lowest)
            # original rank to all of them
            corrected_ranks = {}
            for score, models in score_groups.items():
                best_rank_in_group = min(orig_ranks[m] for m in models)
                for m in models:
                    corrected_ranks[m] = best_rank_in_group

            # Determine best rank and best score at that rank
            best_rank = min(corrected_ranks.values())
            rank1_models = [m for m, r in corrected_ranks.items() if r == best_rank]
            if higher_is_better:
                best_score = max(scores[m] for m in rank1_models)
            else:
                best_score = min(scores[m] for m in rank1_models)

            for _, row in sub.iterrows():
                model = row["Model"]
                rank = corrected_ranks[model]

                if rank == best_rank and scores[model] == best_score:
                    style = "bold_underline"
                elif rank == best_rank:
                    style = "bold"
                else:
                    style = "plain"

                row_dict = row.to_dict()
                row_dict["Rank"] = rank
                row_dict["Significance"] = style
                new_rows.append(row_dict)

        all_results[sheet] = pd.DataFrame(new_rows)

        # Print summary of changes
        orig_df = pd.read_excel(xl, sheet_name=sheet)
        changes = 0
        for _, new_row in all_results[sheet].iterrows():
            orig_row = orig_df[(orig_df["Dataset"] == new_row["Dataset"]) &
                               (orig_df["Model"] == new_row["Model"])]
            if not orig_row.empty:
                if (orig_row.iloc[0]["Rank"] != new_row["Rank"] or
                        orig_row.iloc[0]["Significance"] != new_row["Significance"]):
                    changes += 1
        print(f"  {sheet}: {changes} ranking changes")

    # Write updated Excel
    out_name = excel_file.replace(".xlsx", "_reranked.xlsx")
    _write_excel(all_results, out_name)
    _generate_all_outputs(all_results, out_name)
    print(f"\nDone! Re-ranked outputs in: {out_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate FM-benchmark results report")

    # Mode 1: Generate from predictions
    parser.add_argument("excel_file", nargs="?", default=None,
                        help="Existing Excel file (for regenerating plots/tables only)")
    parser.add_argument("--pred-dir", type=str, nargs="*", default=None,
                        help="Prediction directories (default: full_benchmark + demographics_benchmark)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: results_report_YYYYMMDD)")

    # Mode 2: Regenerate from existing Excel
    parser.add_argument("--latex-only", action="store_true",
                        help="Only regenerate LaTeX tables from Excel")
    parser.add_argument("--ranking", action="store_true",
                        help="Only regenerate ranking tables from Excel")
    parser.add_argument("--strategies", type=str, nargs="*", default=None,
                        help="Only process these strategies (e.g. --strategies full_finetune)")
    parser.add_argument("--rerank", action="store_true",
                        help="Re-rank existing Excel using rounded scores (no re-bootstrap)")
    parser.add_argument("--n-bootstrap", type=int, default=None,
                        help="Override number of bootstrap iterations (default: N_BOOTSTRAP_ITERATIONS)")
    parser.add_argument("--append", action="store_true",
                        help="Append new datasets to existing Excel (only runs bootstrap for missing datasets)")

    args = parser.parse_args()

    if args.excel_file and args.excel_file.endswith(".xlsx"):
        if args.rerank:
            print(f"Re-ranking from: {args.excel_file}")
            rerank_excel(args.excel_file)
        elif args.append:
            print(f"Appending new datasets to: {args.excel_file}")
            append_to_existing(args.excel_file, pred_dirs=args.pred_dir)
        elif args.ranking:
            print(f"Generating ranking tables from: {args.excel_file}")
            generate_ranking_latex_table(args.excel_file)
            generate_median_ranking_latex_table(args.excel_file)
        elif args.latex_only:
            print(f"Generating LaTeX tables from: {args.excel_file}")
            xl = pd.ExcelFile(args.excel_file)
            all_results = {}
            for sheet in xl.sheet_names:
                df = pd.read_excel(xl, sheet_name=sheet)
                if not df.empty and "Dataset" in df.columns:
                    all_results[sheet] = df
            generate_latex_tables(all_results, out_prefix=args.excel_file.replace(".xlsx", ""))
        else:
            print(f"Regenerating all outputs from: {args.excel_file}")
            xl = pd.ExcelFile(args.excel_file)
            all_results = {}
            for sheet in xl.sheet_names:
                df = pd.read_excel(xl, sheet_name=sheet)
                if not df.empty and "Dataset" in df.columns:
                    all_results[sheet] = df
            _generate_all_outputs(all_results, args.excel_file)
    else:
        if args.n_bootstrap is not None:
            N_BOOTSTRAP_ITERATIONS = args.n_bootstrap
            print(f"Using {N_BOOTSTRAP_ITERATIONS} bootstrap iterations")
        main(pred_dirs=args.pred_dir, output_dir=args.output_dir, strategies_filter=args.strategies, n_bootstrap=args.n_bootstrap)
