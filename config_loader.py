"""
Composes model + dataset + experiment configs into run parameters
for each (dataset, model, eval_mode) combination.

Configs:
  - configs/models/{model}.yaml      -> fs_model, input_size, checkpoint
  - configs/datasets/{dataset}.yaml  -> fs_data, available positions
  - configs/experiments/{exp}.yaml   -> shared hyperparams, datasets/models list
  - configs/jobs/{job}.yaml          -> SLURM settings
"""

import re
import sys
import yaml
from pathlib import Path
from typing import List, Optional, Tuple

CONFIG_DIR = Path(__file__).parent / "configs"
REPO_ROOT = Path(__file__).parent  # fm-benchmarking/ — relative checkpoint paths resolve here

DEFAULT_INPUT_SIZE = 10

ACC_CHANNELS = 3

EVAL_MODES = ("frozen_linear", "frozen_query", "full_finetune")

FOUNDATION_MODELS = ("normwear", "unimts", "oxfordssl", "eldernet")
BASELINE_MODELS = ("xresnet1d50", "inception1d", "s4", "tinyhar")

MODEL_SENSOR_PREFERENCES = {
    "normwear": ["chest", "wrist", "thigh"],
    "unimts": ["wrist", "thigh", "lower_back", "chest"],
    "oxfordssl": ["wrist", "thigh", "lower_back", "chest"],
    "eldernet": ["wrist", "thigh", "lower_back", "chest"],
    "eldernet_ft": ["wrist", "thigh", "lower_back", "chest"],
    "tinyhar": ["wrist", "thigh", "lower_back", "chest"],
    "s4": ["wrist", "thigh", "lower_back", "chest"],
    "xresnet1d50": ["wrist", "thigh", "lower_back", "chest"],
    "inception1d": ["wrist", "thigh", "lower_back", "chest"],
}


def strip_variant_suffix(dataset_name: str) -> str:
    """Strip variant suffixes to get the base dataset name.

    Examples:
        'pamap2_demographics_age' -> 'pamap2'
    """
    name = re.sub(r"_demographics_\w+$", "", dataset_name)
    return re.sub(r"_(binary|multiclass)$", "", name)


def resolve_position(
    dataset_name: str,
    model_name: str,
    dataset_cfg: dict,
    override_positions: Optional[List[str]] = None,
) -> str:
    """Pick the sensor position a model should use for a dataset."""
    if override_positions:
        return override_positions[0]

    available = list(dataset_cfg.get("positions", []))
    if not available:
        raise ValueError(f"Dataset config for '{dataset_name}' declares no positions")

    preferred = MODEL_SENSOR_PREFERENCES.get(model_name.lower())
    if preferred is None:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: {sorted(MODEL_SENSOR_PREFERENCES)}"
        )

    for pos in preferred:
        if pos in available:
            return pos

    selected = sorted(available)[0]
    # stderr keeps stdout clean for --dry-run piping
    print(
        f"WARNING: no preferred position for {model_name} in {dataset_name} "
        f"(available: {available}). Using '{selected}'.",
        file=sys.stderr,
    )
    return selected


def load_yaml(path: Path) -> dict:
    """Load a YAML file."""
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_base_path(path: str) -> str:
    """Resolve a data/output/prediction base path from an experiment config.

    Absolute paths pass through unchanged; relative paths are anchored to the
    repo root so a run works regardless of the launch directory, keeping the
    benchmark self-contained inside this repository.
    """
    if not path:
        return path
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str(REPO_ROOT / p)


def resolve_checkpoint_path(checkpoint_path) -> Optional[str]:
    """Resolve a checkpoint path against the fm-benchmarking root.

    Uses relative paths
    Absolute paths and ``None`` pass through unchanged.
    """
    if checkpoint_path is None:
        return None
    p = Path(checkpoint_path)
    if p.is_absolute():
        return str(p)
    return str((REPO_ROOT / p).resolve())


def load_model_config(model_name: str) -> dict:
    path = CONFIG_DIR / "models" / f"{model_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Model config not found: {path}")
    return load_yaml(path)


def parse_dataset_name(dataset_name: str) -> Tuple[str, Optional[str]]:
    """Parse a dataset name that may include a variant suffix.

    Returns (base_name, variant_task) where variant_task is None
    for regular classification datasets.

    Handles:
      - demographics suffixes: _demographics_{age,weight,height}

    Examples:
        'pamap2' -> ('pamap2', None)
        'pamap2_demographics_age' -> ('pamap2', 'age')
    """
    match = re.match(r'^(.+?)_demographics_(\w+)$', dataset_name)
    if match:
        return match.group(1), match.group(2)
    return dataset_name, None


REGRESSION_TASKS = {"age", "weight", "height"}


def get_task_type(dataset_name: str) -> str:
    """
    Returns 'classification' or 'regression'.
    """
    _, demo_task = parse_dataset_name(dataset_name)
    if demo_task and demo_task in REGRESSION_TASKS:
        return "regression"
    return "classification"


def load_dataset_config(dataset_name: str) -> dict:
    """Load a dataset config from configs/datasets/{dataset_name}.yaml.
    """
    base_name = strip_variant_suffix(dataset_name)
    path = CONFIG_DIR / "datasets" / f"{base_name}.yaml"
    if path.exists():
        return load_yaml(path)

    # Try stripping known position suffixes (e.g., realworld2016_chest -> realworld2016)
    for candidate in sorted((CONFIG_DIR / "datasets").glob("*.yaml")):
        cfg = load_yaml(candidate)
        cfg_dataset_name = cfg.get("dataset_name", candidate.stem)
        positions = cfg.get("positions", [])
        for pos in positions:
            if base_name == f"{cfg_dataset_name}_{pos}":
                return cfg
            # Check wrist/forearm alias
            if pos == "forearm" and base_name == f"{cfg_dataset_name}_wrist":
                return cfg
            if pos == "wrist" and base_name == f"{cfg_dataset_name}_forearm":
                return cfg

    raise FileNotFoundError(f"Dataset config not found: {path}")


def load_experiment_config(experiment_name: str) -> dict:
    """Load an experiment config from configs/experiments/{experiment_name}.yaml."""
    path = CONFIG_DIR / "experiments" / f"{experiment_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Experiment config not found: {path}")
    return load_yaml(path)


def load_job_config(job_name: str) -> dict:
    """Load a job config from configs/jobs/{job_name}.yaml."""
    path = CONFIG_DIR / "jobs" / f"{job_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Job config not found: {path}")
    return load_yaml(path)


def extract_fixed_position(dataset_name: str, dataset_cfg: dict) -> Tuple[str, Optional[str]]:
    available_positions = [p for p in dataset_cfg.get("positions", [])]
    # Also check 'wrist' as alias for 'forearm'
    position_aliases = {'wrist': 'forearm', 'forearm': 'wrist'}

    for pos in available_positions:
        if dataset_name.endswith(f"_{pos}"):
            base = dataset_name[:-(len(pos) + 1)]
            return base, pos
    # Check aliases
    for alias, canonical in position_aliases.items():
        if dataset_name.endswith(f"_{alias}") and canonical in available_positions:
            base = dataset_name[:-(len(alias) + 1)]
            return base, alias

    return dataset_name, None


def resolve_dataset_variant(dataset_name: str, model_name: str, dataset_cfg: dict) -> str:
    """Determine the dataset variant name for a model.

    Handles regular, demographic, binary, and position-fixed datasets:
      - 'pamap2' + normwear -> 'pamap2_chest'
      - 'pamap2_demographics_age' + normwear -> 'pamap2_chest_demographics_age'
      - 'wesad' + normwear -> 'wesad_wrist'  (single position, acc-only)

    Args:
        dataset_name: Dataset name, possibly with variant suffix
        model_name: Model name (e.g., "normwear")
        dataset_cfg: Dataset config dict with 'positions' list

    Returns:
        Dataset variant name to use as data path component
    """
    # Check if position is explicitly specified in dataset name
    base_from_pos, fixed_position = extract_fixed_position(dataset_name, dataset_cfg)
    if fixed_position is not None:
        # Position is baked into the name — use it directly, don't resolve by model preference
        return dataset_name

    base_name, variant_task = parse_dataset_name(dataset_name)

    # Always resolve to position variant (ensures acc-only 3-channel data)
    selected_position = resolve_position(base_name, model_name, dataset_cfg)

    if variant_task in ("binary", "multiclass"):
        # e.g., kfall_binary -> kfall_waist_binary
        return f"{base_name}_{selected_position}_{variant_task}"
    elif variant_task:
        # Demographics: e.g., pamap2_demographics_age -> pamap2_chest_demographics_age
        return f"{base_name}_{selected_position}_demographics_{variant_task}"
    return f"{base_name}_{selected_position}"


def read_n_folds(data_path: str) -> int:
    """Read the number of stratified folds (K) baked into a prepped dataset.

    K = max(strat_fold) + 1 from df_memmap.pkl. Returns 10 (single-split
    convention) if the file/column is missing, so callers default to one run.
    """
    import pandas as pd
    p = Path(data_path) / "df_memmap.pkl"
    if not p.exists():
        return 10
    try:
        df = pd.read_pickle(p)
        if "strat_fold" not in df.columns:
            return 10
        return int(df["strat_fold"].max()) + 1
    except Exception:
        return 10


def cv_folds_for(dataset_name: str, model_name: str, experiment_cfg: dict) -> list:
    """Return the list of cv_fold indices to run for a (dataset, model) cell.

    - K >= 10  -> [0]            (single 8:1:1 split; one run)
    - K <  10  -> [0, 1, ..., K-1]  (K-fold CV; one run per held-out test fold)
    """
    model_cfg = load_model_config(model_name)
    dataset_cfg = load_dataset_config(dataset_name)
    dataset_variant = resolve_dataset_variant(dataset_name, model_name, dataset_cfg)
    data_path = f"{resolve_base_path(experiment_cfg.get('data_base_path', ''))}/{dataset_variant}"
    K = read_n_folds(data_path)
    return [0] if K >= 10 else list(range(K))


def compose_run_config(
    dataset_name: str,
    model_name: str,
    eval_mode: str,
    experiment_cfg: dict,
    cv_fold: int = 0,
) -> dict:
    """Compose a complete run configuration for a single experiment.

    Merges model config, dataset config, and experiment-level hyperparams
    into a flat dict with all parameters needed to launch main.py.

    Args:
        dataset_name: Name of the dataset (e.g., "pamap2" or "pamap2_demographics_age")
        model_name: Name of the model (e.g., "normwear")
        eval_mode: Evaluation mode ("frozen_linear", "frozen_query", "full_finetune")
        experiment_cfg: Loaded experiment config dict
        cv_fold: Which fold to hold out as test. Only affects datasets with <10
            subjects (K-fold CV); for >=10-subject datasets the split is fixed
            and cv_fold is carried through but ignored at train time. When the
            dataset is in CV mode the output/prediction paths and tag get a
            ``_fold{cv_fold}`` suffix so folds don't overwrite each other.

    Returns:
        Dict with all run parameters
    """
    model_cfg = load_model_config(model_name)
    dataset_cfg = load_dataset_config(dataset_name)  # auto-strips demographics suffix

    # Resolve dataset variant (e.g., pamap2_chest or pamap2_chest_demographics_age)
    dataset_variant = resolve_dataset_variant(dataset_name, model_name, dataset_cfg)

    # Resolve the sensor position — an explicit position in the dataset name wins
    _, fixed_position = extract_fixed_position(dataset_name, dataset_cfg)
    base_name = strip_variant_suffix(dataset_name)
    if fixed_position is not None:
        base_name, _ = extract_fixed_position(base_name, dataset_cfg)
    selected_position = resolve_position(
        base_name,
        model_name,
        dataset_cfg,
        override_positions=[fixed_position] if fixed_position else None,
    )

    # Determine sampling frequencies
    fs_data = dataset_cfg["sampling_frequency"]
    fs_model = model_cfg.get("sampling_frequency") or fs_data  # baselines use native fs

    # Get shared hyperparams from experiment config, then apply per-model overrides
    # declared in the model yaml's `hyperparameter_overrides` block.
    hparams = dict(experiment_cfg.get("hyperparameters", {}))
    model_overrides = model_cfg.get("hyperparameter_overrides", {}) or {}
    if model_overrides:
        print(f"[{model_name}] applying hyperparameter overrides: {dict(model_overrides)}")
        hparams.update(model_overrides)

    # Determine eval mode flags. Three modes are benchmarked:
    #   frozen_linear -> frozen backbone + single nn.Linear head
    #   frozen_query  -> frozen backbone + non-linear query-attention head
    #   full_finetune -> everything trainable
    if eval_mode not in EVAL_MODES:
        raise ValueError(f"Unknown eval_mode: {eval_mode}. Available: {sorted(EVAL_MODES)}")
    linear_eval = eval_mode in ("frozen_linear", "frozen_query")
    query_attention_head = eval_mode == "frozen_query"

    # Build data path
    data_base_path = resolve_base_path(experiment_cfg.get("data_base_path", ""))
    data_path = f"{data_base_path}/{dataset_variant}"

    n_folds = read_n_folds(data_path)
    is_cv = n_folds < 10
    fold_suffix = f"_fold{cv_fold}" if is_cv else ""

    # Build output and prediction paths
    output_base_path = resolve_base_path(experiment_cfg.get("output_base_path", "./results"))
    output_path = f"{output_base_path}/{dataset_variant}_{model_name}_{eval_mode}{fold_suffix}"

    prediction_base_path = resolve_base_path(
        experiment_cfg.get("prediction_base_path", f"{output_base_path}/predictions"))
    prediction_path = f"{prediction_base_path}/{dataset_variant}_{model_name}_{eval_mode}{fold_suffix}"

    # Resolve early stopping settings per task type
    task_type = get_task_type(dataset_name)
    es_cfg = experiment_cfg.get("early_stopping", {})
    es_enabled = es_cfg.get("enabled", True)
    es_patience = es_cfg.get("patience", 10)

    # New layered format: early_stopping.classification / early_stopping.regression
    if task_type in es_cfg:
        es_monitor = es_cfg[task_type].get("monitor", "macro_auc_agg_val0")
        es_mode = es_cfg[task_type].get("mode", "max")

    return {
        # Identification
        "dataset": dataset_name,
        "dataset_variant": dataset_variant,
        "model": model_name,
        "eval_mode": eval_mode,
        "selected_position": selected_position,

        # Paths
        "data_path": data_path,
        "output_path": output_path,
        "prediction_path": prediction_path,

        # Architecture
        "architecture": model_cfg["model_name"],
        "input_channels": ACC_CHANNELS,
        "channel_names": [f"{selected_position}_acc_{ax}" for ax in ("x", "y", "z")],

        # Sampling frequencies
        "fs_data": fs_data,
        "fs_model": fs_model,

        # Eval mode flags
        "linear_eval": linear_eval,
        "query_attention_head": query_attention_head,

        # Cross-validation fold selection
        "cv_fold": cv_fold,
        "n_folds": n_folds,
        "is_cv": is_cv,

        # Checkpoint
        "checkpoint_path": resolve_checkpoint_path(model_cfg.get("checkpoint_path")),

        # Shared hyperparameters from experiment config
        "epochs": hparams.get("epochs", 100),
        "batch_size": hparams.get("batch_size", 128),
        "lr": hparams.get("lr", 3e-4),
        "optimizer": hparams.get("optimizer", "adam"),
        "weight_decay": hparams.get("weight_decay", 0.01),
        "normalize": hparams.get("normalize", True),
        "amsgrad": hparams.get("amsgrad", False),
        "bootstrap": hparams.get("bootstrap", True),
        "precision": hparams.get("precision", "32"),
        "input_size": model_cfg.get("input_size", DEFAULT_INPUT_SIZE),

        # Early stopping – resolve monitor/mode per task type
        "early_stopping": es_enabled,
        "early_stopping_patience": es_patience,
        "early_stopping_monitor": es_monitor,
        "early_stopping_mode": es_mode,

        # Task type (classification or regression)
        "task_type": task_type,

        # Export predictions
        "export_predictions": experiment_cfg.get("export_predictions", False),

        # MLflow
        "mlflow": experiment_cfg.get("mlflow", False),

        "discriminative_lr_factor": (
            hparams.get("discriminative_lr_factor", None) #0.1)
            if (eval_mode == "full_finetune"
                and model_cfg["model_name"].lower() in FOUNDATION_MODELS)
            else None
        ),
    }
