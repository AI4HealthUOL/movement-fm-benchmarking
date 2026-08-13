#!/usr/bin/env python3
"""
Usage:
    # Run a full experiment suite from config
    python bin/run_experiment.py --experiment full_benchmark

    # Run a single (dataset, model, eval_mode) combination
    python bin/run_experiment.py --dataset pamap2 --model normwear --eval-mode frozen_linear

    # Dry run (print commands without executing)
    python bin/run_experiment.py --experiment full_benchmark --dry-run

    # Generate SLURM array job files
    python bin/run_experiment.py --experiment full_benchmark --slurm
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime

# Add code/ to path so we can import config_loader
CODE_DIR = str(Path(__file__).parent.parent)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config_loader import (
    load_experiment_config,
    load_job_config,
    compose_run_config,
    load_model_config,
    cv_folds_for,
)


def build_cli_command(run_config: dict) -> list:
    """Convert a run config dict into a CLI command for main.py."""
    cmd = [
        "python", "main.py",
        "--data", run_config["data_path"],
        "--architecture", run_config["architecture"],
        "--epochs", str(run_config["epochs"]),
        "--lr", str(run_config["lr"]),
        # Optimizer + weight-decay come from the experiment YAML plus any
        # per-model hyperparameter_overrides; they must be passed explicitly or
        # every cell silently inherits the CLI default (adam, wd=1e-3).
        "--optimizer", str(run_config["optimizer"]),
        "--weight-decay", str(run_config["weight_decay"]),
        "--batch-size", str(run_config["batch_size"]),
        "--input-size", str(run_config["input_size"]),
        "--input-channels", str(run_config["input_channels"]),
        "--fs-data", str(run_config["fs_data"]),
        "--fs-model", str(run_config["fs_model"]),
        "--finetune-dataset", run_config["dataset_variant"],
        "--modality", "movement",
        "--precision", str(run_config["precision"]),
        "--cv-fold", str(run_config.get("cv_fold", 0)),
        "--output-path", run_config["output_path"],
        "--metadata", f"{run_config['dataset_variant']}_{run_config['model']}_{run_config['eval_mode']}",
    ]

    # Checkpoint (correct flag name: --pretrained)
    if run_config.get("checkpoint_path"):
        cmd.extend(["--pretrained", run_config["checkpoint_path"]])

    # Evaluation mode flags
    if run_config.get("linear_eval"):
        cmd.append("--linear-eval")
    if run_config.get("query_attention_head"):
        cmd.append("--query-attention-head")

    # Optional flags
    if run_config.get("normalize"):
        cmd.append("--normalize")
    if run_config.get("bootstrap"):
        cmd.append("--bootstrap")
    if run_config.get("amsgrad"):
        cmd.append("--amsgrad")
    cw_mode = run_config.get("class_weights", "none")
    if cw_mode and cw_mode != "none":
        cmd.extend(["--class-weights", cw_mode])

    # Early stopping with task-type-aware monitor/mode (optional; off by default now)
    if run_config.get("early_stopping"):
        cmd.extend([
            "--early-stopping",
            "--early-stopping-patience", str(run_config.get("early_stopping_patience", 10)),
            "--early-stopping-monitor", run_config.get("early_stopping_monitor", "macro_auc_agg_val0"),
            "--early-stopping-mode", run_config.get("early_stopping_mode", "max"),
        ])

    cmd.extend([
        "--checkpoint-monitor", run_config.get("early_stopping_monitor", "macro_auc_agg_val0"),
        "--checkpoint-mode", run_config.get("early_stopping_mode", "max"),
    ])

    # Export predictions
    if run_config.get("export_predictions"):
        cmd.extend([
            "--export-predictions",
            "--prediction-path", run_config.get("prediction_path", run_config["output_path"]),
        ])

    if run_config.get("mlflow"):
        cmd.append("--mlflow")

    # Discriminative learning rates for FM full finetune
    if run_config.get("discriminative_lr_factor"):
        cmd.extend(["--discriminative-lr-factor", str(run_config["discriminative_lr_factor"])])

    cmd.extend(["--refresh-rate", "10"])

    return cmd


def build_experiment_matrix(exp_cfg: dict) -> list:
    """Build the full experiment matrix, skipping baselines for frozen modes.

    Foundation models run all three eval modes (frozen_linear, frozen_query,
    full_finetune). Baseline models (no pretrained backbone) only run
    full_finetune.

    Returns:
        List of (dataset, model, eval_mode) tuples
    """
    baseline_models = set(exp_cfg.get("baseline_models", []))
    experiments = []

    for dataset in exp_cfg["datasets"]:
        for model in exp_cfg["models"]:
            is_baseline = model in baseline_models
            for eval_mode in exp_cfg["evaluation_modes"]:
                # Skip frozen modes for baselines
                if is_baseline and eval_mode != "full_finetune":
                    continue
                experiments.append((dataset, model, eval_mode))

    return experiments


def run_single(dataset, model, eval_mode, experiment_cfg, dry_run=False, cv_fold=0):
    """Run a single experiment (one cv_fold)."""
    run_config = compose_run_config(dataset, model, eval_mode, experiment_cfg, cv_fold=cv_fold)

    cmd = build_cli_command(run_config)

    tag = f"{run_config['dataset_variant']}_{model}_{eval_mode}"
    task_type = run_config.get("task_type", "classification")
    es_monitor = run_config.get("early_stopping_monitor", "macro_auc_agg_val0")

    print(f"\n{'=' * 70}")
    print(f"  Dataset:    {dataset} -> {run_config['dataset_variant']}")
    print(f"  Model:      {model} (fs_model={run_config['fs_model']} Hz)")
    print(f"  Eval mode:  {eval_mode}")
    print(f"  Task type:  {task_type}")
    print(f"  Position:   {run_config['selected_position']}")
    print(f"  Channels:   {run_config['input_channels']} ({', '.join(run_config['channel_names'])})")
    print(f"  ES monitor: {es_monitor} ({run_config.get('early_stopping_mode', 'max')})")
    print(f"  Output:     {run_config['output_path']}")
    print(f"{'=' * 70}")

    if dry_run:
        print(f"  [DRY RUN] {' '.join(cmd)}")
        return True

    # Create output directory
    os.makedirs(run_config["output_path"], exist_ok=True)
    if run_config.get("prediction_path"):
        os.makedirs(run_config["prediction_path"], exist_ok=True)

    try:
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, universal_newlines=True,
            cwd=CODE_DIR,
        )

        stdout_lines = []
        while True:
            output = process.stdout.readline()
            if output == "" and process.poll() is not None:
                break
            if output:
                stdout_lines.append(output.strip())
                line = output.strip()
                # Show key log lines
                if any(kw in line.lower() for kw in [
                    "epoch", "validation", "testing", "error", "warning",
                    "failed", "exception", "traceback", "macro_auc", "mae",
                ]):
                    print(f"  {line}")

        return_code = process.wait()

        if return_code == 0:
            print(f"  -> SUCCESS: {tag}")
            return True
        else:
            print(f"  -> FAILED (exit {return_code}): {tag}")
            log_path = Path(run_config["output_path"]) / "failed_output.log"
            with open(log_path, "w") as f:
                f.write("\n".join(stdout_lines))
            return False

    except Exception as e:
        print(f"  -> ERROR: {e}")
        return False


def run_experiment(experiment_name, job_name=None, dry_run=False):
    """Run all combinations from an experiment config (cv_folds expanded)."""
    exp_cfg = load_experiment_config(experiment_name)

    experiments = build_experiment_matrix(exp_cfg)

    expanded = []
    for dataset, model, eval_mode in experiments:
        for cv_fold in cv_folds_for(dataset, model, exp_cfg):
            expanded.append((dataset, model, eval_mode, cv_fold))

    print(f"Experiment: {exp_cfg['experiment_name']}")
    print(f"Description: {exp_cfg.get('description', '')}")
    print(f"Cells: {len(experiments)}  ->  runs (cv-expanded): {len(expanded)}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if job_name:
        job_cfg = load_job_config(job_name)
        print(f"Job config: {job_cfg}")

    results = []
    for i, (dataset, model, eval_mode, cv_fold) in enumerate(expanded, 1):
        print(f"\n[{i}/{len(expanded)}]")
        success = run_single(dataset, model, eval_mode, exp_cfg, dry_run, cv_fold=cv_fold)
        results.append({
            "dataset": dataset,
            "model": model,
            "eval_mode": eval_mode,
            "cv_fold": cv_fold,
            "success": success,
        })

    # Print summary
    print(f"\n{'=' * 70}")
    print(f"EXPERIMENT SUMMARY: {experiment_name}")
    print(f"{'=' * 70}")

    passed = sum(1 for r in results if r["success"])
    print(f"Passed: {passed}/{len(results)}")

    if passed < len(results):
        print("\nFailed experiments:")
        for r in results:
            if not r["success"]:
                print(f"  {r['dataset']} | {r['model']} | {r['eval_mode']}")

    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    return results


def generate_slurm(experiment_name, job_name="gpu_standard"):
    """Generate SLURM array job files for the experiment.

    Creates:
      - commands.txt: one CLI command per line (one per experiment)
      - submit_array.sh: SLURM batch script using array jobs
    """
    exp_cfg = load_experiment_config(experiment_name)
    job_cfg = load_job_config(job_name)
    slurm = job_cfg.get("slurm", {})
    env = job_cfg.get("environment", {})

    experiments = build_experiment_matrix(exp_cfg)

    # Output directory for SLURM files
    slurm_dir = Path(CODE_DIR) / "slurm" / experiment_name
    slurm_dir.mkdir(parents=True, exist_ok=True)

    # Write commands file (one command per line)
    commands_path = slurm_dir / "commands.txt"
    tags = []
    with open(commands_path, "w") as f:
        for dataset, model, eval_mode in experiments:
            for cv_fold in cv_folds_for(dataset, model, exp_cfg):
                run_config = compose_run_config(dataset, model, eval_mode, exp_cfg, cv_fold=cv_fold)
                cmd = build_cli_command(run_config)
                fold_sfx = f"_fold{cv_fold}" if run_config.get("is_cv") else ""
                tag = f"{run_config['dataset_variant']}_{model}_{eval_mode}{fold_sfx}"
                tags.append(tag)
                f.write(" ".join(cmd) + "\n")

    # Write tags file (for log naming)
    tags_path = slurm_dir / "tags.txt"
    with open(tags_path, "w") as f:
        for tag in tags:
            f.write(tag + "\n")

    n_jobs = len(experiments)

    # SLURM job name + log directory (configurable via the job yaml).
    #   slurm.job_name : base name; the experiment is appended. Default fm-bench.
    #   slurm.log_dir  : where %x_%A_%a.{out,err} land. Default slurm/<exp>/logs.
    job_name = f"{slurm.get('job_name', 'fm-bench')}_{experiment_name}"
    log_dir = slurm.get("log_dir", f"{slurm_dir}/logs")
    # %x=job name, %A=array job id, %a=array task id -> unique per task.
    out_pat = f"{log_dir}/%x_%A_%a.out"
    err_pat = f"{log_dir}/%x_%A_%a.err"

    # Write SLURM submission script
    submit_path = slurm_dir / "submit_array.sh"
    with open(submit_path, "w") as f:
        f.write(f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={slurm.get('partition', 'aihg.p')}
#SBATCH --gres=gpu:{slurm.get('gpus', 1)}
#SBATCH --cpus-per-task={slurm.get('cpus_per_task', 8)}
#SBATCH --mem={slurm.get('memory', '64G')}
#SBATCH --time={slurm.get('time', '24:00:00')}
#SBATCH --nodes={slurm.get('nodes', 1)}
#SBATCH --array=1-{n_jobs}
#SBATCH --output={out_pat}
#SBATCH --error={err_pat}

# ── Environment ──
module load Mamba
module load CUDA
conda activate {env.get('conda_env', 'lightning3')}

export PYTHONPATH="{CODE_DIR}:$PYTHONPATH"
cd {CODE_DIR}

# ── Pick command for this array task ──
COMMANDS_FILE="{commands_path}"
TAGS_FILE="{tags_path}"

CMD=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" "$COMMANDS_FILE")
TAG=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" "$TAGS_FILE")

echo "====================================================="
echo "SLURM Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Experiment tag:      $TAG"
echo "Node:                $(hostname)"
echo "GPU:                 $CUDA_VISIBLE_DEVICES"
echo "Started:             $(date)"
echo "====================================================="
echo "Command: $CMD"
echo "====================================================="

# ── Run ──
eval $CMD
EXIT_CODE=$?

echo "====================================================="
echo "Finished:            $(date)"
echo "Exit code:           $EXIT_CODE"
echo "====================================================="

exit $EXIT_CODE
""")

    # Create the log directory (default or custom).
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    print(f"SLURM files generated in: {slurm_dir}")
    print(f"  job-name:        {job_name}")
    print(f"  logs:            {log_dir}/%x_%A_%a.{{out,err}}")
    print(f"  commands.txt:    {n_jobs} commands")
    print(f"  tags.txt:        {n_jobs} tags")
    print(f"  submit_array.sh: SLURM array job [1-{n_jobs}]")
    print(f"\nTo submit:")
    print(f"  sbatch {submit_path}")
    print(f"\nTo submit a subset (e.g., experiments 1-10):")
    print(f"  sbatch --array=1-10 {submit_path}")

    return str(submit_path)


def main():
    parser = argparse.ArgumentParser(description="FM-benchmarking experiment runner")
    parser.add_argument("--experiment", type=str, help="Experiment config name (e.g., 'full_benchmark')")
    parser.add_argument("--dataset", type=str, help="Single dataset name")
    parser.add_argument("--model", type=str, help="Single model name")
    parser.add_argument("--eval-mode", type=str, help="Evaluation mode")
    parser.add_argument("--cv-fold", type=int, default=None,
                        help="(single-cell mode) pin one cv_fold; omit to run all folds "
                             "the dataset needs (1 for >=10-subject datasets, K for CV).")
    parser.add_argument("--job", type=str, default="gpu_standard", help="Job config name (for SLURM settings)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    parser.add_argument("--slurm", action="store_true", help="Generate SLURM array job files instead of running")
    args = parser.parse_args()

    single_cell_args = (args.dataset, args.model, args.eval_mode)
    if args.experiment and any(single_cell_args):
        parser.error(
            "Use either --experiment (full matrix) OR "
            "(--dataset, --model, --eval-mode) for a single cell — not both."
        )

    if args.experiment:
        if args.slurm:
            generate_slurm(args.experiment, args.job)
        else:
            run_experiment(args.experiment, args.job, args.dry_run)
    elif args.dataset and args.model and args.eval_mode:
        # For single runs, create a minimal experiment config
        exp_cfg = {
            "hyperparameters": {
                "epochs": 100,
                "batch_size": 128,
                "lr": 3e-4,
                "optimizer": "adam",
                "weight_decay": 0.01,
                "normalize": False,
                "bootstrap": True,
                "precision": "32",
            },
            "early_stopping": {
                "enabled": False,
                "patience": 30,
                "classification": {"monitor": "macro_auc_agg_val0", "mode": "max"},
                "regression": {"monitor": "mae_agg_val0", "mode": "min"},
            },
            "export_predictions": True,
            "data_base_path": "datasets/fm_movement_data/processed_data",
            "output_base_path": "results",
            "prediction_base_path": "results/predictions",
            "mlflow": False,
        }

        if args.cv_fold is not None:
            folds = [args.cv_fold]
        else:
            folds = cv_folds_for(args.dataset, args.model, exp_cfg)
        for cv_fold in folds:
            run_single(args.dataset, args.model, args.eval_mode, exp_cfg,
                       args.dry_run, cv_fold=cv_fold)
    else:
        parser.error("Provide either --experiment or (--dataset, --model, --eval-mode)")


if __name__ == "__main__":
    main()
