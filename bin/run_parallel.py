#!/usr/bin/env python3
"""
GPU-parallel experiment launcher for interactive srun sessions.

Runs experiments from a config across N GPUs in parallel. Each GPU processes
one experiment at a time from a shared queue.

Usage (inside a tmux + srun session with 2 GPUs):
    srun --partition=mpcg_smds.p --cpus-per-task=16 --mem=512G --gres=gpu:2 --time=96:00:00 --pty bash
    conda activate lightning3
    cd /dss/work/zert4934/FM_EXPERIMENTS/fm-benchmarking/code
    python bin/run_parallel.py --experiment full_benchmark --gpus 2

    # Dry run to see all commands:
    python bin/run_parallel.py --experiment full_benchmark --gpus 2 --dry-run

    # Resume (skip already-completed experiments):
    python bin/run_parallel.py --experiment full_benchmark --gpus 2 --resume
"""

import argparse
import subprocess
import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add code/ to path
CODE_DIR = str(Path(__file__).parent.parent)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config_loader import load_experiment_config, compose_run_config, cv_folds_for
from bin.run_experiment import build_cli_command, build_experiment_matrix


# Per-cell wall-clock timeout (seconds). Default 24h — a single model training
# (early-stop patience=30, 100-epoch ceiling) should finish well within this even
# for the heaviest full_finetune cells (e.g. capture24). Override with the
# PARALLEL_CELL_TIMEOUT env var if needed.
CELL_TIMEOUT_S = int(os.environ.get("PARALLEL_CELL_TIMEOUT", 72 * 3600))


def run_on_gpu(gpu_id, cmd, tag, code_dir, log_dir):
    """Run a single experiment on a specific GPU. Called in a subprocess."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    log_file = log_dir / f"{tag}.log"

    start = datetime.now()
    print(f"  [GPU {gpu_id}] START  {tag}  ({start.strftime('%H:%M:%S')})")

    try:
        with open(log_file, "w") as f:
            f.write(f"Tag: {tag}\n")
            f.write(f"GPU: {gpu_id}\n")
            f.write(f"Started: {start.isoformat()}\n")
            f.write(f"Command: {' '.join(cmd)}\n")
            f.write("=" * 70 + "\n\n")
            f.flush()

            process = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=code_dir,
                timeout=CELL_TIMEOUT_S,  # per-cell wall-clock cap (default 24h)
            )

            end = datetime.now()
            elapsed = end - start
            f.write(f"\n{'=' * 70}\n")
            f.write(f"Finished: {end.isoformat()}\n")
            f.write(f"Elapsed: {elapsed}\n")
            f.write(f"Exit code: {process.returncode}\n")

        status = "SUCCESS" if process.returncode == 0 else "FAILED"
        print(f"  [GPU {gpu_id}] {status} {tag}  (elapsed: {elapsed})")

        return {
            "tag": tag,
            "gpu_id": gpu_id,
            "exit_code": process.returncode,
            "elapsed_seconds": elapsed.total_seconds(),
            "success": process.returncode == 0,
        }

    except subprocess.TimeoutExpired:
        print(f"  [GPU {gpu_id}] TIMEOUT {tag} (>{CELL_TIMEOUT_S/3600:.0f}h)")
        return {
            "tag": tag,
            "gpu_id": gpu_id,
            "exit_code": -1,
            "elapsed_seconds": CELL_TIMEOUT_S,
            "success": False,
        }
    except Exception as e:
        print(f"  [GPU {gpu_id}] ERROR {tag}: {e}")
        return {
            "tag": tag,
            "gpu_id": gpu_id,
            "exit_code": -1,
            "elapsed_seconds": 0,
            "success": False,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Run FM-benchmark experiments in parallel across GPUs"
    )
    parser.add_argument("--experiment", required=True, help="Experiment config name")
    parser.add_argument("--gpus", type=int, default=2, help="Number of GPUs (default: 2)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument("--resume", action="store_true",
                        help="Skip experiments that already have results")
    parser.add_argument("--filter", type=str, default=None,
                        help="Only run experiments whose tag contains this substring (e.g. 'realworld2016')")
    parser.add_argument("--models", type=str, nargs="+", default=None,
                        help="Only run these models (e.g. --models normwear unimts oxfordssl eldernet)")
    parser.add_argument("--eval-mode", type=str, default=None,
                        choices=["frozen_linear", "frozen_query", "full_finetune"],
                        help="Only run this evaluation mode")
    parser.add_argument("--fm-only", action="store_true",
                        help="Only run foundation models (exclude baselines)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override output base path (results go here instead of config default)")
    args = parser.parse_args()

    exp_cfg = load_experiment_config(args.experiment)

    # Override output/prediction paths if --output-dir specified
    if args.output_dir:
        exp_cfg["output_base_path"] = args.output_dir
        exp_cfg["prediction_base_path"] = os.path.join(args.output_dir, "predictions")
    experiments = build_experiment_matrix(exp_cfg)

    print(f"{'=' * 70}")
    print(f"  Experiment:  {exp_cfg['experiment_name']}")
    print(f"  Description: {exp_cfg.get('description', '')}")
    print(f"  GPUs:        {args.gpus}")
    print(f"  Cells:       {len(experiments)} (dataset x model x eval_mode, pre-CV)")
    print(f"  Started:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 70}")

    # Build all commands, expanding each cell over the cv_folds it needs
    # (1 for >=10-subject datasets, K for <10-subject CV datasets).
    jobs = []
    for dataset, model, eval_mode in experiments:
        for cv_fold in cv_folds_for(dataset, model, exp_cfg):
            run_config = compose_run_config(dataset, model, eval_mode, exp_cfg, cv_fold=cv_fold)
            cmd = build_cli_command(run_config)
            # Tag carries the fold suffix only in CV mode so big-dataset tags
            # (and their result dirs) stay unchanged.
            fold_sfx = f"_fold{cv_fold}" if run_config.get("is_cv") else ""
            tag = f"{run_config['dataset_variant']}_{model}_{eval_mode}{fold_sfx}"
            task_type = run_config.get("task_type", "classification")
            es_monitor = run_config.get("early_stopping_monitor", "macro_auc_agg_val0")
            jobs.append({
                "cmd": cmd,
                "tag": tag,
                "dataset": dataset,
                "model": model,
                "eval_mode": eval_mode,
                "cv_fold": cv_fold,
                "output_path": run_config["output_path"],
                "task_type": task_type,
                "es_monitor": es_monitor,
            })

    # Total runs AFTER cv-fold expansion (the real GPU-job count).
    n_fold_runs = sum("_fold" in j["tag"] for j in jobs)
    print(f"  Runs (CV-expanded): {len(jobs)}  "
          f"({n_fold_runs} are CV folds of small datasets)")

    # Filter: only run experiments matching substring
    if args.filter:
        jobs = [j for j in jobs if args.filter in j["tag"]]
        print(f"  Filter '{args.filter}': {len(jobs)} matching experiments")

    # Filter: only specific models
    if args.models:
        model_set = set(args.models)
        jobs = [j for j in jobs if j["model"] in model_set]
        print(f"  Models {args.models}: {len(jobs)} matching experiments")

    # Filter: only specific eval mode
    if args.eval_mode:
        jobs = [j for j in jobs if j["eval_mode"] == args.eval_mode]
        print(f"  Eval mode '{args.eval_mode}': {len(jobs)} matching experiments")

    # Filter: FM-only (exclude baselines)
    if args.fm_only:
        baseline_models = set(exp_cfg.get("baseline_models", []))
        jobs = [j for j in jobs if j["model"] not in baseline_models]
        print(f"  FM-only: {len(jobs)} experiments (excluded baselines: {baseline_models})")

    # Resume: skip completed experiments by checking for existing predictions
    if args.resume:
        original_count = len(jobs)
        prediction_base = exp_cfg.get("prediction_base_path", "")
        if prediction_base:
            pred_dir = Path(prediction_base)
            completed_tags = set()
            if pred_dir.exists():
                completed_tags = {d.name for d in pred_dir.iterdir() if d.is_dir()}
            # Also check results.json for additional completed tags
            completed_tags |= _load_completed_tags(
                Path(CODE_DIR) / "logs" / args.experiment / "results.json"
            )
        else:
            completed_tags = _load_completed_tags(
                Path(CODE_DIR) / "logs" / args.experiment / "results.json"
            )
        if completed_tags:
            jobs = [j for j in jobs if j["tag"] not in completed_tags]
            skipped = original_count - len(jobs)
            print(f"  Resuming: skipping {skipped} completed (from predictions + results.json), {len(jobs)} remaining")
        else:
            print(f"  Resume: no previous results found, running all {len(jobs)} experiments")

    if args.dry_run:
        for i, job in enumerate(jobs, 1):
            print(f"\n[{i}/{len(jobs)}] {job['tag']}  (task: {job['task_type']}, ES: {job['es_monitor']})")
            print(f"  {' '.join(job['cmd'])}")
        print(f"\nTotal: {len(jobs)} experiments across {args.gpus} GPUs")
        return

    if not jobs:
        print("All experiments already completed!")
        return

    # Create log directory
    log_dir = Path(CODE_DIR) / "logs" / args.experiment
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create output directories
    for job in jobs:
        os.makedirs(job["output_path"], exist_ok=True)

    # Run experiments in parallel across GPUs
    results = []
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=args.gpus) as executor:
        futures = {}
        job_queue = list(jobs)
        gpu_pool = list(range(args.gpus))

        # Submit initial batch (one per GPU)
        for gpu_id in gpu_pool[:len(job_queue)]:
            job = job_queue.pop(0)
            idx = len(results) + len(futures) + 1
            print(f"\n[{idx}/{len(jobs)}] Submitting: {job['tag']} -> GPU {gpu_id}")
            future = executor.submit(
                run_on_gpu, gpu_id, job["cmd"], job["tag"], CODE_DIR, log_dir
            )
            futures[future] = gpu_id

        # Process completions and submit next jobs
        while futures:
            done_futures = []
            for future in as_completed(futures):
                gpu_id = futures[future]
                result = future.result()
                results.append(result)
                done_futures.append(future)

                # Submit next job on the freed GPU
                if job_queue:
                    job = job_queue.pop(0)
                    idx = len(results) + len(futures) - len(done_futures) + 1
                    print(f"\n[{idx}/{len(jobs)}] Submitting: {job['tag']} -> GPU {gpu_id}")
                    new_future = executor.submit(
                        run_on_gpu, gpu_id, job["cmd"], job["tag"], CODE_DIR, log_dir
                    )
                    futures[new_future] = gpu_id

            for f in done_futures:
                del futures[f]

    # Summary
    elapsed_total = time.time() - start_time
    passed = sum(1 for r in results if r["success"])
    failed = [r for r in results if not r["success"]]

    print(f"\n{'=' * 70}")
    print(f"  EXPERIMENT SUMMARY: {args.experiment}")
    print(f"{'=' * 70}")
    print(f"  Passed:  {passed}/{len(results)}")
    print(f"  Failed:  {len(failed)}/{len(results)}")
    print(f"  Total time: {elapsed_total / 3600:.1f} hours")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if failed:
        print(f"\n  Failed experiments:")
        for r in failed:
            print(f"    {r['tag']}  (exit code: {r['exit_code']})")

    # Save results to JSON
    results_path = log_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {results_path}")


def _load_completed_tags(results_json_path):
    """Load tags of successfully completed experiments from a previous results.json."""
    results_path = Path(results_json_path)
    if not results_path.exists():
        return set()
    try:
        with open(results_path) as f:
            results = json.load(f)
        return {r["tag"] for r in results if r.get("success", False)}
    except (json.JSONDecodeError, KeyError) as e:
        print(f"  Warning: could not parse {results_path}: {e}")
        return set()


if __name__ == "__main__":
    main()
