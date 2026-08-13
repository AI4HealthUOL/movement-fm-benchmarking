#!/usr/bin/env python
"""Generate sensor position comparison table for RealWorld2016.

Reads predictions from sensor_position/predictions/, computes bootstrap rankings
per position, and outputs LaTeX table + Excel file.

Usage:
    python bin/generate_position_report.py
    python bin/generate_position_report.py --pred-dir /path/to/predictions
    python bin/generate_position_report.py --output-dir /path/to/output
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import sys
import os

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_results_report import (
    load_predictions_new_format,
    align_predictions_by_id,
    compute_sequential_statistical_ranks,
    build_table_content,
    get_macro_auroc,
    _find_agg_dir,
)

# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────

DEFAULT_PRED_DIR = "/dss/work/zert4934/FM_EXPERIMENTS/fm-benchmarking/results/sensor_position/predictions"

MODEL_ORDER = [
    "normwear", "unimts", "oxfordssl", "eldernet",
    "tinyhar", "inception1d", "s4", "xresnet1d50",
]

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

POSITION_ORDER = ["chest", "wrist", "head", "shin", "thigh", "upperarm", "waist"]

POSITION_DISPLAY = {
    "chest": "Chest",
    "wrist": "Wrist",
    "head": "Head",
    "shin": "Shin",
    "thigh": "Thigh",
    "upperarm": "Upperarm",
    "waist": "Waist",
}

N_BOOTSTRAP = 1000
STRATEGY = "full_finetune"


# ─────────────────────────────────────────
# Discovery
# ─────────────────────────────────────────

def discover_position_experiments(pred_dir):
    """Discover all position experiments.

    Returns: {position: {model: folder_path}}
    """
    pred_base = Path(pred_dir)
    if not pred_base.exists():
        # Try Windows UNC
        pred_base = Path(pred_dir.replace('/dss/work/', '//dss.hpc.uni-oldenburg.de/work/'))

    experiments = {}

    for folder in sorted(pred_base.iterdir()):
        if not folder.is_dir():
            continue

        name = folder.name
        # Match: realworld2016_{position}_{model}_full_finetune
        if not name.startswith("realworld2016_") or not name.endswith(f"_{STRATEGY}"):
            continue

        middle = name[len("realworld2016_"):-(len(STRATEGY) + 1)]

        for model in MODEL_ORDER:
            if middle.endswith(f"_{model}"):
                position = middle[:-(len(model) + 1)]
                if position not in POSITION_ORDER:
                    continue

                agg_dir = _find_agg_dir(folder)
                if agg_dir is None:
                    continue

                experiments.setdefault(position, {})[model] = folder
                break

    return experiments


# ─────────────────────────────────────────
# Processing
# ─────────────────────────────────────────

def process_position(position, model_folders, n_bootstrap=None):
    """Load predictions, align, bootstrap rank for one position."""
    if n_bootstrap is None:
        n_bootstrap = N_BOOTSTRAP
    result = {"success": False, "position": position}

    # Load predictions
    preds = {}
    for model, folder in model_folders.items():
        agg_dir = _find_agg_dir(folder)
        if agg_dir is None:
            continue
        files = sorted(agg_dir.glob("test_0_epoch_*_*.npz"))
        if not files:
            continue
        preds[model] = load_predictions_new_format(files[-1])

    if not preds:
        return result

    aligned = align_predictions_by_id(preds)
    if not aligned:
        return result

    y_true = next(iter(aligned.values()))["targs"]
    model_preds = {m: v["preds"] for m, v in aligned.items()}

    n_classes = model_preds[next(iter(model_preds))].shape[1]
    ranks, scores, comparisons = compute_sequential_statistical_ranks(
        y_true,
        model_preds,
        score_fn=get_macro_auroc,
        higher_is_better=True,
        score_fn_kwargs={"classes": list(range(n_classes))},
        n_iterations=n_bootstrap,
    )

    if not ranks:
        return result

    # Add position to each comparison
    for c in comparisons:
        c["position"] = position

    table = build_table_content(scores, ranks, higher_is_better=True)

    result["scores"] = scores
    result["ranks"] = ranks
    result["table"] = table
    result["comparisons"] = comparisons
    result["success"] = True
    return result


# ─────────────────────────────────────────
# LaTeX generation
# ─────────────────────────────────────────

def generate_latex_table(all_results, output_file):
    """Generate LaTeX table matching the user's format."""
    header_models = " & ".join([f"\\textbf{{{MODEL_NAMES[m]}}}" for m in MODEL_ORDER])

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"    \centering")
    lines.append(r"    \caption{Macro AUROC by sensor position on RealWorld2016 (full finetune).}")
    lines.append(r"    \label{tab:sensor_position}")
    lines.append(r"    \resizebox{\textwidth}{!}{%")
    lines.append(f"    \\begin{{tabular}}{{l{'c' * len(MODEL_ORDER)}}}")
    lines.append(r"        \toprule")
    lines.append(f"        \\textbf{{Position}} & {header_models}\\\\")
    lines.append(r"        \midrule")

    for position in POSITION_ORDER:
        if position not in all_results:
            continue

        res = all_results[position]
        if not res["success"]:
            continue

        table = res["table"]
        cells = []
        for model in MODEL_ORDER:
            if model not in table:
                cells.append("--")
                continue

            score, style = table[model]
            score_str = f"{score:.3f}"

            if style == "bold_underline":
                cells.append(f"\\textbf{{\\underline{{{score_str}}}}}")
            elif style == "bold":
                cells.append(f"\\textbf{{{score_str}}}")
            else:
                cells.append(score_str)

        pos_name = POSITION_DISPLAY.get(position, position.capitalize())
        line = f"        {pos_name} & {' & '.join(cells)} \\\\"
        lines.append(line)

    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}}")
    lines.append(r"\end{table}")

    latex = "\n".join(lines)

    with open(output_file, "w") as f:
        f.write(latex)

    print(f"\nLaTeX table saved to: {output_file}")
    print("\n" + latex)

    return latex


def generate_excel(all_results, output_file):
    """Save results to Excel."""
    rows = []
    for position in POSITION_ORDER:
        if position not in all_results or not all_results[position]["success"]:
            continue

        res = all_results[position]
        for model in MODEL_ORDER:
            if model not in res["scores"]:
                continue
            rows.append({
                "Position": POSITION_DISPLAY.get(position, position),
                "Model": MODEL_NAMES.get(model, model),
                "Macro_AUROC": res["scores"][model],
                "Rank": res["ranks"][model],
                "Style": res["table"][model][1] if model in res["table"] else "plain",
            })

    df = pd.DataFrame(rows)

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="full_finetune", index=False)

        # Also write a pivot table
        pivot = df.pivot(index="Position", columns="Model", values="Macro_AUROC")
        pivot = pivot[[MODEL_NAMES[m] for m in MODEL_ORDER if MODEL_NAMES[m] in pivot.columns]]
        pivot.to_excel(writer, sheet_name="pivot")

    print(f"Excel saved to: {output_file}")


# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate sensor position comparison report")
    parser.add_argument("--pred-dir", type=str, default=DEFAULT_PRED_DIR,
                        help="Prediction directory")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: results_report_position/)")
    parser.add_argument("--n-bootstrap", type=int, default=None,
                        help=f"Override bootstrap iterations (default: {N_BOOTSTRAP})")
    args = parser.parse_args()

    n_bootstrap = args.n_bootstrap if args.n_bootstrap is not None else N_BOOTSTRAP

    # Output dir
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(os.path.dirname(os.path.abspath(__file__))).parent / "results_report_position"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover
    experiments = discover_position_experiments(args.pred_dir)
    print(f"Found {len(experiments)} positions: {sorted(experiments.keys())}")
    for pos, models in sorted(experiments.items()):
        print(f"  {pos}: {len(models)} models — {sorted(models.keys())}")

    # Process each position
    all_results = {}
    all_comparisons = []
    print(f"\nProcessing {len(experiments)} positions with {n_bootstrap} bootstrap iterations...")

    with ProcessPoolExecutor(max_workers=min(len(experiments), 16)) as ex:
        futures = {
            ex.submit(process_position, pos, models, n_bootstrap): pos
            for pos, models in experiments.items()
        }
        for f in tqdm(as_completed(futures), total=len(futures), desc="Positions"):
            pos = futures[f]
            try:
                res = f.result()
                all_results[pos] = res
                if res["success"]:
                    scores_str = ", ".join(
                        f"{MODEL_NAMES.get(m, m)}={s:.3f}"
                        for m, s in sorted(res["scores"].items())
                    )
                    print(f"  {pos}: {scores_str}")
                    all_comparisons.extend(res.get("comparisons", []))
                else:
                    print(f"  {pos}: FAILED")
            except Exception as e:
                print(f"  {pos}: ERROR — {e}")
                all_results[pos] = {"success": False}

    # Generate outputs
    excel_file = str(output_dir / "sensor_position_comparison.xlsx")
    latex_file = str(output_dir / "sensor_position_table.tex")

    generate_excel(all_results, excel_file)
    generate_latex_table(all_results, latex_file)

    # Save bootstrap comparisons CSV
    if all_comparisons:
        comp_df = pd.DataFrame(all_comparisons)
        comp_csv = str(output_dir / "bootstrap_comparisons.csv")
        comp_df.to_csv(comp_csv, index=False)
        print(f"Bootstrap comparisons saved to: {comp_csv} ({len(comp_df)} comparisons)")

    print(f"\nDone! All outputs in: {output_dir}")


if __name__ == "__main__":
    main()
