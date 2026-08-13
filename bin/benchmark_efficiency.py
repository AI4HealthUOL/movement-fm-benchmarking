#!/usr/bin/env python
"""Computational-efficiency benchmark for baselines and foundation models.

Reconstructs the model-efficiency table (params, GFLOPs, peak GPU memory,
throughput, latency) by rebuilding each model through the *exact* construction
path used in training (``Main_Lite_Movement``), so the measured model — including
the FM-specific ``fs_model`` overrides and the real pretrained checkpoints — is
identical to what the experiments train.

Methodology (mirrors the paper's method section):
  - Hardware     : single GPU (paper used an NVIDIA L40S), PyTorch profiler.
  - GFLOPs       : torch.profiler.profile(with_flops=True); forward (F) summed
                   from a forward-only pass, backward (B) = (fwd+bwd) - F.
                   Measured in train mode at --flop-batch (default 2, required
                   for train-mode BatchNorm / cuDNN-LSTM backward) and reported
                   per-sample, so the value is batch-independent.
  - Throughput / latency / peak GPU memory:
                   sampled over --iters inference iterations (default 100) at
                   --batch-size (default 64), with torch.cuda.synchronize()
                   before timing. Throughput = samples/s, latency = ms/sample
                   (reciprocal per sample), peak memory = max_memory_allocated.

Sampling frequency convention:
  - Foundation models use their pretraining fs (NormWear 65, UniMTS 20,
    OxfordSSL 30, ElderNet 30) — applied automatically by the model wrappers.
  - Baselines use the native dataset fs (``--baseline-fs``, default 100 Hz).
The input window length (seconds) is read from each model's config yaml, so the
sequence length is ``round(input_size_s * fs_model)`` per model.

Usage:
    # all models, GPU 0 (paper defaults: batch 64, 100 iters)
    python bin/benchmark_efficiency.py --gpu 0

    # subset, custom timing budget
    python bin/benchmark_efficiency.py --models normwear oxfordssl s4 \
        --batch-size 64 --iters 100 --warmup 20

    # skip backward FLOPs (faster / avoids OOM on small GPUs)
    python bin/benchmark_efficiency.py --no-backward
"""

import argparse
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Make the fm-benchmarking code root importable (bin/ -> code root).
CODE_DIR = str(Path(__file__).resolve().parent.parent)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config_loader import load_model_config
from lite.movement import Main_Lite_Movement


# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────

# FMs first, then baselines — matches the table layout (midrule between groups).
FM_MODELS = ["normwear", "unimts", "oxfordssl", "eldernet"]
BASELINE_MODELS = ["tinyhar", "inception1d", "s4", "xresnet1d50"]
DEFAULT_MODELS = FM_MODELS + BASELINE_MODELS

# Architecture string passed to Main_Lite_Movement for each config key.
ARCH = {
    "normwear": "normwear",
    "unimts": "unimts",
    "oxfordssl": "oxfordssl",
    "eldernet": "eldernet",
    "tinyhar": "tinyhar",
    "inception1d": "inception1d",
    "s4": "s4",
    "xresnet1d50": "xresnet1d50",
}

DISPLAY_NAME = {
    "normwear": "NormWear",
    "unimts": "UniMTS",
    "oxfordssl": "Oxford SSL",
    "eldernet": "ElderNet",
    "tinyhar": "TinyHAR",
    "inception1d": "Inception1D",
    "s4": "S4",
    "xresnet1d50": "XResNet1D",
}

# Synthetic task used purely to size the classification head. realworld2016 -> 8
# classes via Main_Lite_Movement's dataset-name branch; head size is negligible
# for the cost metrics, so the exact value does not matter.
DUMMY_FINETUNE_DATASET = "realworld2016_wrist"


# ─────────────────────────────────────────
# Model construction
# ─────────────────────────────────────────

def build_model(model_key, channels, baseline_fs):
    """Rebuild a model through the real training path and return (net, fs_model, seq_len).

    The FM wrappers override ``hparams.fs_model`` to their pretraining frequency
    during construction, so we read it back *after* building to get the true fs.
    """
    mcfg = load_model_config(model_key)
    input_size_s = mcfg.get("input_size", 6)
    # FMs override fs internally; seed fs_model from the config (or baseline_fs).
    seed_fs = mcfg.get("sampling_frequency") or baseline_fs

    hparams = Namespace(
        architecture=ARCH[model_key],
        finetune_dataset=DUMMY_FINETUNE_DATASET,
        input_size=float(input_size_s),
        fs_data=float(baseline_fs),
        fs_model=float(seed_fs),
        input_channels=int(channels),
        num_classes=None,
        data="",                 # no dataset -> skip lbl_itos.pkl override
        lr=3e-4,                 # required by Main_Lite base __init__
        # full_finetune: leave linear_eval/query/progressive off so backward
        # exercises the whole network.
        linear_eval=False,
        query_attention_head=False,
        finetuning_mode=None,
    )

    lit = Main_Lite_Movement(hparams)
    net = lit.model
    fs_model = float(lit.hparams.fs_model)   # post-override (true fs the model runs at)
    seq_len = int(round(float(input_size_s) * fs_model))
    return net, fs_model, seq_len


def _forward_out(net, x):
    """Run a forward pass and reduce the output to a single tensor (for backward)."""
    out = net(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out


# ─────────────────────────────────────────
# Measurements
# ─────────────────────────────────────────

def _profiler_activities(device):
    from torch.profiler import ProfilerActivity
    acts = [ProfilerActivity.CPU]
    if device.type == "cuda":
        acts.append(ProfilerActivity.CUDA)
    return acts


def _sum_flops(prof):
    """Sum the per-op FLOPs the profiler attributed (None/0 ops ignored)."""
    return sum((evt.flops or 0) for evt in prof.key_averages())


def count_flops(net, x, device, do_backward):
    """Return per-sample (forward_gflops, backward_gflops) via torch.profiler.

    Measured in train() mode at batch = x.shape[0] (must be >= 2), because:
      - cuDNN RNNs (TinyHAR's LSTM) can only run backward in training mode, and
      - train-mode BatchNorm requires more than 1 sample per channel.
    FLOPs scale linearly with batch, so we divide by the batch to report a
    batch-independent per-sample figure (equal to a single-sample forward).
    Backward FLOPs = total(fwd+bwd) - forward. Returns NaN for any value that
    can't be measured (profiler unavailable, or OOM on the backward pass).
    """
    try:
        from torch.profiler import profile
    except Exception as e:
        print(f"  [flops] torch.profiler unavailable ({e}); skipping FLOP count")
        return float("nan"), float("nan")

    acts = _profiler_activities(device)
    batch = max(int(x.shape[0]), 1)

    net.train()
    for p in net.parameters():
        p.requires_grad_(True)

    # Forward FLOPs (no grad needed for the forward-only count).
    fwd = float("nan")
    try:
        with torch.no_grad():
            with profile(activities=acts, with_flops=True) as prof:
                _forward_out(net, x)
        fwd = _sum_flops(prof) / 1e9 / batch
    except Exception as e:
        print(f"  [flops] forward count failed: {e}")

    if not do_backward:
        net.eval()
        return fwd, float("nan")

    # Forward+backward FLOPs (grad enabled, all params trainable, train mode).
    bwd = float("nan")
    try:
        with profile(activities=acts, with_flops=True) as prof:
            out = _forward_out(net, x)
            loss = out.float().pow(2).mean()
            loss.backward()
        total = _sum_flops(prof) / 1e9 / batch
        bwd = max(total - fwd, 0.0) if not np.isnan(fwd) else float("nan")
        net.zero_grad(set_to_none=True)
    except RuntimeError as e:
        print(f"  [flops] backward count failed ({str(e)[:120]}); reporting NaN")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    finally:
        net.eval()
    return fwd, bwd


def measure_runtime(net, x, device, warmup, iters):
    """Sample throughput, latency and peak GPU memory over a batched inference loop.

    Returns (throughput_samples_per_s, latency_ms_per_sample, peak_mem_mb).
    GPU is synchronized before/after timing; peak memory is the max allocated
    across the timed loop (batch size = x.shape[0]).
    """
    net.eval()
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    batch = x.shape[0]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(warmup):
            _forward_out(net, x)
        sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            _forward_out(net, x)
        sync()
        t1 = time.perf_counter()

    elapsed = t1 - t0
    n_samples = batch * iters
    throughput = n_samples / elapsed if elapsed > 0 else float("nan")
    latency_ms = elapsed / n_samples * 1000.0 if n_samples > 0 else float("nan")
    mem_mb = (torch.cuda.max_memory_allocated(device) / 1e6
              if device.type == "cuda" else float("nan"))
    return throughput, latency_ms, mem_mb


def benchmark_one(model_key, args, device):
    """Build + measure one model. Returns a result dict (NaNs on failure)."""
    print(f"\n{'='*60}\n{DISPLAY_NAME[model_key]} ({model_key})\n{'='*60}")
    res = {
        "model": model_key,
        "display": DISPLAY_NAME[model_key],
        "is_fm": model_key in FM_MODELS,
    }
    try:
        net, fs_model, seq_len = build_model(model_key, args.channels, args.baseline_fs)
    except Exception as e:
        print(f"  BUILD FAILED: {e}")
        res.update(fs=float("nan"), params_m=float("nan"), gflop_f=float("nan"),
                   gflop_b=float("nan"), mem_mb=float("nan"),
                   throughput=float("nan"), latency_ms=float("nan"))
        return res

    net = net.to(device)
    params_m = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"  fs_model={fs_model:g} Hz  seq_len={seq_len}  params={params_m:.3f} M")

    # FLOPs at flop-batch (default 1); runtime/memory at batch-size (default 64).
    x_flop = torch.randn(args.flop_batch, args.channels, seq_len, device=device)
    gflop_f, gflop_b = count_flops(net, x_flop, device, do_backward=not args.no_backward)
    del x_flop
    if device.type == "cuda":
        torch.cuda.empty_cache()

    x_run = torch.randn(args.batch_size, args.channels, seq_len, device=device)
    throughput, latency_ms, mem_mb = measure_runtime(
        net, x_run, device, args.warmup, args.iters)

    print(f"  GFLOP F={gflop_f:.6g}  B={gflop_b:.6g}  mem={mem_mb:.1f} MB  "
          f"thr={throughput:.1f} samp/s  lat={latency_ms:.4f} ms "
          f"(batch={args.batch_size}, iters={args.iters})")

    res.update(fs=fs_model, params_m=params_m, gflop_f=gflop_f, gflop_b=gflop_b,
               mem_mb=mem_mb, throughput=throughput, latency_ms=latency_ms)

    del net, x_run
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


# ─────────────────────────────────────────
# Output
# ─────────────────────────────────────────

def _fmt_sig(x, sig=4):
    """Format with `sig` significant figures in fixed-point (no scientific notation).

    Keeps tiny GFLOP values readable (e.g. 0.00003688 instead of 3.688e-05) and
    avoids the long mantissas %g produces. NaN -> "--".
    """
    import math
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if x == 0:
        return "0"
    digits = sig - int(math.floor(math.log10(abs(x)))) - 1
    digits = min(max(digits, 0), 10)
    return f"{x:.{digits}f}"


def generate_latex(df, output_file):
    """LaTeX table matching the original tab:model_efficiency layout."""
    lines = []
    lines.append(r"\begin{table*}[!ht]")
    lines.append(r"    \centering")
    lines.append(r"    \caption{Comparison of computational cost, memory usage and "
                 r"inference efficiency for supervised baseline models and FMs. GFLOP "
                 r"forward (F) and backward (B), peak GPU memory in MB, throughput (Thr) "
                 r"in samples/s and latency (Lat) in ms/sample. FMs use their pretraining "
                 r"sampling frequency (fs); baselines use native dataset fs.}")
    lines.append(r"    \begin{tabular}{cccccc}")
    lines.append(r"        \toprule")
    lines.append(r"        \textbf{Model} & \textbf{fs [Hz]} & \textbf{Parameters [M]} & "
                 r"\textbf{$\downarrow$ GFLOP (F /B)} & \textbf{$\downarrow$ GPU Memory [MB]} & "
                 r"\textbf{$\uparrow$ Thr / $\downarrow$ Lat} \\")
    lines.append(r"        \midrule")

    def row(r):
        return (f"        {r['display']} & {r['fs']:g} & {r['params_m']:.3f} & "
                f"{_fmt_sig(r['gflop_f'])} / {_fmt_sig(r['gflop_b'])} & {r['mem_mb']:.3f} & "
                f"{r['throughput']:.3f} / {r['latency_ms']:.3f}\\\\")

    fms = df[df["is_fm"]]
    bases = df[~df["is_fm"]]
    for _, r in fms.iterrows():
        lines.append(row(r))
    if len(fms) and len(bases):
        lines.append(r"        \midrule")
    for _, r in bases.iterrows():
        lines.append(row(r))

    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(r"    \label{tab:model_efficiency}")
    lines.append(r"\end{table*}")

    latex = "\n".join(lines)
    with open(output_file, "w") as f:
        f.write(latex)
    print(f"\nLaTeX table saved to: {output_file}\n")
    print(latex)
    return latex


def main():
    parser = argparse.ArgumentParser(description="Model computational-efficiency benchmark")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        choices=DEFAULT_MODELS, help="Models to benchmark")
    parser.add_argument("--gpu", type=int, default=0, help="GPU id (use -1 for CPU)")
    parser.add_argument("--channels", type=int, default=3,
                        help="Input channels (acc-only = 3)")
    parser.add_argument("--baseline-fs", type=float, default=100.0,
                        help="Native sampling frequency (Hz) for baseline models")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for throughput/latency/memory (paper: 64)")
    parser.add_argument("--iters", type=int, default=100,
                        help="Timed inference iterations (paper: 100)")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup forward passes")
    parser.add_argument("--flop-batch", type=int, default=2,
                        help="Batch size for the FLOP measurement (>=2 required for "
                             "train-mode BatchNorm / cuDNN-LSTM backward; reported "
                             "per-sample so the value is batch-independent)")
    parser.add_argument("--no-backward", action="store_true",
                        help="Skip backward FLOP measurement (faster, avoids OOM)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output dir (default: results_report_efficiency/)")
    args = parser.parse_args()

    if args.flop_batch < 2:
        print(f"WARNING: --flop-batch {args.flop_batch} < 2; bumping to 2 "
              "(train-mode BatchNorm / cuDNN-LSTM backward need batch >= 2).")
        args.flop_batch = 2

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
        if args.gpu >= 0:
            print("WARNING: CUDA not available — running on CPU "
                  "(GPU memory will be NaN; timings are not comparable).")
    print(f"Device: {device}  |  batch_size={args.batch_size}  iters={args.iters}  "
          f"flop_batch={args.flop_batch}")
    torch.set_float32_matmul_precision("high")

    output_dir = (Path(args.output_dir) if args.output_dir
                  else Path(CODE_DIR) / "results_report_efficiency")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = [benchmark_one(m, args, device) for m in args.models]

    # Preserve the requested order (FMs then baselines as given).
    df = pd.DataFrame(results)
    order = {m: i for i, m in enumerate(args.models)}
    df = df.sort_values("model", key=lambda s: s.map(order)).reset_index(drop=True)

    csv_path = output_dir / "model_efficiency.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    print("\n" + df.to_string(index=False))
    generate_latex(df, str(output_dir / "model_efficiency.tex"))
    print(f"\nDone! All outputs in: {output_dir}")


if __name__ == "__main__":
    main()
