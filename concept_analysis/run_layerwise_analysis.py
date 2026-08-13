"""
full pipeline:
    1. Extract features from all layers of a model
    2. Run NLMCD concept discovery per layer
    3. Compute intra-model layer-wise alignment (layer i vs layer j)

This follows the NLMCD-ALIGN methodology (https://arxiv.org/abs/2412.06639)
adapted for wearable sensor foundation models.

Usage:
    # Full pipeline for one model
    python run_layerwise_analysis.py --model s4 --dataset pamap2 --gpu 0

    # All supported models, single GPU
    python run_layerwise_analysis.py --model all --dataset pamap2 --gpu 0

    # All supported models, parallel across multiple GPUs
    python run_layerwise_analysis.py --model all --dataset pamap2 --gpu 0 1 2 3 4 5

    # Skip extraction (features already computed)
    python run_layerwise_analysis.py --model s4 --steps discover align

    # Only compute alignment (features + concepts already computed)
    python run_layerwise_analysis.py --model s4 --steps align
"""

import sys
import os
import argparse
import time
import pickle
import numpy as np
import torch
from itertools import combinations
from pathlib import Path
from queue import Queue
from threading import Thread, Lock

# Add fm-benchmarking code to path
FM_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if FM_CODE_DIR not in sys.path:
    sys.path.insert(0, FM_CODE_DIR)

# Add NLMCD-ALIGN to path
NLMCD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'NLMCD-ALIGN'))
if NLMCD_DIR not in sys.path:
    sys.path.insert(0, NLMCD_DIR)

from extract_features_layerwise import (
    LAYER_REGISTRY, EXCLUDED_MODELS, NORMWEAR_VARIANTS, extract_all_layers,
)
from extract_features import DATASET_CONFIGS
from concept_discovery import discover_concepts
from source.experiments.alignment import hullermeier_fuzzy_rand


def print_banner(text):
    print(f"\n{'#'*70}")
    print(f"# {text}")
    print(f"{'#'*70}\n")


# ============================================================================
# Step 1: Extract layer-wise features
# ============================================================================

def step_extract(model_name, dataset, gpu, batch_size, output_base,
                 use_finetuned=False):
    """Extract features from all layers."""
    print_banner(f"STEP 1: LAYER-WISE FEATURE EXTRACTION — {model_name}")
    features_dir = os.path.join(output_base, 'layerwise', 'features')

    t0 = time.time()
    result = extract_all_layers(
        model_name=model_name,
        dataset_name=dataset,
        batch_size=batch_size,
        gpu_id=gpu,
        output_dir=features_dir,
        use_finetuned=use_finetuned,
    )
    elapsed = time.time() - t0

    if result:
        print(f"\n  Extracted {len(result)} layers in {elapsed:.1f}s")
        for layer_idx, feat in sorted(result.items()):
            print(f"    Layer {layer_idx}: {feat.shape}")
    else:
        print(f"\n  Extraction failed or skipped")

    return result


# ============================================================================
# Step 2: Concept discovery per layer
# ============================================================================

def step_discover(model_name, dataset, output_base):
    """Run concept discovery on each layer's features."""
    print_banner(f"STEP 2: PER-LAYER CONCEPT DISCOVERY — {model_name}")

    features_dir = os.path.join(output_base, 'layerwise', 'features')
    concepts_dir = os.path.join(output_base, 'layerwise', 'concepts')
    os.makedirs(concepts_dir, exist_ok=True)

    reg = LAYER_REGISTRY[model_name]
    n_layers = reg['n_layers']
    results = {}

    for layer_idx in range(n_layers):
        feat_path = os.path.join(
            features_dir, f'{model_name}_{dataset}_layer{layer_idx}_features.pt'
        )
        if not os.path.exists(feat_path):
            print(f"  Layer {layer_idx}: features not found, skipping")
            continue

        # Skip if concepts already exist
        out_path = os.path.join(
            concepts_dir, f'{model_name}_{dataset}_layer{layer_idx}_concepts.pkl'
        )
        if os.path.exists(out_path):
            print(f"  Layer {layer_idx}: concepts already exist, skipping")
            with open(out_path, 'rb') as f:
                results[layer_idx] = pickle.load(f)
            continue

        print(f"\n  Layer {layer_idx}:")
        t0 = time.time()

        features = torch.load(feat_path, map_location='cpu', weights_only=True)
        print(f"    Features shape: {features.shape}")

        try:
            result = discover_concepts(features, verbose=True)
            result['model_name'] = model_name
            result['dataset_name'] = dataset
            result['layer_idx'] = layer_idx
            elapsed = time.time() - t0

            results[layer_idx] = result
            print(f"    {result['n_concepts']} concepts, "
                  f"noise={result['noise_ratio']:.1%}, "
                  f"DBCV={result['dbcv']:.4f} "
                  f"in {elapsed:.1f}s")

            # Save
            out_path = os.path.join(
                concepts_dir, f'{model_name}_{dataset}_layer{layer_idx}_concepts.pkl'
            )
            with open(out_path, 'wb') as f:
                pickle.dump(result, f)

        except Exception as e:
            print(f"    FAILED: {e}")
            import traceback
            traceback.print_exc()

    return results


# ============================================================================
# Step 3: Intra-model layer-wise alignment
# ============================================================================

def step_align(model_name, dataset, output_base, assignment_method='hdbscan'):
    """Compute layer-vs-layer alignment within a single model."""
    print_banner(f"STEP 3: LAYER-WISE ALIGNMENT — {model_name}")

    concepts_dir = os.path.join(output_base, 'layerwise', 'concepts')
    alignment_dir = os.path.join(output_base, 'layerwise', 'alignment')
    os.makedirs(alignment_dir, exist_ok=True)

    # Skip if alignment already exists
    cached_path = os.path.join(
        alignment_dir, f'{model_name}_{dataset}_layerwise_alignment.pkl'
    )
    if os.path.exists(cached_path):
        print(f"  Alignment already exists, loading from cache: {cached_path}")
        with open(cached_path, 'rb') as f:
            return pickle.load(f)

    reg = LAYER_REGISTRY[model_name]
    n_layers = reg['n_layers']

    # Load all layer concept results
    layer_concepts = {}
    for layer_idx in range(n_layers):
        path = os.path.join(
            concepts_dir, f'{model_name}_{dataset}_layer{layer_idx}_concepts.pkl'
        )
        if os.path.exists(path):
            with open(path, 'rb') as f:
                layer_concepts[layer_idx] = pickle.load(f)
            n_concepts = layer_concepts[layer_idx]['n_concepts']
            print(f"  Layer {layer_idx}: {n_concepts} concepts")

    available_layers = sorted(layer_concepts.keys())
    n_available = len(available_layers)

    if n_available < 2:
        print(f"  Need at least 2 layers, found {n_available}. Skipping alignment.")
        return None

    print(f"\n  Computing alignment for {n_available} layers "
          f"({n_available * (n_available - 1) // 2} pairs)...")

    # Build alignment matrix
    alignment_matrix = np.eye(n_available)
    pairwise_details = {}

    for idx_a, idx_b in combinations(range(n_available), 2):
        layer_a = available_layers[idx_a]
        layer_b = available_layers[idx_b]

        ca_a = layer_concepts[layer_a]['concept_activations'].get(assignment_method)
        ca_b = layer_concepts[layer_b]['concept_activations'].get(assignment_method)

        if ca_a is None or ca_b is None:
            print(f"  Layer {layer_a} vs {layer_b}: "
                  f"missing '{assignment_method}' activations, skipping")
            alignment_matrix[idx_a, idx_b] = np.nan
            alignment_matrix[idx_b, idx_a] = np.nan
            continue

        t0 = time.time()
        cba_score = hullermeier_fuzzy_rand(ca_a, ca_b, l1_dist=True)
        elapsed = time.time() - t0

        alignment_matrix[idx_a, idx_b] = cba_score
        alignment_matrix[idx_b, idx_a] = cba_score

        pairwise_details[(layer_a, layer_b)] = {
            'cba': cba_score,
            'n_concepts_a': ca_a.shape[1],
            'n_concepts_b': ca_b.shape[1],
            'time': elapsed,
        }

        print(f"  Layer {layer_a} vs {layer_b}: "
              f"CBA={cba_score:.4f} "
              f"({ca_a.shape[1]} vs {ca_b.shape[1]} concepts) "
              f"[{elapsed:.1f}s]")

    # Print alignment matrix
    print(f"\n  Layer-wise Alignment Matrix ({model_name}):")
    header = "     " + "".join(f" L{l:>3}" for l in available_layers)
    print(header)
    for i, layer_a in enumerate(available_layers):
        row = f"  L{layer_a:>2}" + "".join(
            f" {alignment_matrix[i, j]:>.3f}" for j in range(n_available)
        )
        print(row)

    # Sanity check: adjacent layers should have highest alignment
    sanity_ok = True
    for i in range(n_available - 1):
        layer_i = available_layers[i]
        # For layer i, check if layer i+1 has the highest alignment
        # (excluding self-alignment on diagonal)
        scores = alignment_matrix[i].copy()
        scores[i] = -1  # exclude self
        best_match = available_layers[np.argmax(scores)]
        expected = available_layers[i + 1]
        if best_match != expected:
            sanity_ok = False
            print(f"  NOTE: Layer {layer_i}'s best match is L{best_match} "
                  f"(not adjacent L{expected})")

    if sanity_ok:
        print(f"  Sanity check PASSED: all layers align best with adjacent layer")

    # Save results
    alignment_results = {
        'model_name': model_name,
        'dataset_name': dataset,
        'alignment_matrix': alignment_matrix,
        'layer_indices': available_layers,
        'pairwise_details': pairwise_details,
        'assignment_method': assignment_method,
        'n_layers': n_layers,
        'layer_concept_counts': {
            l: layer_concepts[l]['n_concepts'] for l in available_layers
        },
    }

    out_path = os.path.join(
        alignment_dir, f'{model_name}_{dataset}_layerwise_alignment.pkl'
    )
    with open(out_path, 'wb') as f:
        pickle.dump(alignment_results, f)
    print(f"\n  Saved alignment to {out_path}")

    return alignment_results


# ============================================================================
# Print summary
# ============================================================================

def print_summary(model_name, alignment_results):
    """Print concise summary."""
    print_banner(f"SUMMARY — {model_name}")

    if alignment_results is None:
        print("  No alignment results available.")
        return

    matrix = alignment_results['alignment_matrix']
    layers = alignment_results['layer_indices']
    concept_counts = alignment_results['layer_concept_counts']

    print(f"  Layers analyzed: {len(layers)}")
    print(f"  Concepts per layer:")
    for l in layers:
        print(f"    Layer {l}: {concept_counts[l]} concepts")

    # Overall statistics
    mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)
    scores = matrix[mask]
    scores = scores[~np.isnan(scores)]
    if len(scores) > 0:
        print(f"\n  Alignment statistics:")
        print(f"    Mean CBA: {scores.mean():.4f}")
        print(f"    Min CBA:  {scores.min():.4f}")
        print(f"    Max CBA:  {scores.max():.4f}")

        # Adjacent layer alignment
        adj_scores = []
        for i in range(len(layers) - 1):
            adj_scores.append(matrix[i, i + 1])
        if adj_scores:
            print(f"    Mean adjacent CBA: {np.mean(adj_scores):.4f}")


# ============================================================================
# Per-model pipeline (used by both sequential and parallel modes)
# ============================================================================

def run_model_pipeline(model_name, dataset, gpu_id, batch_size, steps,
                       assignment_method, output_base, use_finetuned=False):
    """Run the full layerwise analysis pipeline for a single model.

    Returns:
        dict with 'model_name', 'status', 'elapsed', and optionally 'error'.
    """
    print_banner(f"LAYER-WISE ANALYSIS: {model_name} on {dataset} [GPU {gpu_id}]")
    total_t0 = time.time()

    alignment_results = None

    try:
        if 'extract' in steps:
            step_extract(model_name, dataset, gpu_id, batch_size, output_base,
                         use_finetuned=use_finetuned)

        if 'discover' in steps:
            step_discover(model_name, dataset, output_base)

        if 'align' in steps:
            alignment_results = step_align(
                model_name, dataset, output_base,
                assignment_method=assignment_method,
            )

        print_summary(model_name, alignment_results)

        total_elapsed = time.time() - total_t0
        print(f"\nTotal time for {model_name}: {total_elapsed:.1f}s")
        return {
            'model_name': model_name,
            'status': 'success',
            'elapsed': total_elapsed,
        }

    except Exception as e:
        total_elapsed = time.time() - total_t0
        print(f"\nERROR in layer-wise analysis for {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return {
            'model_name': model_name,
            'status': 'error',
            'error': str(e),
            'elapsed': total_elapsed,
        }


# ============================================================================
# Multi-GPU worker
# ============================================================================

def _worker(gpu_queue, job_queue, results_list, results_lock,
            dataset, batch_size, steps, assignment_method, output_base,
            use_finetuned=False):
    """Thread worker: pull models from job_queue, GPUs from gpu_queue."""
    while True:
        model_name = job_queue.get()
        if model_name is None:  # poison pill
            job_queue.task_done()
            break

        gpu_id = gpu_queue.get()
        try:
            result = run_model_pipeline(
                model_name, dataset, gpu_id, batch_size,
                steps, assignment_method, output_base,
                use_finetuned=use_finetuned,
            )
            with results_lock:
                results_list.append(result)
        finally:
            gpu_queue.put(gpu_id)
            job_queue.task_done()


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Layer-wise concept analysis pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single GPU
  python run_layerwise_analysis.py --model s4 --dataset realworld2016 --gpu 0

  # All models, single GPU (sequential)
  python run_layerwise_analysis.py --model all --dataset realworld2016 --gpu 0

  # All models, parallel across 6 GPUs
  python run_layerwise_analysis.py --model all --dataset realworld2016 --gpu 0 1 2 3 4 5

  # Skip extraction (features already computed)
  python run_layerwise_analysis.py --model s4 --steps discover align
        """)
    parser.add_argument('--model', type=str, nargs='+', default=['all'],
                        help='One or more model names (e.g. --model unimts oxfordssl), '
                             '"normwear" (maps to normwear_cls, used for the paper), or "all".')
    parser.add_argument('--dataset', type=str, default='pamap2',
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--steps', nargs='+', default=['extract', 'discover', 'align'],
                        choices=['extract', 'discover', 'align'],
                        help='Pipeline steps to run')
    parser.add_argument('--gpu', type=int, nargs='+', default=[0],
                        help='GPU ID(s) to use. Multiple IDs enable parallel execution.')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--assignment', type=str, default='hdbscan',
                        choices=['hdbscan', 'centroid_distance'])
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--finetuned', action='store_true',
                        help='Use finetuned checkpoints for FMs (default: pretrained). '
                             'Output defaults to results_finetuned/')
    args = parser.parse_args()

    requested = args.model
    if 'all' in requested:
        # When --finetuned, include baselines (they have finetuned checkpoints too).
        if args.finetuned:
            models = [m for m in LAYER_REGISTRY.keys() if m != 'monoselfpab']
        else:
            models = [m for m in LAYER_REGISTRY.keys() if m not in EXCLUDED_MODELS]
    else:
        models = []
        for m in requested:
            expanded = list(NORMWEAR_VARIANTS) if m == 'normwear' else [m]
            for e in expanded:
                if e not in models:
                    models.append(e)

    # Filter out invalid models
    if args.finetuned:
        models = [m for m in models
                  if m != 'monoselfpab' and m in LAYER_REGISTRY]
    else:
        models = [m for m in models
                  if m not in EXCLUDED_MODELS and m in LAYER_REGISTRY]

    if not models:
        print("No valid models to process.")
        return

    # When --finetuned, default output to results_finetuned/ to keep separate
    if args.output_dir:
        output_base = args.output_dir
    elif args.finetuned:
        output_base = os.path.join(os.path.dirname(__file__), 'results_finetuned')
    else:
        output_base = os.path.join(os.path.dirname(__file__), 'results')
    gpu_ids = args.gpu

    print_banner(f"LAYER-WISE ANALYSIS PIPELINE")
    print(f"  Models:    {models}")
    print(f"  Dataset:   {args.dataset}")
    print(f"  Steps:     {args.steps}")
    print(f"  GPUs:      {gpu_ids}")
    print(f"  Finetuned: {args.finetuned}")
    print(f"  Output:    {output_base}")
    print(f"  Mode:      {'parallel' if len(gpu_ids) > 1 else 'sequential'}")

    overall_t0 = time.time()

    if len(gpu_ids) == 1:
        # ── Sequential: same behaviour as before ──
        results = []
        for model_name in models:
            result = run_model_pipeline(
                model_name, args.dataset, gpu_ids[0], args.batch_size,
                args.steps, args.assignment, output_base,
                use_finetuned=args.finetuned,
            )
            results.append(result)
    else:
        # ── Parallel: distribute models across GPUs ──
        gpu_queue = Queue()
        for gid in gpu_ids:
            gpu_queue.put(gid)

        job_queue = Queue()
        for model_name in models:
            job_queue.put(model_name)

        results = []
        results_lock = Lock()

        n_workers = min(len(gpu_ids), len(models))
        workers = []
        for _ in range(n_workers):
            t = Thread(
                target=_worker,
                args=(gpu_queue, job_queue, results, results_lock,
                      args.dataset, args.batch_size, args.steps,
                      args.assignment, output_base,
                      args.finetuned),
            )
            t.start()
            workers.append(t)

        # Send poison pills to stop workers after all jobs are done
        for _ in range(n_workers):
            job_queue.put(None)

        # Wait for completion
        job_queue.join()
        for t in workers:
            t.join()

    # ── Print overall summary ──
    overall_elapsed = time.time() - overall_t0
    print_banner("OVERALL SUMMARY")
    for r in results:
        status = r['status'].upper()
        elapsed = r.get('elapsed', 0)
        err = f" — {r['error']}" if r.get('error') else ''
        print(f"  {r['model_name']:20s}  {status:8s}  {elapsed:7.1f}s{err}")
    print(f"\n  Total wall-clock time: {overall_elapsed:.1f}s")


if __name__ == '__main__':
    main()
