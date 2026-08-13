"""
Main CLI entry point for concept-based alignment analysis.

Orchestrates the full pipeline:
    1. Extract backbone features from pretrained FM models
    2. Run NLMCD concept discovery on each model's features
    3. Compute pairwise Concept-Based Alignment (CBA)
    4. Print summary and save results

Usage:
    # Full pipeline for all models
    python run_concept_analysis.py --dataset pamap2 --gpu 0

    # Run only specific steps
    python run_concept_analysis.py --dataset pamap2 --steps extract discover align

    # Run for specific models
    python run_concept_analysis.py --dataset pamap2 --models normwear unimts

    # Skip feature extraction (if already done)
    python run_concept_analysis.py --dataset pamap2 --steps discover align
"""

import sys
import os
import argparse
import time
from pathlib import Path

# Add fm-benchmarking code to path
FM_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if FM_CODE_DIR not in sys.path:
    sys.path.insert(0, FM_CODE_DIR)

from extract_features import MODEL_CONFIGS, DATASET_CONFIGS, extract_features_for_model, save_shared_metadata
from concept_discovery import run_discovery_for_model
from concept_alignment import run_alignment


def print_banner(text):
    print(f"\n{'#'*70}")
    print(f"# {text}")
    print(f"{'#'*70}\n")


def step_extract(models, dataset, gpu, batch_size, output_base):
    """Step 1: Extract backbone features."""
    print_banner("STEP 1: FEATURE EXTRACTION")
    features_dir = os.path.join(output_base, 'features')

    save_shared_metadata(dataset, output_dir=features_dir)

    results = {}
    for model_name in models:
        t0 = time.time()
        try:
            features, metadata = extract_features_for_model(
                model_name=model_name,
                dataset_name=dataset,
                batch_size=batch_size,
                gpu_id=gpu,
                output_dir=features_dir,
            )
            elapsed = time.time() - t0
            results[model_name] = {
                'success': True,
                'shape': tuple(features.shape),
                'time': elapsed,
            }
            print(f"  {model_name}: {features.shape} in {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - t0
            results[model_name] = {'success': False, 'error': str(e), 'time': elapsed}
            print(f"  {model_name}: FAILED ({e})")
            import traceback
            traceback.print_exc()

    return results


def step_discover(models, dataset, output_base):
    """Step 2: Run NLMCD concept discovery."""
    print_banner("STEP 2: CONCEPT DISCOVERY (NLMCD)")
    features_dir = os.path.join(output_base, 'features')
    concepts_dir = os.path.join(output_base, 'concepts')

    results = {}
    for model_name in models:
        t0 = time.time()
        try:
            result = run_discovery_for_model(
                model_name=model_name,
                dataset_name=dataset,
                features_dir=features_dir,
                output_dir=concepts_dir,
            )
            elapsed = time.time() - t0
            if result is not None:
                results[model_name] = {
                    'success': True,
                    'n_concepts': result['n_concepts'],
                    'noise_ratio': result['noise_ratio'],
                    'dbcv': result['dbcv'],
                    'time': elapsed,
                }
                print(f"  {model_name}: {result['n_concepts']} concepts, "
                      f"noise={result['noise_ratio']:.1%}, DBCV={result['dbcv']:.4f} "
                      f"in {elapsed:.1f}s")
            else:
                results[model_name] = {'success': False, 'error': 'features not found', 'time': elapsed}
        except Exception as e:
            elapsed = time.time() - t0
            results[model_name] = {'success': False, 'error': str(e), 'time': elapsed}
            print(f"  {model_name}: FAILED ({e})")
            import traceback
            traceback.print_exc()

    return results


def step_align(dataset, output_base, assignment_method='hdbscan'):
    """Step 3: Compute pairwise alignment."""
    print_banner("STEP 3: CONCEPT-BASED ALIGNMENT (CBA)")
    concepts_dir = os.path.join(output_base, 'concepts')
    alignment_dir = os.path.join(output_base, 'alignment')

    t0 = time.time()
    try:
        alignment_results = run_alignment(
            dataset_name=dataset,
            concepts_dir=concepts_dir,
            output_dir=alignment_dir,
            assignment_method=assignment_method,
        )
        elapsed = time.time() - t0
        print(f"\n  Alignment computed in {elapsed:.1f}s")
        return alignment_results
    except Exception as e:
        print(f"  Alignment FAILED: {e}")
        import traceback
        traceback.print_exc()
        return None


def print_summary(extract_results, discover_results, alignment_results):
    """Print final summary."""
    print_banner("SUMMARY")

    if extract_results:
        print("Feature Extraction:")
        for m, r in extract_results.items():
            status = f"shape={r['shape']}" if r['success'] else f"FAILED: {r['error']}"
            print(f"  {m:>15}: {status}")

    if discover_results:
        print("\nConcept Discovery:")
        for m, r in discover_results.items():
            if r['success']:
                print(f"  {m:>15}: {r['n_concepts']} concepts, "
                      f"noise={r['noise_ratio']:.1%}, DBCV={r['dbcv']:.4f}")
            else:
                print(f"  {m:>15}: FAILED: {r['error']}")

    if alignment_results:
        print("\nPairwise CBA Alignment:")
        names = alignment_results['model_names']
        matrix = alignment_results['cba_matrix']
        header = f"{'':>15}" + "".join(f"{n:>15}" for n in names)
        print(header)
        for i, name in enumerate(names):
            row = f"{name:>15}" + "".join(f"{matrix[i,j]:>15.4f}" for j in range(len(names)))
            print(row)


def main():
    parser = argparse.ArgumentParser(
        description='Concept-based alignment analysis for foundation models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline
  python run_concept_analysis.py --dataset pamap2 --gpu 0

  # Only specific models
  python run_concept_analysis.py --models normwear unimts --gpu 0

  # Skip extraction (features already computed)
  python run_concept_analysis.py --steps discover align

  # Only extract features
  python run_concept_analysis.py --steps extract --models normwear --gpu 0
        """)
    parser.add_argument('--dataset', type=str, default='pamap2',
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--models', nargs='+', default=None,
                        help='Models to analyze (default: all)')
    parser.add_argument('--baselines-only', action='store_true',
                        help='Only run baseline models (s4, inception1d, xresnet1d50, tinyhar)')
    parser.add_argument('--foundations-only', action='store_true',
                        help='Only run foundation models (normwear, unimts, eldernet, oxfordssl)')
    parser.add_argument('--steps', nargs='+', default=['extract', 'discover'],
                        choices=['extract', 'discover', 'align'],
                        help="Pipeline steps to run. 'align' (cross-model CBA) is "
                             "OFF by default and not recommended: with per-model "
                             "input lengths (6 s vs 10 s) each model sees different "
                             "samples, so cross-model alignment is ill-defined. Use "
                             "run_layerwise_analysis.py for within-model analysis.")
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--assignment', type=str, default='hdbscan',
                        choices=['hdbscan', 'centroid_distance'])
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Base output directory')
    args = parser.parse_args()

    if args.models:
        models = args.models
    elif args.baselines_only:
        models = [m for m, c in MODEL_CONFIGS.items() if c.get('is_baseline', False)]
    elif args.foundations_only:
        models = [m for m, c in MODEL_CONFIGS.items() if not c.get('is_baseline', False)]
    else:
        models = list(MODEL_CONFIGS.keys())
    output_base = args.output_dir or os.path.join(os.path.dirname(__file__), 'results')

    print_banner(f"CONCEPT ANALYSIS: {args.dataset}")
    print(f"Models: {models}")
    print(f"Steps: {args.steps}")
    print(f"Output: {output_base}")
    print(f"GPU: {args.gpu}")

    total_t0 = time.time()
    extract_results = None
    discover_results = None
    alignment_results = None

    if 'extract' in args.steps:
        extract_results = step_extract(models, args.dataset, args.gpu, args.batch_size, output_base)

    if 'discover' in args.steps:
        discover_results = step_discover(models, args.dataset, output_base)

    if 'align' in args.steps:
        print("\nWARNING: cross-model alignment (CBA) is ill-defined when models "
              "use different input lengths (6 s vs 10 s) — they no longer see the "
              "same samples. Running it anyway because you asked, but prefer "
              "run_layerwise_analysis.py (within-model).")
        alignment_results = step_align(args.dataset, output_base, args.assignment)

    total_elapsed = time.time() - total_t0
    print_summary(extract_results, discover_results, alignment_results)
    print(f"\nTotal time: {total_elapsed:.1f}s")


if __name__ == '__main__':
    main()
