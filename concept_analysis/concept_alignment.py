"""
Concept-Based Alignment (CBA) computation between foundation model pairs.

Uses the Generalized Rand Index from NLMCD-ALIGN to compute pairwise alignment
scores between concept proximity scores from different models.

Usage:
    python concept_alignment.py --dataset pamap2
"""

import sys
import os
import argparse
import pickle
import numpy as np
from itertools import combinations
from pathlib import Path

# Add NLMCD-ALIGN to path
NLMCD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'NLMCD-ALIGN'))
if NLMCD_DIR not in sys.path:
    sys.path.insert(0, NLMCD_DIR)

from source.experiments.alignment import (
    hullermeier_fuzzy_rand,
    l1_difference_torch_clusterwise,
)


# ============================================================================
# Alignment computation
# ============================================================================

def compute_pairwise_cba(concept_results, assignment_method='hdbscan',
                         use_l1=True, device='cuda', verbose=True):
    """Compute pairwise CBA scores between all model pairs.

    Args:
        concept_results: dict mapping model_name -> concept discovery result
        assignment_method: which concept proximity scores to use
        use_l1: use L1 distance (True) or cosine (False) for d_ms
        device: 'cuda' or 'cpu'
        verbose: print progress

    Returns:
        cba_matrix: np.ndarray of shape (n_models, n_models) with CBA scores
        model_names: list of model names (ordering for matrix rows/cols)
        pairwise_details: dict of (modelA, modelB) -> detail dict
    """
    model_names = sorted(concept_results.keys())
    n_models = len(model_names)
    cba_matrix = np.eye(n_models)  # self-alignment = 1.0
    pairwise_details = {}

    pairs = list(combinations(range(n_models), 2))
    if verbose:
        print(f"\nComputing CBA for {len(pairs)} model pairs...")
        print(f"  Assignment method: {assignment_method}")
        print(f"  Distance metric: {'L1' if use_l1 else 'cosine'}")

    for idx, (i, j) in enumerate(pairs):
        name_a = model_names[i]
        name_b = model_names[j]

        ca_a = concept_results[name_a]['concept_activations'].get(assignment_method)
        ca_b = concept_results[name_b]['concept_activations'].get(assignment_method)

        if ca_a is None or ca_b is None:
            if verbose:
                print(f"  Skipping {name_a} vs {name_b}: missing '{assignment_method}' activations")
            cba_matrix[i, j] = np.nan
            cba_matrix[j, i] = np.nan
            continue

        if verbose:
            print(f"\n  [{idx+1}/{len(pairs)}] {name_a} ({ca_a.shape[1]} concepts) "
                  f"vs {name_b} ({ca_b.shape[1]} concepts)")

        # Compute CBA (Generalized Rand Index)
        cba_score = hullermeier_fuzzy_rand(ca_a, ca_b, l1_dist=use_l1)

        cba_matrix[i, j] = cba_score
        cba_matrix[j, i] = cba_score

        if verbose:
            print(f"    CBA = {cba_score:.4f}")

        pairwise_details[(name_a, name_b)] = {
            'cba': cba_score,
            'n_concepts_a': ca_a.shape[1],
            'n_concepts_b': ca_b.shape[1],
        }

    return cba_matrix, model_names, pairwise_details


def compute_concept_decomposition(concept_results, model_a, model_b,
                                  assignment_method='hdbscan', device='cuda',
                                  verbose=True):
    """Compute per-concept decomposition of alignment between two models.

    Uses Hungarian matching to find optimal concept-to-concept correspondence.

    Args:
        concept_results: dict mapping model_name -> concept discovery result
        model_a, model_b: model names to compare
        assignment_method: which proximity scores to use
        device: 'cuda' or 'cpu'

    Returns:
        decomposition: dict with concept-wise distances and matching
    """
    ca_a = concept_results[model_a]['concept_activations'][assignment_method]
    ca_b = concept_results[model_b]['concept_activations'][assignment_method]

    if verbose:
        print(f"\nConcept decomposition: {model_a} ({ca_a.shape[1]} concepts) "
              f"vs {model_b} ({ca_b.shape[1]} concepts)")

    # Compute clusterwise distance matrix + Hungarian matching
    cw_diff, (match_a, match_b) = l1_difference_torch_clusterwise(
        ca_a, ca_b, device=device
    )

    if verbose:
        print(f"  Distance matrix shape: {cw_diff.shape}")
        print(f"  Matched {len(match_a)} concept pairs")
        # Show top matched pairs
        for k in range(min(5, len(match_a))):
            dist = cw_diff[match_a[k], match_b[k]]
            print(f"    Concept {match_a[k]} (A) <-> Concept {match_b[k]} (B): dist={dist:.4f}")

    return {
        'model_a': model_a,
        'model_b': model_b,
        'distance_matrix': cw_diff,
        'match_a': match_a,
        'match_b': match_b,
        'matched_distances': cw_diff[match_a, match_b],
    }


# ============================================================================
# Main pipeline
# ============================================================================

def run_alignment(dataset_name='pamap2', concepts_dir=None, output_dir=None,
                  assignment_method='hdbscan', verbose=True):
    """Run full alignment analysis.

    1. Load concept results for all models
    2. Compute pairwise CBA matrix
    3. Compute per-concept decompositions for all pairs
    4. Save results
    """
    if concepts_dir is None:
        concepts_dir = os.path.join(os.path.dirname(__file__), 'results', 'concepts')
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), 'results', 'alignment')
    os.makedirs(output_dir, exist_ok=True)

    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'

    # Load all concept results
    concept_results = {}
    for f in os.listdir(concepts_dir):
        if f.endswith('_concepts.pkl') and dataset_name in f:
            model_name = f.replace(f'_{dataset_name}_concepts.pkl', '')
            with open(os.path.join(concepts_dir, f), 'rb') as fh:
                concept_results[model_name] = pickle.load(fh)
            print(f"Loaded concepts for {model_name}: "
                  f"{concept_results[model_name]['n_concepts']} concepts")

    if len(concept_results) < 2:
        print(f"Need at least 2 models for alignment, found {len(concept_results)}")
        return None

    # Compute pairwise CBA
    cba_matrix, model_names, pairwise_details = compute_pairwise_cba(
        concept_results, assignment_method=assignment_method,
        device=device, verbose=verbose
    )

    # Compute per-concept decompositions for all pairs
    decompositions = {}
    for name_a, name_b in combinations(model_names, 2):
        try:
            decomp = compute_concept_decomposition(
                concept_results, name_a, name_b,
                assignment_method=assignment_method,
                device=device, verbose=verbose
            )
            decompositions[(name_a, name_b)] = decomp
        except Exception as e:
            print(f"  Error computing decomposition {name_a} vs {name_b}: {e}")

    # Print summary
    print(f"\n{'='*70}")
    print(f"CBA Alignment Summary ({dataset_name})")
    print(f"{'='*70}")
    print(f"\nModels: {model_names}")
    print(f"\nPairwise CBA matrix:")

    # Print as table
    header = f"{'':>15}" + "".join(f"{n:>15}" for n in model_names)
    print(header)
    for i, name in enumerate(model_names):
        row = f"{name:>15}" + "".join(f"{cba_matrix[i,j]:>15.4f}" for j in range(len(model_names)))
        print(row)

    # Save results
    alignment_results = {
        'cba_matrix': cba_matrix,
        'model_names': model_names,
        'pairwise_details': pairwise_details,
        'decompositions': decompositions,
        'assignment_method': assignment_method,
        'dataset_name': dataset_name,
    }

    out_path = os.path.join(output_dir, f'{dataset_name}_alignment_results.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(alignment_results, f)
    print(f"\nSaved alignment results to {out_path}")

    return alignment_results


def main():
    parser = argparse.ArgumentParser(description='Compute concept-based alignment')
    parser.add_argument('--dataset', type=str, default='pamap2')
    parser.add_argument('--concepts-dir', type=str, default=None)
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--assignment', type=str, default='hdbscan',
                        choices=['hdbscan', 'centroid_distance'])
    args = parser.parse_args()

    run_alignment(
        dataset_name=args.dataset,
        concepts_dir=args.concepts_dir,
        output_dir=args.output_dir,
        assignment_method=args.assignment,
    )


if __name__ == '__main__':
    main()
