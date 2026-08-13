"""
Concept discovery using NLMCD (Nonlinear Manifold Concept Discovery).

Wraps the StaticVCL class from NLMCD-ALIGN to discover concept manifolds
in foundation model representations via UMAP + HDBSCAN.

Usage:
    python concept_discovery.py --dataset pamap2
    python concept_discovery.py --dataset pamap2 --model normwear
"""

import sys
import os
import argparse
import pickle
import numpy as np
import torch
from pathlib import Path

# Add NLMCD-ALIGN to path
NLMCD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'NLMCD-ALIGN'))
if NLMCD_DIR not in sys.path:
    sys.path.insert(0, NLMCD_DIR)

from omegaconf import OmegaConf
from mcd.virtual_concept_layer import StaticVCL


# ============================================================================
# Default configuration tuned for HAR data (~1600 samples)
# ============================================================================

def get_default_vcl_config(n_samples=1635, feature_dim=768):
    """NLMCD configuration matching Vielhaben et al. (NLMCD-ALIGN).

    Paper settings:
        UMAP min_dist=0.01, n_neighbors=30, embedding dim F'=50
        HDBSCAN min_cluster_size=50, min_samples=20
    zdim is capped at the feature dimension for the rare layer with <50 dims.
    """
    zdim = min(50, int(feature_dim))  # paper: F'=50 (HDBSCAN practical limit)

    cfg = OmegaConf.create({
        'name': 'umap',
        'zdim': zdim,
        'cuda': torch.cuda.is_available(),
        'cluster': {
            'n_cluster': -1,  # auto-determined by HDBSCAN
            'discovery': 'hdbscan',
            'min_cluster_size': 50,
            'min_samples': 20,
            'cluster_selection_method': 'leaf',  # finer-grained concepts
            'metric': 'euclidean',
            'cluster_assignment_list': ['hdbscan', 'centroid_distance'],
        },
        'umap': {
            'n_neighbors': 30,
            'min_dist': 0.01,
            'metric': 'euclidean',
        },
    })

    return cfg


def get_original_vcl_config(n_samples=1635, feature_dim=768):
    """Get NLMCD configuration with original paper defaults (ImageNet settings).

    Uses min_cluster_size=50, min_samples=20 as in the original NLMCD-ALIGN
    paper, regardless of dataset size.
    """
    zdim = min(50, int(feature_dim))  # paper: F'=50

    cfg = OmegaConf.create({
        'name': 'umap',
        'zdim': zdim,
        'cuda': torch.cuda.is_available(),
        'cluster': {
            'n_cluster': -1,
            'discovery': 'hdbscan',
            'min_cluster_size': 50,
            'min_samples': 20,
            'cluster_selection_method': 'leaf',
            'metric': 'euclidean',
            'cluster_assignment_list': ['hdbscan', 'centroid_distance'],
        },
        'umap': {
            'n_neighbors': 30,
            'min_dist': 0.01,
            'metric': 'euclidean',
        },
    })
    return cfg


# ============================================================================
# Concept discovery pipeline
# ============================================================================

def discover_concepts(features, vcl_config=None, verbose=True, use_original_params=False):
    """Run NLMCD concept discovery on extracted features.

    Args:
        features: torch.Tensor or np.ndarray of shape (N, F)
        vcl_config: OmegaConf config (or None for auto-config)
        verbose: print progress
        use_original_params: if True, use original NLMCD paper defaults
                             (min_cluster_size=50, min_samples=20)

    Returns:
        result: dict with concept discovery results
    """
    if isinstance(features, np.ndarray):
        features = torch.from_numpy(features).float()
    elif not isinstance(features, torch.Tensor):
        features = torch.tensor(features, dtype=torch.float32)

    n_samples, feature_dim = features.shape

    if vcl_config is None:
        vcl_config = get_default_vcl_config(n_samples, feature_dim)

    if verbose:
        print(f"\nConcept Discovery Configuration:")
        print(f"  Samples: {n_samples}, Feature dim: {feature_dim}")
        print(f"  UMAP zdim: {vcl_config.zdim}")
        print(f"  HDBSCAN min_cluster_size: {vcl_config.cluster.min_cluster_size}")
        print(f"  HDBSCAN min_samples: {vcl_config.cluster.min_samples}")
        print(f"  Cluster selection: {vcl_config.cluster.cluster_selection_method}")

    # Run NLMCD
    vcl = StaticVCL(vcl_config)

    if verbose:
        print("\n  Running UMAP embedding...")
    vcl.fit(features)

    if verbose:
        n_concepts = vcl_config.cluster.n_cluster
        n_noise = int((vcl.labels == -1).sum())
        noise_ratio = n_noise / n_samples
        print(f"  Discovered {n_concepts} concepts")
        print(f"  Noise points: {n_noise} ({noise_ratio:.1%})")

    if verbose:
        print("  Computing concept proximity scores...")
    vcl.cluster_assignment()

    # Compute DBCV (density-based cluster validity)
    dbcv_score = np.nan
    try:
        from hdbscan.validity import validity_index
        if vcl_config.cluster.n_cluster > 1:
            dbcv_score = validity_index(
                vcl.embedded_x.astype(np.float64),
                vcl.labels
            )
            if verbose:
                print(f"  DBCV score: {dbcv_score:.4f}")
    except Exception as e:
        if verbose:
            print(f"  Could not compute DBCV: {e}")

    # Collect results
    result = {
        'n_concepts': vcl_config.cluster.n_cluster,
        'n_noise': int((vcl.labels == -1).sum()),
        'noise_ratio': float((vcl.labels == -1).sum()) / n_samples,
        'dbcv': dbcv_score,
        'labels': vcl.labels,
        'embedded_x': vcl.embedded_x,
        'centroids': vcl.centroids,
        'concept_activations': {},  # proximity scores per assignment method
        'config': OmegaConf.to_container(vcl_config),
        'reconstruction_loss': vcl.reconstruction_loss,
    }

    # Store concept proximity scores for each assignment method
    for method, scores in vcl.ca.items():
        result['concept_activations'][method] = scores
        if verbose:
            print(f"  Assignment '{method}': shape {scores.shape}")

    return result


def run_discovery_for_model(model_name, dataset_name='pamap2',
                            features_dir=None, output_dir=None, verbose=True):
    """Run concept discovery for a specific model's features.

    Args:
        model_name: name of the model
        dataset_name: dataset used
        features_dir: directory containing extracted features
        output_dir: directory to save results
    """
    if features_dir is None:
        features_dir = os.path.join(os.path.dirname(__file__), 'results', 'features')
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), 'results', 'concepts')

    # Load features
    feat_path = os.path.join(features_dir, f'{model_name}_{dataset_name}_features.pt')
    if not os.path.exists(feat_path):
        print(f"Features not found: {feat_path}")
        return None

    features = torch.load(feat_path, map_location='cpu', weights_only=True)
    if verbose:
        print(f"\nLoaded features for {model_name}: {features.shape}")

    # Run concept discovery
    result = discover_concepts(features, verbose=verbose)
    result['model_name'] = model_name
    result['dataset_name'] = dataset_name

    # Save
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f'{model_name}_{dataset_name}_concepts.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(result, f)

    if verbose:
        print(f"Saved concept results to {out_path}")

    return result


def main():
    parser = argparse.ArgumentParser(description='Run NLMCD concept discovery')
    parser.add_argument('--model', type=str, default='all',
                        help='Model name or "all"')
    parser.add_argument('--dataset', type=str, default='pamap2')
    parser.add_argument('--features-dir', type=str, default=None)
    parser.add_argument('--output-dir', type=str, default=None)
    args = parser.parse_args()

    from extract_features import MODEL_CONFIGS
    models = list(MODEL_CONFIGS.keys()) if args.model == 'all' else [args.model]

    for model_name in models:
        try:
            run_discovery_for_model(
                model_name=model_name,
                dataset_name=args.dataset,
                features_dir=args.features_dir,
                output_dir=args.output_dir,
            )
        except Exception as e:
            print(f"\nERROR in concept discovery for {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue


if __name__ == '__main__':
    main()
