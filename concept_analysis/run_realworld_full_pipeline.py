"""
Run full concept analysis pipeline on realworld_forearm (3-channel forearm accelerometer).

Steps:
  1. Extract backbone features (last layer) for each model
  2. Extract layerwise features for each model
  3. Run NLMCD concept discovery on last-layer features
  4. Run NLMCD concept discovery on each layer's features

Checkpoints are auto-resolved from:
  /dss/work/zert4934/FM_EXPERIMENTS/sensor_position/realworld_forearm/{model}/full_finetune/version_*/best_model.ckpt
  (highest version number is used)

Usage:
    python run_realworld_full_pipeline.py --gpu 0
    python run_realworld_full_pipeline.py --gpu 0 --steps extract_layerwise discover_layerwise
    python run_realworld_full_pipeline.py --gpu 0 --models normwear eldernet
    python run_realworld_full_pipeline.py --gpu 0 --pretrained   # pretrained FMs only
"""

import sys
import os
import argparse
import time
import glob

FM_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if FM_CODE_DIR not in sys.path:
    sys.path.insert(0, FM_CODE_DIR)

from extract_features import (
    MODEL_CONFIGS, DATASET_CONFIGS,
    extract_features_for_model, save_shared_metadata,
    resolve_dataset_checkpoint,
)
from extract_features_layerwise import extract_all_layers
from concept_discovery import run_discovery_for_model, discover_concepts
import torch
import pickle

DATASET = 'realworld_forearm'

# All models used in the paper (no monoselfpab)
ALL_MODELS = [
    'normwear', 'unimts', 'oxfordssl', 'eldernet',
    'tinyhar', 'inception1d', 's4', 'xresnet1d50',
]

# Foundation models only (for pretrained analysis)
FM_MODELS = ['normwear', 'unimts', 'oxfordssl', 'eldernet']


def check_checkpoints(models):
    """Verify that dataset-specific checkpoints exist for all requested models."""
    print(f"\n--- Checkpoint verification ---")
    all_ok = True
    for m in models:
        ckpt = resolve_dataset_checkpoint(m, DATASET)
        if ckpt:
            print(f"  {m:15s}: {ckpt}")
        else:
            print(f"  {m:15s}: NOT FOUND")
            all_ok = False
    if not all_ok:
        print("WARNING: Some checkpoints missing. Those models will use random weights!")
    return all_ok


def step_extract(models, gpu, batch_size, output_base, use_finetuned=True):
    """Extract last-layer backbone features."""
    mode = "finetuned" if use_finetuned else "pretrained"
    print(f"\n{'='*60}")
    print(f"STEP 1: LAST-LAYER FEATURE EXTRACTION ({mode})")
    print(f"{'='*60}")
    features_dir = os.path.join(output_base, 'features')

    save_shared_metadata(DATASET, output_dir=features_dir)
    print(f"Saved shared metadata for {DATASET}")

    for model_name in models:
        t0 = time.time()
        try:
            features, metadata = extract_features_for_model(
                model_name=model_name,
                dataset_name=DATASET,
                batch_size=batch_size,
                gpu_id=gpu,
                output_dir=features_dir,
                use_finetuned=use_finetuned,
            )
            print(f"  {model_name}: {features.shape} in {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"  {model_name}: FAILED ({e})")
            import traceback; traceback.print_exc()


def step_extract_layerwise(models, gpu, batch_size, output_base, use_finetuned=True):
    """Extract features from ALL layers.

    Note: 'normwear' is expanded to 'normwear_cls' for layerwise extraction
    because the LAYER_REGISTRY uses separate entries for CLS/SEQ token modes.
    """
    mode = "finetuned" if use_finetuned else "pretrained"
    print(f"\n{'='*60}")
    print(f"STEP 2: LAYERWISE FEATURE EXTRACTION ({mode})")
    print(f"{'='*60}")
    lw_dir = os.path.join(output_base, 'layerwise', 'features')

    # Expand 'normwear' -> 'normwear_cls' (LAYER_REGISTRY uses separate CLS/SEQ entries)
    lw_models = []
    for m in models:
        if m == 'normwear':
            lw_models.append('normwear_cls')
        else:
            lw_models.append(m)

    for model_name in lw_models:
        t0 = time.time()
        try:
            result = extract_all_layers(
                model_name=model_name,
                dataset_name=DATASET,
                batch_size=batch_size,
                gpu_id=gpu,
                output_dir=lw_dir,
                use_finetuned=use_finetuned,
            )
            if result is None:
                print(f"  {model_name}: skipped (no registry entry or excluded)")
                continue
            n_layers = len(result)
            print(f"  {model_name}: {n_layers} layers in {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"  {model_name}: FAILED ({e})")
            import traceback; traceback.print_exc()


def step_discover(models, output_base):
    """Run NLMCD concept discovery on last-layer features."""
    print(f"\n{'='*60}")
    print("STEP 3: CONCEPT DISCOVERY (LAST LAYER)")
    print(f"{'='*60}")
    features_dir = os.path.join(output_base, 'features')
    concepts_dir = os.path.join(output_base, 'concepts')

    for model_name in models:
        t0 = time.time()
        try:
            result = run_discovery_for_model(
                model_name=model_name,
                dataset_name=DATASET,
                features_dir=features_dir,
                output_dir=concepts_dir,
            )
            if result:
                print(f"  {model_name}: {result['n_concepts']} concepts, "
                      f"noise={result['noise_ratio']:.1%} in {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"  {model_name}: FAILED ({e})")
            import traceback; traceback.print_exc()


def step_discover_layerwise(models, output_base, use_original_params=False):
    """Run NLMCD concept discovery on each layer's features."""
    print(f"\n{'='*60}")
    suffix = " (ORIGINAL HDBSCAN PARAMS)" if use_original_params else ""
    print(f"STEP 4: LAYERWISE CONCEPT DISCOVERY{suffix}")
    print(f"{'='*60}")
    lw_feat_dir = os.path.join(output_base, 'layerwise', 'features')
    concept_subdir = 'concepts_original' if use_original_params else 'concepts'
    lw_concept_dir = os.path.join(output_base, 'layerwise', concept_subdir)
    os.makedirs(lw_concept_dir, exist_ok=True)
    if use_original_params:
        print("  Using original NLMCD params: min_cluster_size=50, min_samples=20")

    # Expand 'normwear' -> 'normwear_cls' to match layerwise feature filenames
    lw_models = []
    for m in models:
        if m == 'normwear':
            lw_models.append('normwear_cls')
        else:
            lw_models.append(m)

    for model_name in lw_models:
        pattern = os.path.join(lw_feat_dir, f'{model_name}_{DATASET}_layer*_features.pt')
        layer_files = sorted(glob.glob(pattern))
        if not layer_files:
            print(f"  {model_name}: no layerwise features found, skipping")
            continue

        print(f"  {model_name}: {len(layer_files)} layers")
        for lf in layer_files:
            layer_idx = int(lf.split('_layer')[1].split('_')[0])
            out_path = os.path.join(lw_concept_dir, f'{model_name}_{DATASET}_layer{layer_idx}_concepts.pkl')
            if os.path.exists(out_path):
                print(f"    layer {layer_idx}: already exists, skipping")
                continue
            t0 = time.time()
            try:
                features = torch.load(lf, map_location='cpu', weights_only=True)
                result = discover_concepts(features, verbose=False,
                                           use_original_params=use_original_params)
                result['model_name'] = model_name
                result['dataset_name'] = DATASET
                result['layer_idx'] = layer_idx
                with open(out_path, 'wb') as f:
                    pickle.dump(result, f)
                print(f"    layer {layer_idx}: {result['n_concepts']} concepts "
                      f"in {time.time()-t0:.1f}s")
            except Exception as e:
                print(f"    layer {layer_idx}: FAILED ({e})")


def main():
    parser = argparse.ArgumentParser(
        description='Run concept analysis pipeline on realworld_forearm')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--models', nargs='+', default=None,
                        help=f'Models to process (default: all for finetuned, FMs only for pretrained)')
    parser.add_argument('--steps', nargs='+',
                        default=['extract', 'extract_layerwise', 'discover', 'discover_layerwise'],
                        choices=['extract', 'extract_layerwise', 'discover', 'discover_layerwise'])
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: results_realworld_forearm/ or .../pretrained/)')
    parser.add_argument('--pretrained', action='store_true',
                        help='Use pretrained (not finetuned) FM checkpoints. '
                             'Only runs the 4 FMs unless --models overrides.')
    parser.add_argument('--original-hdbscan', action='store_true',
                        help='Use original NLMCD paper HDBSCAN params '
                             '(min_cluster_size=50, min_samples=20). '
                             'Stores concepts in layerwise/concepts_original/.')
    args = parser.parse_args()

    use_finetuned = not args.pretrained

    # Default models: all 8 for finetuned, 4 FMs for pretrained
    if args.models is not None:
        models = args.models
    else:
        models = ALL_MODELS if use_finetuned else FM_MODELS

    # Default output dir: results_realworld_forearm/ or results_realworld_forearm/pretrained/
    if args.output_dir:
        output_base = args.output_dir
    else:
        base = os.path.join(os.path.dirname(__file__), 'results_realworld_forearm')
        output_base = os.path.join(base, 'pretrained') if args.pretrained else base

    mode = "pretrained" if args.pretrained else "finetuned"
    ds_cfg = DATASET_CONFIGS[DATASET]
    from extract_features import get_data_path
    data_path = get_data_path(DATASET, ds_cfg['positions'][0])
    print(f"Dataset: {DATASET}")
    print(f"Mode: {mode}")
    print(f"Positions: {ds_cfg['positions']}")
    print(f"Data path: {data_path}")
    print(f"Output: {output_base}")
    print(f"Models: {models}")
    print(f"Steps: {args.steps}")
    print(f"GPU: {args.gpu}")

    if use_finetuned:
        check_checkpoints(models)

    total_t0 = time.time()

    if 'extract' in args.steps:
        step_extract(models, args.gpu, args.batch_size, output_base, use_finetuned)

    if 'extract_layerwise' in args.steps:
        step_extract_layerwise(models, args.gpu, args.batch_size, output_base, use_finetuned)

    if 'discover' in args.steps:
        step_discover(models, output_base)

    if 'discover_layerwise' in args.steps:
        step_discover_layerwise(models, output_base,
                                use_original_params=args.original_hdbscan)

    print(f"\nTotal time: {time.time()-total_t0:.1f}s")


if __name__ == '__main__':
    main()
