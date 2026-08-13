#!/usr/bin/env python
"""Backfill per-crop metadata for an existing layer-wise run (CPU only, no GPU).

The figure scripts colour activity UMAPs with per-crop labels. Newer runs of
extract_features_layerwise save a `{model}_{dataset}_metadata.pkl` automatically,
but runs done before that need this backfill. It re-derives the exact same crops
(via get_windows with the model's crop length) and writes the metadata next to
the layer-wise features — no feature re-extraction required.

Usage (run from repo root):
    # pretrained run -> results/layerwise/features
    python concept_analysis/write_layerwise_metadata.py --dataset realworld2016
    # finetuned run
    python concept_analysis/write_layerwise_metadata.py --dataset realworld2016 --finetuned
    # explicit dir / subset of models
    python concept_analysis/write_layerwise_metadata.py --dataset realworld2016 \
        --features-dir /path/to/results/layerwise/features --models normwear_cls unimts
"""
import argparse
import glob
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from extract_features import (
    DATASET_CONFIGS, MODEL_INPUT_SIZE_SECONDS,
    load_dataset, get_data_path, get_windows, build_crop_metadata,
    resolve_position,
)
from extract_features_layerwise import _resolve_model_name


def discover_file_keys(features_dir, dataset):
    """Model file keys that have layer-wise features in this dir."""
    keys = set()
    for f in glob.glob(os.path.join(features_dir, f'*_{dataset}_layer*_features.pt')):
        name = os.path.basename(f)
        keys.add(name.split(f'_{dataset}_layer')[0])
    return sorted(keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=list(DATASET_CONFIGS.keys()))
    ap.add_argument('--finetuned', action='store_true',
                    help='Use results_finetuned/ instead of results/.')
    ap.add_argument('--features-dir', default=None,
                    help='Override the layerwise features dir.')
    ap.add_argument('--models', nargs='+', default=None,
                    help='File keys to backfill (default: all found in the dir).')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    if args.features_dir:
        features_dir = args.features_dir
    else:
        base = 'results_finetuned' if args.finetuned else 'results'
        features_dir = os.path.join(here, base, 'layerwise', 'features')

    if not os.path.isdir(features_dir):
        print(f'ERROR: features dir not found: {features_dir}')
        return 1

    file_keys = args.models or discover_file_keys(features_dir, args.dataset)
    if not file_keys:
        print(f'No layer-wise feature files found in {features_dir}')
        return 1
    print(f'Features dir: {features_dir}')
    print(f'Models: {file_keys}\n')

    ds_cfg = DATASET_CONFIGS[args.dataset]
    n_channels = ds_cfg['n_channels']
    data_fs = ds_cfg['fs_data']

    for file_key in file_keys:
        config_name = _resolve_model_name(file_key)
        if config_name not in MODEL_INPUT_SIZE_SECONDS:
            print(f'{file_key}: unknown model (config={config_name}), skipping')
            continue
        # Mirror extract_all_layers' data loading exactly so crops match.
        position = resolve_position(config_name, args.dataset)
        data_path = get_data_path(args.dataset, position)
        df, memmap, lbl_itos, mm_start, mm_len = load_dataset(args.dataset, data_path)
        crop_len = int(round(MODEL_INPUT_SIZE_SECONDS[config_name] * data_fs))
        _, crop_row_idx, crop_start = get_windows(
            df, memmap, mm_start, mm_len, n_channels, crop_len)

        meta = build_crop_metadata(df, lbl_itos, crop_row_idx,
                                   crop_start=crop_start, crop_len=crop_len,
                                   data_path=data_path)
        out_path = os.path.join(features_dir, f'{file_key}_{args.dataset}_metadata.pkl')
        with open(out_path, 'wb') as fh:
            pickle.dump(meta, fh)
        print(f'{file_key}: wrote {os.path.basename(out_path)} '
              f'({len(meta["hard_labels"])} crops, pos={position})')

    print('\nDone.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
