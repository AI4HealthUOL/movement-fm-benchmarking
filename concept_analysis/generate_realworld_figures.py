#!/usr/bin/env python
"""
generate_realworld_figures.py  (within-model only)

Concept-analysis figures for realworld2016, reading the layout produced by
run_layerwise_analysis.py:
    results[ _finetuned ]/layerwise/{features,concepts}/...
    results[ _finetuned ]/layerwise/features/{model}_{dataset}_metadata.pkl
      (per-crop labels; backfill old runs with write_layerwise_metadata.py)

Sections (all WITHIN-model — cross-model CKA/CBA were removed because models use
different input lengths (6 s vs 10 s) and so no longer see the same samples):
    cka       Intra-model Linear CKA layer x layer heatmaps
    cba       Intra-model CBA layer x layer heatmaps
    triptych  Per-model UMAP-concepts | concept-activity heatmap | UMAP-activities
    latex     Concept-activity LaTeX tables

Usage (from repo root):
    python concept_analysis/generate_realworld_figures.py --pretrained
    python concept_analysis/generate_realworld_figures.py --pretrained --sections cka cba
    python concept_analysis/generate_realworld_figures.py            # finetuned (FMs + baselines)
"""
import os
import sys
import glob
import pickle
from collections import OrderedDict
from itertools import combinations

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from concept_figures_common import (
    linear_cka, compute_concept_activity_matrix, _sort_concepts_by_activity,
    _make_concept_colors, plot_model_triptych, concept_activity_to_latex,
)

DATASET = 'realworld2016'
ALL_SECTIONS = ['cka', 'cba', 'triptych', 'latex']

# Figure model -> layerwise file key (NormWear features are saved under the CLS
# token-mode key). Other models use their own name.
LAYERWISE_FILE_KEY = {'normwear': 'normwear_cls'}

FM_KEYS = ['normwear', 'unimts', 'oxfordssl', 'eldernet']
BASELINE_KEYS = ['tinyhar', 'inception1d', 's4', 'xresnet1d50']

MODEL_DISPLAY = OrderedDict([
    ('normwear', 'NormWear'), ('unimts', 'UniMTS'),
    ('oxfordssl', 'OxfordSSL'), ('eldernet', 'ElderNet'),
    ('tinyhar', 'TinyHAR'), ('inception1d', 'Inception1D'),
    ('s4', 'S4'), ('xresnet1d50', 'XResNet1D50'),
])

ASSIGNMENT_METHOD = 'hdbscan'


def setup(pretrained):
    here = os.path.dirname(os.path.abspath(__file__))
    base = 'results_finetuned' if not pretrained else 'results'
    RESULTS_DIR = os.path.join(here, base)
    FIGURES_DIR = os.path.join(RESULTS_DIR, 'paper_figures')
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.rcParams.update({
        'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
        'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    })
    print(f'Dataset: {DATASET}  Mode: {"pretrained" if pretrained else "finetuned"}')
    print(f'Results dir: {RESULTS_DIR}')
    print(f'Figures dir: {FIGURES_DIR}')
    return RESULTS_DIR, FIGURES_DIR


def _file_key(model_key):
    return LAYERWISE_FILE_KEY.get(model_key, model_key)


def _load_layerwise_features(RESULTS_DIR, MODELS):
    feat_dir = os.path.join(RESULTS_DIR, 'layerwise', 'features')
    out = {}
    for model_key in MODELS:
        fk = _file_key(model_key)
        files = sorted(glob.glob(os.path.join(feat_dir, f'{fk}_{DATASET}_layer*_features.pt')))
        if not files:
            print(f'{model_key}: no layerwise features')
            continue
        layers = {}
        for f in files:
            idx = int(f.split('_layer')[1].split('_')[0])
            layers[idx] = torch.load(f, map_location='cpu', weights_only=True).numpy()
        out[model_key] = layers
        print(f'{model_key}: {len(layers)} layers, dims={[v.shape[1] for v in layers.values()]}')
    return out


def _load_layerwise_concepts(RESULTS_DIR, MODELS):
    con_dir = os.path.join(RESULTS_DIR, 'layerwise', 'concepts')
    out = {}
    for model_key in MODELS:
        fk = _file_key(model_key)
        files = sorted(glob.glob(os.path.join(con_dir, f'{fk}_{DATASET}_layer*_concepts.pkl')))
        if not files:
            continue
        layers = {}
        for f in files:
            idx = int(f.split('_layer')[1].split('_')[0])
            with open(f, 'rb') as fh:
                layers[idx] = pickle.load(fh)
        out[model_key] = layers
    return out


def _load_metadata(RESULTS_DIR, model_key):
    """Per-crop labels for a model (written by extract_features_layerwise /
    write_layerwise_metadata.py)."""
    fk = _file_key(model_key)
    p = os.path.join(RESULTS_DIR, 'layerwise', 'features', f'{fk}_{DATASET}_metadata.pkl')
    if not os.path.exists(p):
        return None
    with open(p, 'rb') as fh:
        return pickle.load(fh)


def _grid(n_models):
    n_cols = min(n_models, 4)
    n_rows = (n_models + n_cols - 1) // n_cols
    return n_rows, n_cols


# ----------------------------------------------------------------------------
# CKA
# ----------------------------------------------------------------------------
def run_cka(MODELS, ft_feats, FIGURES_DIR, mode_prefix):
    print('\n--- Intra-model Linear CKA ---')
    mats = {}
    for model_key in MODELS:
        if model_key not in ft_feats:
            continue
        layers = ft_feats[model_key]
        idxs = sorted(layers.keys())
        n = len(idxs)
        m = np.zeros((n, n))
        for i, li in enumerate(idxs):
            for j, lj in enumerate(idxs):
                if i <= j:
                    m[i, j] = linear_cka(layers[li], layers[lj])
                    m[j, i] = m[i, j]
        mats[model_key] = (m, idxs)
        print(f'{model_key}: {n}x{n} CKA')
    if not mats:
        return
    _plot_grid(mats, MODELS, FIGURES_DIR, f'{mode_prefix}_cka', 'Linear CKA',
               vmin=0.0, vmax=1.0)


# ----------------------------------------------------------------------------
# CBA (intra-model, from layerwise concepts)
# ----------------------------------------------------------------------------
def run_cba(MODELS, ft_concepts, RESULTS_DIR, FIGURES_DIR, mode_prefix, fuzzy_rand):
    print('\n--- Intra-model CBA ---')
    cache_dir = os.path.join(RESULTS_DIR, 'cba_cache')
    os.makedirs(cache_dir, exist_ok=True)
    mats = {}
    for model_key in MODELS:
        if model_key not in ft_concepts:
            continue
        layer_concepts = ft_concepts[model_key]
        idxs = sorted(layer_concepts.keys())
        n = len(idxs)
        if n < 2:
            continue
        cache_path = os.path.join(cache_dir, f'{_file_key(model_key)}_intra_cba.pkl')
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as fh:
                cached = pickle.load(fh)
            if cached['layer_indices'] == idxs:
                mats[model_key] = (cached['alignment_matrix'], idxs)
                print(f'{model_key}: loaded from cache')
                continue
        m = np.eye(n)
        for a, b in combinations(range(n), 2):
            ca_a = layer_concepts[idxs[a]]['concept_activations'].get(ASSIGNMENT_METHOD)
            ca_b = layer_concepts[idxs[b]]['concept_activations'].get(ASSIGNMENT_METHOD)
            if ca_a is None or ca_b is None:
                m[a, b] = m[b, a] = np.nan
                continue
            s = fuzzy_rand(ca_a, ca_b, l1_dist=True)
            m[a, b] = m[b, a] = s
        mats[model_key] = (m, idxs)
        with open(cache_path, 'wb') as fh:
            pickle.dump({'alignment_matrix': m, 'layer_indices': idxs}, fh)
        vals = m[np.triu_indices(n, k=1)]
        print(f'{model_key}: {n}x{n} CBA, range=[{np.nanmin(vals):.3f}, {np.nanmax(vals):.3f}]')
    if not mats:
        return
    _plot_grid(mats, MODELS, FIGURES_DIR, f'{mode_prefix}_cba', 'CBA Score',
               vmin=0.5, vmax=1.0)


def _plot_grid(mats, MODELS, FIGURES_DIR, fname_stem, cbar_label, vmin, vmax):
    n_models = len(MODELS)
    n_rows, n_cols = _grid(n_models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 3.2 * n_rows + 0.5))
    axes_flat = list(np.atleast_1d(axes).flat)
    im = None
    for idx, (model_key, display_name) in enumerate(MODELS.items()):
        ax = axes_flat[idx]
        if model_key not in mats:
            ax.set_visible(False)
            continue
        m, idxs = mats[model_key]
        n = len(idxs)
        im = ax.imshow(m, cmap='magma', vmin=vmin, vmax=vmax, aspect='equal')
        ax.set_title(display_name, fontweight='bold', fontsize=9)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels([f'L{l}' for l in idxs], fontsize=5)
        ax.set_yticklabels([f'L{l}' for l in idxs], fontsize=5)
        ax.set_xlabel('Layer')
        if idx % n_cols == 0:
            ax.set_ylabel('Layer')
    for idx in range(n_models, len(axes_flat)):
        axes_flat[idx].set_visible(False)
    fig.subplots_adjust(right=0.92, hspace=0.3, wspace=0.3)
    if im is not None:
        cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
        fig.colorbar(im, cax=cbar_ax, label=cbar_label)
    out = os.path.join(FIGURES_DIR, f'{fname_stem}_{n_rows}x{n_cols}.pdf')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {os.path.basename(out)}')


# ----------------------------------------------------------------------------
# Triptych + LaTeX (use top layer as the representation, per-model metadata)
# ----------------------------------------------------------------------------
def run_triptych_latex(MODELS, ft_concepts, RESULTS_DIR, FIGURES_DIR, sections):
    import umap

    all_latex = []
    for model_key, display_name in MODELS.items():
        if model_key not in ft_concepts:
            continue
        meta = _load_metadata(RESULTS_DIR, model_key)
        if meta is None:
            print(f'{model_key}: no metadata (run write_layerwise_metadata.py) — skipping triptych/latex')
            continue
        hard_labels = np.asarray(meta['hard_labels'])
        lbl_itos = meta['lbl_itos']
        n_classes = len(lbl_itos)

        # Detection semantics: colour/score each crop by EVERY activity present in
        # it (matches the benchmark's "present in any crop"). multi_hot is the
        # present-in-crop matrix; for single-label data it's one-hot.
        multi_hot = meta.get('multi_hot_labels')
        if multi_hot is not None:
            presence = np.asarray(multi_hot)
        else:
            presence = np.zeros((len(hard_labels), n_classes), dtype=int)
            presence[np.arange(len(hard_labels)), hard_labels] = 1

        # Use the TOP layer's concepts as the model-level representation.
        top_layer = max(ft_concepts[model_key].keys())
        cres = ft_concepts[model_key][top_layer]
        if len(cres['labels']) != len(presence):
            print(f'{model_key}: label/concept length mismatch '
                  f'({len(presence)} vs {len(cres["labels"])}) — skipping')
            continue

        matrix, c_names, a_labels, c_sizes = compute_concept_activity_matrix(
            cres['labels'], presence, n_classes, lbl_itos)

        if 'latex' in sections:
            all_latex.append(concept_activity_to_latex(
                model_key, display_name, matrix, c_names, a_labels, c_sizes))

        if 'triptych' in sections:
            emb = cres['embedded_x']
            if emb.shape[1] > 2:
                emb2d = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.3).fit_transform(emb)
            else:
                emb2d = emb
            cmap = plt.cm.get_cmap('tab20', n_classes)
            activity_colors = {i: cmap(i) for i in range(n_classes)}
            fig = plot_model_triptych(
                model_key, display_name, emb2d, presence, lbl_itos, n_classes,
                cres, (matrix, c_names, a_labels, c_sizes), activity_colors)
            out = os.path.join(FIGURES_DIR, f'triptych_{model_key}.pdf')
            fig.savefig(out, bbox_inches='tight')
            plt.close(fig)
            print(f'{model_key}: saved triptych_{model_key}.pdf (top layer L{top_layer})')

    if 'latex' in sections and all_latex:
        tex = os.path.join(FIGURES_DIR, 'concept_activity_tables.tex')
        with open(tex, 'w') as f:
            f.write('% Auto-generated concept-activity tables (realworld2016)\n\n')
            f.write('\n\n'.join(all_latex))
        print(f'Saved {os.path.basename(tex)}')


def main():
    import argparse
    ap = argparse.ArgumentParser(description='RealWorld2016 within-model concept figures')
    ap.add_argument('--pretrained', action='store_true',
                    help='Read results/ (pretrained). Default: results_finetuned/.')
    ap.add_argument('--sections', nargs='+', default=None, choices=ALL_SECTIONS)
    ap.add_argument('--models', nargs='+', default=None, choices=list(MODEL_DISPLAY.keys()))
    args = ap.parse_args()

    RESULTS_DIR, FIGURES_DIR = setup(args.pretrained)

    if args.models:
        keys = args.models
    elif args.pretrained:
        keys = FM_KEYS                      # pretrained: FMs only
    else:
        keys = FM_KEYS + BASELINE_KEYS      # finetuned: FMs + baselines
    MODELS = OrderedDict((k, MODEL_DISPLAY[k]) for k in keys)
    sections = set(args.sections) if args.sections else set(ALL_SECTIONS)
    mode_prefix = 'pretrained' if args.pretrained else 'finetuned'
    print(f'Models: {list(MODELS.keys())}\nSections: {sorted(sections)}')

    fuzzy_rand = None
    if 'cba' in sections:
        here = os.path.dirname(os.path.abspath(__file__))
        nlmcd = os.path.abspath(os.path.join(here, '..', 'NLMCD-ALIGN'))
        if nlmcd not in sys.path:
            sys.path.insert(0, nlmcd)
        from source.experiments.alignment import hullermeier_fuzzy_rand as fuzzy_rand

    ft_feats = _load_layerwise_features(RESULTS_DIR, MODELS) if 'cka' in sections else {}
    ft_concepts = (_load_layerwise_concepts(RESULTS_DIR, MODELS)
                   if sections & {'cba', 'triptych', 'latex'} else {})

    if 'cka' in sections:
        run_cka(MODELS, ft_feats, FIGURES_DIR, mode_prefix)
    if 'cba' in sections:
        run_cba(MODELS, ft_concepts, RESULTS_DIR, FIGURES_DIR, mode_prefix, fuzzy_rand)
    if sections & {'triptych', 'latex'}:
        run_triptych_latex(MODELS, ft_concepts, RESULTS_DIR, FIGURES_DIR, sections)

    print('\n--- Figures in', FIGURES_DIR, '---')
    for f in sorted(os.listdir(FIGURES_DIR)):
        print('  ', f)
    print('\nDone.')


if __name__ == '__main__':
    main()
