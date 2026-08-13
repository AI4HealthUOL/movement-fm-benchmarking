#!/usr/bin/env python
"""Shared plotting/metric helpers for concept-analysis figures.

Lifted verbatim from the original generate_paper_figures.py so both the PAMAP2
and RealWorld figure scripts can import them. Pure functions over numpy arrays /
label vectors — no paths, no cross-model coupling. ``hard_labels`` is the
dominant class per crop (for multi-label data this is argmax of the soft label).
"""
import matplotlib
matplotlib.use('Agg')  # headless backend for HPC

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
# CKA
# ----------------------------------------------------------------------------
def linear_cka(X, Y):
    """Linear CKA between two (n, p)/(n, q) feature matrices -> scalar in [0,1]."""
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)
    n = X.shape[0]
    hsic_xy = np.linalg.norm(X.T @ Y, 'fro')**2 / (n - 1)**2
    hsic_xx = np.linalg.norm(X.T @ X, 'fro') / (n - 1)
    hsic_yy = np.linalg.norm(Y.T @ Y, 'fro') / (n - 1)
    if hsic_xx * hsic_yy == 0:
        return 0.0
    return hsic_xy / (hsic_xx * hsic_yy)


def rbf_kernel(X, sigma=None):
    """RBF (Gaussian) kernel matrix for X (median-heuristic bandwidth if None)."""
    sq_norms = np.sum(X ** 2, axis=1, keepdims=True)
    dists = sq_norms + sq_norms.T - 2 * X @ X.T
    if sigma is None:
        median_dist = np.median(dists[dists > 0])
        sigma = np.sqrt(median_dist + 1e-8)
    return np.exp(-dists / (2 * sigma ** 2))


def center_kernel(K):
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def rbf_cka(X, Y, sigma_x=None, sigma_y=None):
    """RBF CKA between two feature matrices -> scalar in [0,1]."""
    Kx = center_kernel(rbf_kernel(X, sigma_x))
    Ky = center_kernel(rbf_kernel(Y, sigma_y))
    hsic_xy = np.sum(Kx * Ky)
    hsic_xx = np.sqrt(np.sum(Kx * Kx))
    hsic_yy = np.sqrt(np.sum(Ky * Ky))
    if hsic_xx * hsic_yy == 0:
        return 0.0
    return hsic_xy / (hsic_xx * hsic_yy)


# ----------------------------------------------------------------------------
# Concept-activity matrix + triptych
# ----------------------------------------------------------------------------
def compute_concept_activity_matrix(cluster_labels, presence, n_classes, lbl_itos):
    """Concept x activity PRESENCE matrix.

    ``presence``: (N, n_classes) {0,1} — 1 if the activity is present in that crop
    ("present in any frame", matching the benchmark's detection semantics). For
    single-label data this is one-hot and reduces to the old proportion matrix.
    ``matrix[i, j]`` = fraction of concept i's crops in which activity j is
    present (rows may sum to >1 when crops contain several activities).
    """
    presence = np.asarray(presence)
    unique_concepts = sorted([c for c in np.unique(cluster_labels) if c >= 0])
    matrix = np.zeros((len(unique_concepts), n_classes))
    concept_sizes = []
    for i, c in enumerate(unique_concepts):
        mask = cluster_labels == c
        concept_sizes.append(int(mask.sum()))
        if mask.sum() > 0:
            matrix[i] = presence[mask].mean(axis=0)
    concept_names = [f'C{c}' for c in unique_concepts]
    activity_labels = [lbl_itos[i] for i in range(n_classes)]
    return matrix, concept_names, activity_labels, concept_sizes


def _sort_concepts_by_activity(matrix, c_names, c_sizes):
    """Order concepts by dominant activity, then by dominant proportion desc."""
    n_concepts = len(c_names)
    sort_keys = []
    for i in range(n_concepts):
        dom_act = np.argmax(matrix[i])
        dom_prop = matrix[i, dom_act]
        sort_keys.append((dom_act, -dom_prop, i))
    sorted_indices = [k[2] for k in sorted(sort_keys)]
    return (matrix[sorted_indices],
            [c_names[i] for i in sorted_indices],
            [c_sizes[i] for i in sorted_indices],
            sorted_indices)


def _make_concept_colors(n_concepts):
    """n_concepts distinct turbo colours (avoids tab20 repeats beyond 20)."""
    cmap = plt.cm.get_cmap('turbo', n_concepts + 2)
    return [cmap(i / (n_concepts + 1)) for i in range(1, n_concepts + 1)]


def plot_model_triptych(model_key, display_name, emb_2d, presence,
                        lbl_itos, n_classes, concept_result, ca_matrix_data,
                        activity_colors_dict):
    """Per-model triptych: UMAP concepts | concept-activity heatmap | UMAP activities.

    ``presence``: (N, n_classes) {0,1} crop-level activity presence. The activity
    UMAP plots each crop in every activity it contains (detection semantics), so a
    multi-activity crop appears in more than one colour layer.
    """
    matrix, c_names, a_labels, c_sizes = ca_matrix_data
    n_concepts = len(c_names)
    cluster_labels = concept_result['labels']

    matrix_s, c_names_s, c_sizes_s, sort_idx = _sort_concepts_by_activity(
        matrix, c_names, c_sizes)
    orig_ids = [int(cn[1:]) for cn in c_names]
    sorted_orig_ids = [orig_ids[i] for i in sort_idx]
    concept_id_to_row = {cid: row for row, cid in enumerate(sorted_orig_ids)}
    concept_colors = _make_concept_colors(n_concepts)

    heatmap_h = max(3, 0.10 * n_concepts + 1.5)
    fig_h = heatmap_h + 1.0
    fig_w = 16
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        nrows=2, ncols=5,
        width_ratios=[1, 0.04, 1.4, 0.06, 1],
        height_ratios=[1, 0.04],
        wspace=0.06, hspace=0.12,
    )

    # Left: UMAP coloured by concept
    ax_con = fig.add_subplot(gs[0, 0])
    noise_mask = cluster_labels == -1
    if noise_mask.sum() > 0:
        ax_con.scatter(emb_2d[noise_mask, 0], emb_2d[noise_mask, 1],
                       c='lightgray', s=3, alpha=0.3, rasterized=True)
    for orig_cid in sorted_orig_ids:
        mask = cluster_labels == orig_cid
        if mask.sum() == 0:
            continue
        row = concept_id_to_row[orig_cid]
        ax_con.scatter(emb_2d[mask, 0], emb_2d[mask, 1],
                       c=[concept_colors[row]], s=4, alpha=0.6, rasterized=True)
    ax_con.set_title(f'Concepts ({n_concepts})', fontsize=9, fontweight='bold')
    ax_con.set_xticks([]); ax_con.set_yticks([])
    ax_con.set_aspect('equal', adjustable='datalim')

    # Concept colour sidebar
    ax_con_bar = fig.add_subplot(gs[0, 1])
    con_colors_arr = np.array(concept_colors)
    ax_con_bar.imshow(con_colors_arr[:, np.newaxis, :3], aspect='auto')
    ax_con_bar.set_xticks([]); ax_con_bar.set_yticks([])
    ax_con_bar.set_ylim(n_concepts - 0.5, -0.5)

    # Center: concept-activity heatmap (sorted)
    ax_hm = fig.add_subplot(gs[0, 2])
    im = ax_hm.imshow(matrix_s, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    ax_hm.set_xticks([]); ax_hm.set_xticklabels([])
    ax_hm.set_yticks(range(n_concepts)); ax_hm.set_yticklabels([])
    ax_hm.set_title(f'{display_name}\nConcept-Activity Alignment',
                    fontsize=9, fontweight='bold')

    ax_cbar = fig.add_subplot(gs[0, 3])
    fig.colorbar(im, cax=ax_cbar)
    ax_cbar.set_yticks([])

    # Activity colour bar
    ax_act_bar = fig.add_subplot(gs[1, 2])
    act_colors_arr = np.array([activity_colors_dict[i] for i in range(n_classes)])
    ax_act_bar.imshow(act_colors_arr[np.newaxis, :, :], aspect='auto',
                      interpolation='nearest')
    ax_act_bar.set_yticks([])
    ax_act_bar.set_xticks(range(n_classes))
    ax_act_bar.set_xticklabels(a_labels, rotation=55, ha='right', fontsize=6)
    ax_act_bar.set_xlim(-0.5, n_classes - 0.5)
    ax_act_bar.tick_params(axis='x', length=0, pad=1)

    # Right: UMAP coloured by activity (present-in-crop → a crop may appear in
    # several activity layers).
    ax_act = fig.add_subplot(gs[0, 4])
    presence = np.asarray(presence)
    for cls_idx in range(n_classes):
        mask = presence[:, cls_idx] > 0
        if mask.sum() == 0:
            continue
        ax_act.scatter(emb_2d[mask, 0], emb_2d[mask, 1],
                       c=[activity_colors_dict[cls_idx]], s=4, alpha=0.4,
                       label=lbl_itos[cls_idx], rasterized=True)
    ax_act.set_title('Activities', fontsize=9, fontweight='bold')
    ax_act.set_xticks([]); ax_act.set_yticks([])
    ax_act.set_aspect('equal', adjustable='datalim')

    return fig


def concept_activity_to_latex(model_key, display_name, matrix, c_names, a_labels,
                              c_sizes, threshold=0.1):
    """LaTeX table of concept-activity correspondence (cells >=0.3 bolded)."""
    active_cols = [j for j in range(len(a_labels)) if matrix[:, j].max() >= threshold]
    if not active_cols:
        active_cols = list(range(len(a_labels)))
    filtered_labels = [a_labels[j] for j in active_cols]
    n_cols = len(filtered_labels)

    lines = [
        r'\begin{table}[h]', r'\centering',
        r'\caption{Concept-Activity Correspondence: ' + display_name + r'}',
        r'\label{tab:concept-activity-' + model_key + r'}',
        r'\scriptsize',
        r'\begin{tabular}{' + 'l' + 'r' * n_cols + r'}',
        r'\toprule',
        'Concept & ' + ' & '.join(
            [r'\rotatebox{60}{' + l.replace('_', r'\_') + r'}' for l in filtered_labels]
        ) + r' \\',
        r'\midrule',
    ]
    for i in range(len(c_names)):
        cells = [f'{c_names[i]} ({c_sizes[i]})']
        for j in active_cols:
            val = matrix[i, j]
            if val < 0.01:
                cells.append('--')
            elif val >= 0.3:
                cells.append(r'\textbf{' + f'{val:.2f}' + r'}')
            else:
                cells.append(f'{val:.2f}')
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)
