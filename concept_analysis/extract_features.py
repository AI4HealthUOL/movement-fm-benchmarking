"""
Feature extraction from pretrained foundation model backbones.

Extracts intermediate representations (before the classification head) from each
foundation model for concept discovery and alignment analysis.

Usage:
    python extract_features.py --model normwear --dataset pamap2 --gpu 0
    python extract_features.py --model all --dataset pamap2 --gpu 0
"""

import sys
import os
import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

# Add fm-benchmarking code to path
FM_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if FM_CODE_DIR not in sys.path:
    sys.path.insert(0, FM_CODE_DIR)


# ============================================================================
# Model configurations: checkpoint paths, expected sampling rates, etc.
# ============================================================================

MODEL_CONFIGS = {
    # === Foundation Models ===
    'normwear': {
        'arch': 'normwear',
        'checkpoint': '/user/zert4934/fm_movement/NormWear/checkpoint/normwear_last_checkpoint-15470-correct.pth',
        'fs_model': 65.0,
        'hidden_dim': 768,
        'is_baseline': False,
        'preferred_position': 'chest',
    },
    'unimts': {
        'arch': 'unimts',
        'checkpoint': '/user/zert4934/fm_movement/UniMTS/UniMTS/checkpoint/UniMTS.pth',
        'fs_model': 20.0,
        'hidden_dim': 512,
        'is_baseline': False,
        'preferred_position': 'wrist',
    },
    'eldernet': {
        'arch': 'eldernet',
        'checkpoint': None,  # loaded via torch.hub
        'fs_model': 30.0,
        'hidden_dim': None,  # determined dynamically
        'is_baseline': False,
        'preferred_position': 'wrist',
    },
    'oxfordssl': {
        'arch': 'oxfordssl',
        'checkpoint': None,  # loaded via torch.hub
        'fs_model': 30.0,
        'hidden_dim': None,  # determined dynamically
        'is_baseline': False,
        'preferred_position': 'wrist',
    },
    # === Baseline Models (trained from scratch, use native dataset frequency) ===
    's4': {
        'arch': 's4',
        'checkpoint': None,  # resolved from results dir
        'fs_model': None,    # uses native dataset frequency
        'hidden_dim': 512,   # d_model
        'is_baseline': True,
        'preferred_position': 'wrist',
    },
    'inception1d': {
        'arch': 'inception1d',
        'checkpoint': None,  # resolved from results dir
        'fs_model': None,
        'hidden_dim': 256,   # 2 * (len(kss)+1) * nb_filters = 2*4*32 with concat pooling
        'is_baseline': True,
        'preferred_position': 'wrist',
    },
    'xresnet1d50': {
        'arch': 'xresnet1d50',
        'checkpoint': None,  # resolved from results dir
        'fs_model': None,
        'hidden_dim': 512,   # 2 * block_szs[-1] * expansion = 2*64*4 = 512 with concat pooling
        'is_baseline': True,
        'preferred_position': 'wrist',
    },
    'tinyhar': {
        'arch': 'tinyhar',
        'checkpoint': None,  # resolved from results dir
        'fs_model': None,
        'hidden_dim': 64,    # filter_num
        'is_baseline': True,
        'preferred_position': 'wrist',
    },
}

# Per-model input window length in SECONDS — the crop length each model was
# trained on (mirrors configs/models/*.yaml `input_size`). Because these differ
# across models (6 s vs 10 s), each model sees a different number of timesteps,
# so concept representations are NOT comparable across models — only WITHIN a
# model (layer-wise). This is why the cross-model CBA / align step is disabled.
MODEL_INPUT_SIZE_SECONDS = {
    'normwear': 6, 'unimts': 6, 's4': 6, 'inception1d': 6,
    'tinyhar': 6, 'xresnet1d50': 6,
    'eldernet': 10, 'oxfordssl': 10,
}

# Base results directory for auto-resolving checkpoints
RESULTS_BASE = '/dss/work/zert4934/FM_EXPERIMENTS/fm-benchmarking/results/full_benchmark'

# Base data directory for per-position dataset variants. Anchored to the repo
# root (FM_CODE_DIR) so the benchmark stays self-contained and works regardless
# of the launch directory.
DATA_BASE = os.path.join(FM_CODE_DIR, 'datasets', 'fm_movement_data', 'processed_data')

DATASET_CONFIGS = {
    'pamap2': {
        'positions': ['wrist', 'chest', 'ankle'],
        'n_channels': 3,
        'fs_data': 100.0,
        'input_size': 2.0,  # seconds
    },
    'realworld2016': {
        # All 7 body positions trained in the sensor_position experiment.
        'positions': ['chest', 'head', 'shin', 'thigh', 'upperarm', 'waist', 'wrist'],
        'n_channels': 3,
        'fs_data': 50.0,
        'input_size': 6.0,  # vestigial — per-model MODEL_INPUT_SIZE_SECONDS is used
        # realworld2016 checkpoints live under sensor_position, in the standard
        # {results_base}/realworld2016_{position}_{model}_full_finetune/version_0 layout.
        'results_base': '/dss/work/zert4934/FM_EXPERIMENTS/fm-benchmarking/results/sensor_position',
    },
    'realworld_forearm': {
        # Single-position variant: realworld2016 forearm accelerometer only
        'positions': ['forearm'],
        'n_channels': 3,
        'fs_data': 50.0,
        'input_size': 1.0,  # seconds
        # Custom data path (not under DATA_BASE/{name}_{position})
        'data_path': '/fs/s6k/groups/agaifh/datasets/movement_/fm_movement_data/realworld_sensor_positions/realworld_forearm',
        # Checkpoints from sensor_position experiments (different layout)
        'results_base': '/dss/work/zert4934/FM_EXPERIMENTS/sensor_position',
    },
    'pamap2_full': {
        # Same sensor data as pamap2, but all 19 activity labels
        'positions': ['wrist', 'chest', 'ankle'],
        'n_channels': 3,
        'fs_data': 100.0,
        'input_size': 2.0,  # seconds
        # Data dirs are named pamap2_{position} (not pamap2_full_{position})
        'data_name': 'pamap2',
        # Reuse finetuned checkpoints from the standard pamap2 experiments
        'checkpoint_dataset': 'pamap2',
    },
}


# ============================================================================
# Checkpoint resolution from results directory
# ============================================================================

def _try_ckpt_path(results_base, dataset_name, position, model_name):
    """Check if a checkpoint exists at the expected path (HPC or Windows).

    Tries two layout patterns:
      1. Standard: {results_base}/{dataset}_{position}_{model}_full_finetune/version_0/best_model.ckpt
      2. Sensor-position: {results_base}/{dataset}/{model}/full_finetune/version_*/best_model.ckpt
    """
    import glob as _glob

    # Pattern 1: standard benchmark layout
    experiment_name = f"{dataset_name}_{position}_{model_name}_full_finetune"
    ckpt_path = os.path.join(results_base, experiment_name, 'version_0', 'best_model.ckpt')
    if os.path.exists(ckpt_path):
        return ckpt_path
    win_path = ckpt_path.replace('/dss/work/', '//dss.hpc.uni-oldenburg.de/work/')
    if os.path.exists(win_path):
        return win_path

    # Pattern 1b: CV datasets (<10 subjects, e.g. pamap2) emit one dir per fold:
    # {experiment_name}_fold{i}/version_0. There's no single finetuned model, so
    # use fold 0's checkpoint as the representative for feature extraction.
    for cv_pat in (
        os.path.join(results_base, f"{experiment_name}_fold0", 'version_0', 'best_model.ckpt'),
        os.path.join(results_base, f"{experiment_name}_fold*", 'version_*', 'best_model.ckpt'),
    ):
        for p in (cv_pat, cv_pat.replace('/dss/work/', '//dss.hpc.uni-oldenburg.de/work/')):
            matches = sorted(_glob.glob(p))
            if matches:
                return matches[0]

    # Pattern 2: sensor_position layout ({results_base}/{dataset}/{model}/full_finetune/version_*)
    sp_pattern = os.path.join(results_base, dataset_name, model_name, 'full_finetune', 'version_*', 'best_model.ckpt')
    matches = sorted(_glob.glob(sp_pattern))
    if not matches:
        sp_pattern_win = sp_pattern.replace('/dss/work/', '//dss.hpc.uni-oldenburg.de/work/')
        matches = sorted(_glob.glob(sp_pattern_win))
    if matches:
        return matches[-1]  # highest version number

    return None


def _get_results_base(dataset_name):
    """Get the results base directory for a dataset (may be overridden in DATASET_CONFIGS)."""
    ds_cfg = DATASET_CONFIGS.get(dataset_name, {})
    return ds_cfg.get('results_base', RESULTS_BASE)


def _get_checkpoint_dataset(dataset_name):
    """Get the dataset name used for checkpoint resolution.

    Some datasets reuse checkpoints from another (e.g. pamap2_full -> pamap2).
    """
    ds_cfg = DATASET_CONFIGS.get(dataset_name, {})
    return ds_cfg.get('checkpoint_dataset', dataset_name)


def resolve_position(model_name, dataset_name, results_base=None):
    """Resolve the best available position for a model on a dataset.

    Tries model's preferred_position first, then falls back through dataset
    positions in order, checking which actually has a finetuned checkpoint.
    Uses checkpoint_dataset override if configured (e.g. pamap2_full -> pamap2).
    """
    ckpt_dataset = _get_checkpoint_dataset(dataset_name)
    if results_base is None:
        results_base = _get_results_base(dataset_name)

    cfg = MODEL_CONFIGS[model_name]
    preferred = cfg.get('preferred_position', 'wrist')
    ds_cfg = DATASET_CONFIGS.get(dataset_name, {})
    available = ds_cfg.get('positions', [preferred])

    # Try preferred position first
    if preferred in available:
        if _try_ckpt_path(results_base, ckpt_dataset, preferred, model_name):
            return preferred

    # Preferred not available or no checkpoint — try all dataset positions
    for pos in available:
        if pos == preferred:
            continue
        if _try_ckpt_path(results_base, ckpt_dataset, pos, model_name):
            print(f"  Note: {model_name} prefers '{preferred}' but using '{pos}' "
                  f"(checkpoint found for {ckpt_dataset})")
            return pos

    # No checkpoint found anywhere — return preferred as fallback (will fail later)
    return preferred


def resolve_checkpoint(model_name, dataset_name, results_base=None):
    """Find best_model.ckpt for a model on a given dataset from the results directory.

    Searches two patterns (see _try_ckpt_path):
      1. {results_base}/{dataset}_{position}_{model}_full_finetune/version_0/best_model.ckpt
      2. {results_base}/{dataset}/{model}/full_finetune/version_*/best_model.ckpt

    Uses checkpoint_dataset override if configured (e.g. pamap2_full -> pamap2).
    The position is determined by resolve_position() (preferred with fallback).
    """
    ckpt_dataset = _get_checkpoint_dataset(dataset_name)
    if results_base is None:
        results_base = _get_results_base(dataset_name)

    position = resolve_position(model_name, dataset_name, results_base)

    return _try_ckpt_path(results_base, ckpt_dataset, position, model_name)


def resolve_dataset_checkpoint(model_name, dataset_name):
    """Backward-compatible alias for resolve_checkpoint."""
    return resolve_checkpoint(model_name, dataset_name)


# ============================================================================
# Data loading
# ============================================================================

def get_data_path(dataset_name, position):
    """Get the data path for a dataset+position variant.

    Checks for a per-dataset 'data_path' override in DATASET_CONFIGS first
    (used by single-position datasets like realworld_forearm), then falls back
    to the standard {DATA_BASE}/{dataset}_{position} pattern.
    """
    ds_cfg = DATASET_CONFIGS.get(dataset_name, {})

    # Per-dataset data_path override (e.g. realworld_forearm)
    if 'data_path' in ds_cfg:
        path = ds_cfg['data_path']
        if os.path.exists(path):
            return path
        win_path = path.replace('/fs/s6k/', '//fs/s6k/')
        if os.path.exists(win_path):
            return win_path
        return path

    # Standard pattern: {DATA_BASE}/{name}_{position}
    # Use 'data_name' override if present (e.g. pamap2_full -> pamap2)
    name = ds_cfg.get('data_name', dataset_name)
    variant = f"{name}_{position}"
    path = os.path.join(DATA_BASE, variant)
    if os.path.exists(path):
        return path
    # Try Windows UNC path
    win_path = path.replace('/fs/s6k/', '//fs/s6k/')
    if os.path.exists(win_path):
        return win_path
    return path  # return original, let caller handle the error


def load_dataset(dataset_name, data_path=None):
    """Load dataset metadata, memmap array, and memmap meta info."""
    if data_path is None:
        ds_cfg = DATASET_CONFIGS[dataset_name]
        # Default to first position if no data_path specified
        data_path = get_data_path(dataset_name, ds_cfg['positions'][0])

    df_path = os.path.join(data_path, 'df_memmap.pkl')
    meta_path = os.path.join(data_path, 'memmap_meta.npz')
    lbl_path = os.path.join(data_path, 'lbl_itos.pkl')

    with open(df_path, 'rb') as f:
        df = pickle.load(f)
    with open(lbl_path, 'rb') as f:
        lbl_itos = pickle.load(f)

    # Load memmap using the meta file (same approach as TimeSeriesDataset)
    meta = np.load(meta_path, allow_pickle=True)
    memmap_shape = tuple(meta['shape'][0].astype(int))
    memmap_dtype = np.dtype(str(meta['dtype']))
    memmap_filename = str(meta['filenames'][0])
    memmap_start = meta['start'].astype(np.int64)
    memmap_length = meta['length'].astype(np.int64)

    memmap = np.memmap(
        os.path.join(data_path, memmap_filename),
        dtype=memmap_dtype, mode='r', shape=memmap_shape
    )

    print(f"Loaded {dataset_name}: {len(df)} windows, memmap shape={memmap.shape}")
    print(f"  Labels: {lbl_itos}")
    print(f"  Splits: {df['split'].value_counts().to_dict()}")

    return df, memmap, lbl_itos, memmap_start, memmap_length


def get_windows(df, memmap, memmap_start, memmap_length, n_channels,
                crop_len, stride=None, max_total=None):
    """Slice each stored recording into fixed-length crops of ``crop_len`` samples.

    processed_data stores ONE long, variable-length recording per df row (the training
    dataloader windows these on the fly). For concept analysis we replicate that:
    each recording is cut into non-overlapping crops of ``crop_len`` raw samples
    (the model's input length at the *data* sampling rate). This makes all crops
    equal-sized/stackable and turns a handful of recordings into many samples for
    concept discovery.

    Args:
        crop_len:  crop length in raw samples (= input_size_seconds * fs_data).
        stride:    hop between crops (default = crop_len, i.e. non-overlapping).
        max_total: cap on the number of crops; if exceeded, crops are evenly
                   subsampled (preserving recording coverage). None = no cap.

    Returns:
        windows:    tensor [M, n_channels, crop_len]
        row_idx:    np.ndarray [M] mapping each crop to its df row (for subject
                    ids, splits).
        crop_start: np.ndarray [M] within-recording start offset (raw samples) of
                    each crop — needed to look up per-FRAME labels for
                    annotation-mode datasets (e.g. realworld, where one recording
                    spans many activities).
    """
    if stride is None:
        stride = crop_len
    windows, row_idx, crop_start = [], [], []
    for idx in range(len(df)):
        data_idx = int(df.iloc[idx]['data'])
        start = int(memmap_start[data_idx])
        length = int(memmap_length[data_idx])
        seg = np.asarray(memmap[start:start + length], dtype=np.float32)  # (time, channels)
        T = seg.shape[0]
        if T < crop_len:
            seg = np.pad(seg, ((0, crop_len - T), (0, 0)))
            T = crop_len
        for s in range(0, T - crop_len + 1, stride):
            windows.append(torch.from_numpy(seg[s:s + crop_len].copy()))
            row_idx.append(idx)
            crop_start.append(s)

    stacked = torch.stack(windows).permute(0, 2, 1)  # (M, channels, crop_len)
    row_idx = np.asarray(row_idx)
    crop_start = np.asarray(crop_start)

    if max_total is not None and len(row_idx) > max_total:
        sel = np.linspace(0, len(row_idx) - 1, max_total).round().astype(int)
        stacked = stacked[sel]
        row_idx = row_idx[sel]
        crop_start = crop_start[sel]

    return stacked, row_idx, crop_start


def _centre_crop_or_pad(x, target_len):
    """Centre-crop (or zero-pad) the time axis of [N, C, T] to ``target_len``.

    Used to trim a resampled native-length crop to the exact target sample count
    (input_size_seconds * fs). If shorter than the target it is right-padded.
    """
    T = x.shape[-1]
    if T == target_len:
        return x
    if T > target_len:
        start = (T - target_len) // 2
        return x[..., start:start + target_len]
    pad = target_len - T
    return torch.nn.functional.pad(x, (0, pad))


def _extract_labels(df, num_classes):
    """Return ``(multi_hot, dominant)`` from the dataframe label columns.

    Handles the new multi-label detection format (soft/multi-hot arrays in
    ``soft_labels`` or an array-valued ``label``) as well as legacy single-label
    scalars (``hard_label`` / scalar ``label``):
      - multi_hot: (N, num_classes) int {0,1} presence matrix, or ``None`` for
        single-label data.
      - dominant:  (N,) int — argmax of the soft label (== the label for
        single-label data); used only for plot colouring.
    """
    for col in ('soft_labels', 'label'):
        if col in df.columns and hasattr(df[col].iloc[0], '__len__'):
            soft = np.stack([np.asarray(v, dtype=np.float32) for v in df[col].values])
            multi_hot = (soft > 0).astype(int)
            dominant = soft.argmax(axis=1).astype(int)
            return multi_hot, dominant
    col = 'hard_label' if 'hard_label' in df.columns else 'label'
    return None, df[col].values.astype(int)


def _load_frame_labels(data_path):
    """Load per-frame annotation labels (memmap_label.npy + meta) if present.

    Annotation-mode datasets (e.g. realworld) store ONE recording per subject
    spanning many activities, with the activity as a PER-FRAME label. Returns
    ``(label_memmap, start, length)`` or ``None`` for classification datasets
    that have a single label per recording.
    """
    meta_p = os.path.join(data_path, 'memmap_label_meta.npz')
    if not os.path.exists(meta_p):
        return None
    meta = np.load(meta_p, allow_pickle=True)
    shape = tuple(meta['shape'][0].astype(int))
    dtype = np.dtype(str(meta['dtype']))
    fname = str(meta['filenames'][0])
    fpath = os.path.join(data_path, fname)
    if not os.path.exists(fpath):
        return None
    arr = np.memmap(fpath, dtype=dtype, mode='r', shape=shape)
    return arr, meta['start'].astype(np.int64), meta['length'].astype(np.int64)


def build_crop_metadata(df, lbl_itos, crop_row_idx, crop_start=None,
                        crop_len=None, data_path=None):
    """Per-CROP metadata aligned to extracted features.

    For annotation-mode datasets (per-frame labels, one recording spanning many
    activities) each crop is labelled by the MAJORITY per-frame label over its
    own frame range — so brief activities (e.g. climbing_down, jumping) are
    represented rather than swallowed by the recording's dominant class. For
    classification datasets (one label per recording) it falls back to expanding
    the recording-level label across that recording's crops. ``hard_labels`` is
    the dominant class per crop (used for figure UMAP colouring); crops are
    model-specific, so this metadata is per-model, not shared.
    """
    num_classes = len(lbl_itos)
    crop_row_idx = np.asarray(crop_row_idx)

    frame = None
    if data_path is not None and crop_start is not None and crop_len is not None:
        frame = _load_frame_labels(data_path)

    if frame is not None:
        lbl_arr, lbl_start, lbl_length = frame
        data_idx_arr = df['data'].values.astype(int)
        crop_start = np.asarray(crop_start)
        dominant = np.zeros(len(crop_row_idx), dtype=int)
        multi_hot = np.zeros((len(crop_row_idx), num_classes), dtype=int)
        for i, (r, s) in enumerate(zip(crop_row_idx, crop_start)):
            di = data_idx_arr[r]
            ls, ll = int(lbl_start[di]), int(lbl_length[di])
            a = ls + int(s)
            b = min(a + int(crop_len), ls + ll)
            frames = np.asarray(lbl_arr[a:b]).astype(int).ravel()
            frames = frames[(frames >= 0) & (frames < num_classes)]
            if frames.size == 0:
                continue
            counts = np.bincount(frames, minlength=num_classes)
            dominant[i] = int(counts.argmax())
            multi_hot[i, counts > 0] = 1
    else:
        multi_hot, dominant = _extract_labels(df, num_classes)
        dominant = dominant[crop_row_idx]
        multi_hot = multi_hot[crop_row_idx] if multi_hot is not None else None

    return {
        'hard_labels': dominant,
        'multi_hot_labels': multi_hot,
        'subject_ids': df['subject_id'].values[crop_row_idx],
        'splits': df['split'].values[crop_row_idx],
        'activity_names': [lbl_itos[int(l)] for l in dominant],
        'lbl_itos': lbl_itos,
        'crop_row_idx': crop_row_idx,
    }


# ============================================================================
# Model instantiation (mirrors main_lite_movement.py logic)
# ============================================================================

def create_model(model_name, num_classes, num_channels, input_size_seconds,
                 dataset_name='pamap2', use_finetuned=False):
    """Instantiate a model (foundation or baseline)."""
    from clinical_ts.models.movement import (
        NormWearClassifier, UniMTSClassifier,
        ElderNetClassifier, OxfordSSLClassifier, TinyHAR
    )
    from clinical_ts.models.xresnet1d import xresnet1d50
    from clinical_ts.models.inception1d import Inception1d
    from clinical_ts.models.s4_model import S4Model

    cfg = MODEL_CONFIGS[model_name]

    # === Foundation models ===
    if model_name == 'normwear':
        model = NormWearClassifier(
            weight_path=cfg['checkpoint'],
            num_classes=num_classes,
            num_channels=num_channels,
        )

    elif model_name == 'unimts':
        model = UniMTSClassifier(
            checkpoint_path=cfg['checkpoint'],
            num_classes=num_classes,
            num_channels=num_channels,
        )

    elif model_name == 'eldernet':
        model = ElderNetClassifier(
            num_classes=num_classes,
            num_channels=num_channels,
        )

    elif model_name == 'oxfordssl':
        model = OxfordSSLClassifier(
            num_classes=num_classes,
            num_channels=num_channels,
        )

    # === Baseline models ===
    elif model_name == 's4':
        import math
        # S4 l_max must match what was used during training.
        # Read training hparams from the checkpoint directory to recover the
        # original input_size and fs_model used for l_max computation.
        # Try dataset-specific checkpoint first, then fall back to MODEL_CONFIGS default.
        ckpt_path = resolve_dataset_checkpoint(model_name, dataset_name) or cfg['checkpoint']
        train_input_size = input_size_seconds
        train_fs = DATASET_CONFIGS[dataset_name]['fs_data']
        if ckpt_path:
            hparams_path = os.path.join(os.path.dirname(ckpt_path), 'hparams.yaml')
            if os.path.exists(hparams_path):
                import yaml
                with open(hparams_path, 'r') as f:
                    train_hparams = yaml.safe_load(f)
                train_input_size = float(train_hparams.get('input_size', input_size_seconds))
                train_fs = float(train_hparams.get('fs_model', train_fs))
                print(f"  S4: read training hparams: input_size={train_input_size}, fs_model={train_fs}")

        def next_power_of_2(x):
            return 2 ** math.ceil(math.log2(x))

        l_max_raw = int(train_input_size * train_fs)
        l_max_power2 = next_power_of_2(l_max_raw)
        l_max = min(l_max_power2, 1024)
        print(f"  S4: l_max_raw={l_max_raw}, l_max={l_max}")

        model = S4Model(
            d_input=num_channels,
            d_output=num_classes,
            d_state=64,
            d_model=512,
            n_layers=4,
            dropout=0.2,
            l_max=l_max,
            transposed_input=True,
            bidirectional=False,
            layer_norm=True,
            pooling=True,
        )

    elif model_name == 'inception1d':
        model = Inception1d(
            num_classes=num_classes,
            input_channels=num_channels,
            kss=[39, 19, 9],
            depth=6,
            bottleneck_size=32,
            nb_filters=32,
            use_residual=True,
        )

    elif model_name == 'xresnet1d50':
        model = xresnet1d50(
            input_channels=num_channels,
            num_classes=num_classes,
        )

    elif model_name == 'tinyhar':
        fs_data = DATASET_CONFIGS[dataset_name]['fs_data']
        input_size_model = int(input_size_seconds * fs_data)
        model = TinyHAR(
            num_channels=num_channels,
            num_classes=num_classes,
            sequence_length=input_size_model,
            filter_num=64,
            nb_conv_layers=4,
            dropout=0.1,
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Load finetuned checkpoint for foundation models if requested
    if use_finetuned and not cfg.get('is_baseline', False):
        finetuned_path = resolve_checkpoint(model_name, dataset_name)
        if finetuned_path and os.path.exists(finetuned_path):
            print(f"Loading finetuned FM checkpoint: {finetuned_path}")
            import torch
            checkpoint = torch.load(finetuned_path, map_location='cpu', weights_only=False)
            state_dict = checkpoint.get('state_dict', checkpoint)
            # Strip 'model.' prefix (PyTorch Lightning convention)
            cleaned = {}
            for k, v in state_dict.items():
                key = k.replace('model.', '', 1) if k.startswith('model.') else k
                cleaned[key] = v.clone() if isinstance(v, torch.Tensor) else v
            # Filter out keys with shape mismatches (strict=False only handles
            # missing/extra keys, NOT shape mismatches). This is needed e.g. for
            # NormWear's spatial_recon head which is channel-dependent but not
            # part of the feature backbone we care about.
            model_state = model.state_dict()
            compatible = {}
            skipped = []
            for k, v in cleaned.items():
                if k in model_state and v.shape != model_state[k].shape:
                    skipped.append(f"{k}: ckpt {v.shape} vs model {model_state[k].shape}")
                else:
                    compatible[k] = v
            if skipped:
                print(f"  Skipped {len(skipped)} keys with shape mismatch:")
                for s in skipped:
                    print(f"    {s}")
            model.load_state_dict(compatible, strict=False)
            print(f"  Loaded finetuned checkpoint successfully")
        else:
            print(f"WARNING: use_finetuned=True but no finetuned checkpoint for {model_name}")
            if finetuned_path:
                print(f"  Path not found: {finetuned_path}")

    # Load checkpoint for baseline models if available
    if cfg.get('is_baseline', False):
        ckpt_path = resolve_checkpoint(model_name, dataset_name)
        if ckpt_path:
            print(f"  Using checkpoint for {dataset_name}: {ckpt_path}")
        if ckpt_path and os.path.exists(ckpt_path):
            print(f"Loading baseline checkpoint: {ckpt_path}")
            import torch
            checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            state_dict = checkpoint.get('state_dict', checkpoint)
            # Strip 'model.' prefix if present (from PyTorch Lightning)
            # Clone tensors to avoid shared memory issues (e.g. S4 conjugate views)
            cleaned = {}
            for k, v in state_dict.items():
                key = k.replace('model.', '', 1) if k.startswith('model.') else k
                cleaned[key] = v.clone() if isinstance(v, torch.Tensor) else v

            # S4 models use _conj() which creates conjugate views sharing memory.
            # We must break this sharing in the model's own parameters before loading.
            if model_name == 's4':
                for name, param in model.named_parameters():
                    param.data = param.data.clone()
                for name, buf in model.named_buffers():
                    buf.data = buf.data.clone()

            model.load_state_dict(cleaned, strict=False)
            print(f"  Loaded checkpoint successfully")
        else:
            print(f"WARNING: No checkpoint found for {model_name} on {dataset_name}. "
                  f"Using randomly initialized weights. Results will NOT be meaningful.")
            print(f"  Train the model first or provide a checkpoint path.")

    return model


# ============================================================================
# Feature extraction (backbone only, no classifier)
# ============================================================================

def extract_normwear_features(model, x_batch, device):
    """Extract NormWear backbone features using CLS token.

    NormWear: x -> CWT spectrogram -> encoder -> [B, nvar, P+1, 768]
    where position 0 is the CLS token (global summary) and positions 1:
    are patch tokens.  We take the CLS token and mean over nvar (sensor
    variates) to get [B, 768].
    """
    embeddings = model.normwear.get_embedding(
        x_batch.cpu(),
        sampling_rate=50,
        device=device
    )
    # embeddings: [B, nvar, P+1, 768] where P+1 includes CLS at position 0
    # Extract CLS token only, then mean over sensor variates
    features = embeddings[:, :, 0, :]  # [B, nvar, 768]
    features = features.mean(dim=1)    # [B, 768]
    return features.detach().cpu()


def extract_unimts_features(model, x_batch, device):
    """Extract UniMTS backbone features.

    UniMTS: x -> convert_data_format -> ST-GCN backbone -> [B, 512, 1, 1]
    """
    x_converted = model._convert_data_format(x_batch.to(device))
    features = model.backbone(x_converted)  # [B, 512, 1, 1]
    features = features.squeeze(-1).squeeze(-1)  # [B, 512]
    return features.detach().cpu()


def extract_eldernet_features(model, x_batch, device):
    """Extract ElderNet backbone features.

    ElderNet: x -> extract 3 acc channels -> resample to 300 -> backbone -> [B, embed_dim]
    """
    x = x_batch.to(device)
    batch_size = x.shape[0]

    # Extract first 3 channels (accelerometer)
    if x.shape[1] > 3:
        x_acc = x[:, :3, :]
    elif x.shape[1] < 3:
        padding = torch.zeros(batch_size, 3 - x.shape[1], x.shape[2], device=device)
        x_acc = torch.cat([x, padding], dim=1)
    else:
        x_acc = x

    # Resample to 300 samples (10s @ 30Hz)
    target_length = 300
    if x_acc.shape[2] != target_length:
        x_acc = torch.nn.functional.interpolate(
            x_acc, size=target_length, mode='linear', align_corners=False
        )

    # Get embeddings from backbone
    if hasattr(model.eldernet, 'get_representation'):
        features = model.eldernet.get_representation(x_acc)
    elif hasattr(model.eldernet, 'feature_extractor'):
        features = model.eldernet.feature_extractor(x_acc)
    else:
        features = model.eldernet(x_acc)

    if isinstance(features, tuple):
        features = features[0]
    if features.ndim > 2:
        features = features.view(batch_size, -1)

    return features.detach().cpu()


def extract_oxfordssl_features(model, x_batch, device):
    """Extract Oxford SSL backbone features.

    OxfordSSL: x -> extract 3 acc channels -> resample -> feature_extractor -> [B, embed_dim]
    """
    x = x_batch.to(device)
    batch_size = x.shape[0]

    # Extract first 3 channels
    if x.shape[1] > 3:
        x_acc = x[:, :3, :]
    elif x.shape[1] < 3:
        padding = torch.zeros(batch_size, 3 - x.shape[1], x.shape[2], device=device)
        x_acc = torch.cat([x, padding], dim=1)
    else:
        x_acc = x

    # Resample to target length
    target_length = model.target_length
    if x_acc.shape[2] != target_length:
        x_acc = torch.nn.functional.interpolate(
            x_acc, size=target_length, mode='linear', align_corners=False
        )

    # Extract features from SSL backbone
    if hasattr(model.ssl_model, 'feature_extractor'):
        features = model.ssl_model.feature_extractor(x_acc)
    else:
        # Fallback: run full model and hope for intermediate repr
        features = model.ssl_model(x_acc)

    if isinstance(features, tuple):
        features = features[0]
    if features.ndim > 2:
        # Global average pool if we get [B, C, T] from a conv backbone
        features = features.mean(dim=-1) if features.ndim == 3 else features.view(batch_size, -1)

    return features.detach().cpu()


# ============================================================================
# Baseline model feature extraction (backbone only, no classifier)
# ============================================================================

def extract_s4_features(model, x_batch, device):
    """Extract S4 backbone features before the decoder.

    S4: x -> encoder (Conv1d) -> S4 layers -> mean pool -> [B, d_model=512]
    """
    x = x_batch.to(device)
    x = model.encoder(x)  # [B, C, T] -> [B, d_model, T]

    if model.transposed_input is False:
        x = x.transpose(-1, -2)

    for layer, norm, dropout in zip(model.s4_layers, model.norms, model.dropouts):
        z = x
        if model.prenorm:
            z = norm(z.transpose(-1, -2)).transpose(-1, -2) if model.layer_norm else norm(z)
        z, _ = layer(z)
        z = dropout(z)
        x = z + x
        if not model.prenorm:
            x = norm(x.transpose(-1, -2)).transpose(-1, -2) if model.layer_norm else norm(z)

    x = x.transpose(-1, -2)  # [B, d_model, T] -> [B, T, d_model]
    features = x.mean(dim=1)  # [B, d_model]
    return features.detach().cpu()


def extract_inception1d_features(model, x_batch, device):
    """Extract Inception1d backbone features before the final linear layer.

    Inception1d: x -> InceptionBackbone -> AdaptiveConcatPool1d -> Flatten -> [B, 2*n_ks*nb_filters=256]
    """
    x = x_batch.to(device)
    # model.layers[0] = InceptionBackbone, model.layers[1] = head (pool+flatten+linear)
    backbone_out = model.layers[0](x)  # [B, 128, T']

    # Apply pooling and flatten from head, but skip the final linear layer(s)
    head = model.layers[1]
    # head[0] = AdaptiveConcatPool1d, head[1] = Flatten, rest = BN+Dropout+Linear...
    pooled = head[0](backbone_out)  # [B, 256, 1]
    features = head[1](pooled)      # [B, 256] (Flatten)
    return features.detach().cpu()


def extract_xresnet1d50_features(model, x_batch, device):
    """Extract XResNet1d50 backbone features before the final head.

    XResNet1d: x -> stem (3 ConvLayers + MaxPool) -> 4 ResBlocks -> head
    The model is nn.Sequential: [stem0, stem1, stem2, MaxPool, block0..3, head]
    Head = [AdaptiveConcatPool1d, Flatten, BN+Drop+Linear...]
    """
    x = x_batch.to(device)
    # Run everything except the last element (head)
    modules = list(model.children())
    # All but last = stem + blocks
    for m in modules[:-1]:
        x = m(x)
    # x is now [B, C_final, T'] from the last ResBlock

    # Apply pooling and flatten from head, but skip linear layers
    head = modules[-1]
    head_modules = list(head.children())
    pooled = head_modules[0](x)     # AdaptiveConcatPool1d -> [B, 2*C_final, 1]
    features = head_modules[1](pooled)  # Flatten -> [B, 2*C_final]
    return features.detach().cpu()


def extract_tinyhar_features(model, x_batch, device):
    """Extract TinyHAR features before the classifier.

    TinyHAR: x -> Conv2D layers -> CrossChannelAttention -> Aggregation
    -> LSTM -> TemporalAttention -> [B, filter_num=64]
    """
    x = x_batch.to(device)
    x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

    # Handle input shape [B, C, L] -> [B, 1, L, C]
    if x.dim() == 3:
        if x.shape[1] <= model.num_channels and x.shape[2] > x.shape[1]:
            x = x.permute(0, 2, 1).unsqueeze(1)
        else:
            x = x.unsqueeze(1)

    # Part 1: Conv feature extraction
    for layer in model.layers_conv:
        x = layer(x)

    # Permute: [B, F, L', C] -> [B, C, L', F]
    x = x.permute(0, 3, 2, 1)

    # Part 2: Cross-channel self-attention
    x = torch.cat(
        [model.channel_attention(x[:, :, t, :]).unsqueeze(2) for t in range(x.shape[2])],
        dim=2
    )

    x = model.dropout(x)

    # Part 3: Cross-channel aggregation
    x = torch.cat(
        [model.channel_aggregation(x[:, :, t, :]).unsqueeze(1) for t in range(x.shape[2])],
        dim=1
    )
    x = model.activation(x)

    # Part 4: Temporal LSTM
    x, _ = model.temporal_lstm(x)

    # Part 5: Temporal attention -> [B, filter_num]
    features = model.temporal_attention(x)
    return features.detach().cpu()


# Dispatch table
FEATURE_EXTRACTORS = {
    # Foundation models
    'normwear': extract_normwear_features,
    'unimts': extract_unimts_features,
    'eldernet': extract_eldernet_features,
    'oxfordssl': extract_oxfordssl_features,
    # Baseline models
    's4': extract_s4_features,
    'inception1d': extract_inception1d_features,
    'xresnet1d50': extract_xresnet1d50_features,
    'tinyhar': extract_tinyhar_features,
}


# ============================================================================
# Main extraction pipeline
# ============================================================================

def resample_tensor(x, orig_fs, target_fs):
    """Resample a [B, C, T] tensor from orig_fs to target_fs."""
    if abs(orig_fs - target_fs) < 0.1:
        return x
    target_len = int(x.shape[2] * target_fs / orig_fs)
    return torch.nn.functional.interpolate(
        x, size=target_len, mode='linear', align_corners=False
    )


def extract_features_for_model(model_name, dataset_name='pamap2', data_path=None,
                                batch_size=16, gpu_id=0, output_dir=None,
                                use_finetuned=False):
    """Extract backbone features for a single model on a dataset.

    Returns:
        features: torch.Tensor of shape (N_windows, hidden_dim)
        metadata: dict with labels, subject_ids, activity_names, etc.
    """
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*70}")
    print(f"Extracting features: {model_name} on {dataset_name}")
    print(f"Device: {device}")
    print(f"{'='*70}")

    # Load dataset — use position matching finetuned checkpoint
    ds_cfg = DATASET_CONFIGS[dataset_name]
    model_cfg = MODEL_CONFIGS[model_name]
    position = resolve_position(model_name, dataset_name)

    if data_path is None:
        data_path = get_data_path(dataset_name, position)
    print(f"Data path: {data_path} (position: {position})")

    df, memmap, lbl_itos, memmap_start, memmap_length = load_dataset(dataset_name, data_path)

    num_classes = len(lbl_itos)
    n_channels = ds_cfg['n_channels']

    # Create model. input_size is a per-MODEL property — its NATIVE window length
    # (6 s / 10 s), the crop length it was trained on. Concept analysis runs at
    # this native length per model (no 30 s benchmark window here).
    input_size_seconds = MODEL_INPUT_SIZE_SECONDS[model_name]
    model = create_model(
        model_name,
        num_classes=num_classes,
        num_channels=n_channels,
        input_size_seconds=input_size_seconds,
        dataset_name=dataset_name,
        use_finetuned=use_finetuned,
    )
    model.eval()
    model.to(device)

    # Set dataset metadata for UniMTS joint mapping
    if model_name == 'unimts':
        import ast as _ast
        # Get joint mapping from first row
        joint_mapping_raw = df.iloc[0].get('unimts_joint_mapping', None)
        if isinstance(joint_mapping_raw, str):
            try:
                joint_mapping_raw = eval(joint_mapping_raw)
            except Exception:
                joint_mapping_raw = None
        if joint_mapping_raw is not None:
            model.set_sensor_joint_mapping(joint_mapping_raw)
            print(f"  Set UniMTS joint mapping: {joint_mapping_raw}")
        # detailed_channel_mapping intentionally not set — the new per-position
        # channel naming (e.g. wrist_acc_x) is incompatible with the old format
        # expected by _apply_detailed_channel_mapping (acc_x_17).

    # Slice each (long, variable-length) recording into per-model input-length
    # crops at the data sampling rate — equal-sized/stackable, many samples per
    # recording. crop_row_idx maps each crop back to its df row for labels.
    data_fs = ds_cfg['fs_data']
    crop_len_raw = int(round(input_size_seconds * data_fs))
    print("Loading windows from memmap (slicing recordings into input-length crops)...")
    all_windows, crop_row_idx, crop_start = get_windows(
        df, memmap, memmap_start, memmap_length, n_channels, crop_len_raw)
    print(f"Windows shape: {all_windows.shape}  ({len(crop_row_idx)} crops "
          f"from {len(df)} recordings)")

    # Resample to model's expected sampling rate.
    # For baselines (fs_model=None in MODEL_CONFIGS), check if the dataset-specific
    # checkpoint was trained with a different fs_model (stored in hparams.yaml).
    model_fs = MODEL_CONFIGS[model_name]['fs_model']
    data_fs = ds_cfg['fs_data']

    if model_fs is None:
        # Baseline: check dataset-specific checkpoint hparams for actual fs_model
        ds_ckpt = resolve_dataset_checkpoint(model_name, dataset_name)
        if ds_ckpt:
            hparams_path = os.path.join(os.path.dirname(ds_ckpt), 'hparams.yaml')
            if os.path.exists(hparams_path):
                import yaml
                with open(hparams_path, 'r') as f:
                    hp = yaml.safe_load(f)
                hp_fs = hp.get('fs_model')
                if hp_fs and float(hp_fs) != data_fs:
                    model_fs = float(hp_fs)
                    print(f"  Overriding fs_model from checkpoint hparams: {model_fs}Hz")

    if model_fs is not None:
        all_windows = resample_tensor(all_windows, data_fs, model_fs)
        print(f"After resampling ({data_fs}Hz -> {model_fs}Hz): {all_windows.shape}")
    else:
        print(f"Using native dataset frequency ({data_fs}Hz, no resampling)")

    # Trim to the exact native sample count after resampling. get_windows already
    # cut native-length crops (input_size_seconds * fs_data); resampling to the
    # model rate can be off by a sample or two, so snap to input_size * model_fs.
    effective_fs = model_fs if model_fs is not None else data_fs
    target_len = int(round(input_size_seconds * effective_fs))
    all_windows = _centre_crop_or_pad(all_windows, target_len)
    print(f"After centre-crop to {input_size_seconds}s @ {effective_fs}Hz "
          f"({target_len} samples): {all_windows.shape}")

    # Extract features in batches
    extractor = FEATURE_EXTRACTORS[model_name]
    all_features = []

    n_windows = all_windows.shape[0]
    n_batches = (n_windows + batch_size - 1) // batch_size

    with torch.no_grad():
        for i in range(n_batches):
            start = i * batch_size
            end = min(start + batch_size, n_windows)
            x_batch = all_windows[start:end]

            features = extractor(model, x_batch, device)
            all_features.append(features)

            if (i + 1) % 10 == 0 or (i + 1) == n_batches:
                print(f"  Batch {i+1}/{n_batches} done")

    all_features = torch.cat(all_features, dim=0)
    print(f"Extracted features shape: {all_features.shape}")

    # Build per-crop metadata. For annotation-mode datasets (realworld: one
    # recording spans many activities) each crop is labelled by the majority
    # per-frame label over its own frame range; classification datasets fall back
    # to the recording-level label. (See build_crop_metadata.)
    metadata = build_crop_metadata(df, lbl_itos, crop_row_idx,
                                   crop_start=crop_start, crop_len=crop_len_raw,
                                   data_path=data_path)
    metadata.update({
        'model_name': model_name,
        'dataset_name': dataset_name,
        'n_windows': n_windows,
        'feature_dim': all_features.shape[1],
    })

    # Save
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), 'results', 'features')
    os.makedirs(output_dir, exist_ok=True)

    feat_path = os.path.join(output_dir, f'{model_name}_{dataset_name}_features.pt')
    meta_path = os.path.join(output_dir, f'{model_name}_{dataset_name}_metadata.pkl')

    torch.save(all_features, feat_path)
    with open(meta_path, 'wb') as f:
        pickle.dump(metadata, f)

    print(f"Saved features to {feat_path}")
    print(f"Saved metadata to {meta_path}")

    return all_features, metadata


# Also save a shared metadata file (same for all models on same dataset)
def save_shared_metadata(dataset_name='pamap2', data_path=None, output_dir=None, position=None):
    """Save shared metadata that is the same for all models."""
    ds_cfg = DATASET_CONFIGS[dataset_name]
    if data_path is None and position is None:
        position = ds_cfg['positions'][0]  # default to first position
    if data_path is None:
        data_path = get_data_path(dataset_name, position)
    df, _, lbl_itos, _, _ = load_dataset(dataset_name, data_path)

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), 'results', 'features')
    os.makedirs(output_dir, exist_ok=True)

    # Handle different label column names: 'hard_label' (pamap2) vs 'label' (realworld)
    label_col = 'hard_label' if 'hard_label' in df.columns else 'label'
    hard_labels = df[label_col].values.astype(int)

    shared_meta = {
        'dataset_name': dataset_name,
        'hard_labels': hard_labels,
        'subject_ids': df['subject_id'].values,
        'activity_names': [lbl_itos[l] for l in hard_labels],
        'lbl_itos': lbl_itos,
        'splits': df['split'].values,
        'n_windows': len(df),
    }
    # majority_activity_name only exists in some datasets (e.g. pamap2)
    if 'majority_activity_name' in df.columns:
        shared_meta['majority_activity_name'] = df['majority_activity_name'].values
    else:
        # Derive from label + lbl_itos
        shared_meta['majority_activity_name'] = np.array([lbl_itos[l] for l in hard_labels])

    # Save both per-position and default (first position) metadata
    path = os.path.join(output_dir, f'{dataset_name}_{position}_shared_metadata.pkl')
    with open(path, 'wb') as f:
        pickle.dump(shared_meta, f)
    print(f"Saved shared metadata to {path}")

    # Also save without position suffix for backward compatibility
    default_path = os.path.join(output_dir, f'{dataset_name}_shared_metadata.pkl')
    if not os.path.exists(default_path) or position == ds_cfg['positions'][0]:
        with open(default_path, 'wb') as f:
            pickle.dump(shared_meta, f)
        print(f"  (also saved as {default_path})")


def main():
    parser = argparse.ArgumentParser(description='Extract backbone features from FM models')
    parser.add_argument('--model', type=str, default='all',
                        choices=['all'] + list(MODEL_CONFIGS.keys()),
                        help='Model to extract features from')
    parser.add_argument('--dataset', type=str, default='pamap2',
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--data-path', type=str, default=None,
                        help='Override default data path')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--finetuned', action='store_true', default=True,
                        help='Use finetuned checkpoints for FMs (default: True)')
    parser.add_argument('--pretrained', action='store_true',
                        help='Use pretrained (unfinetuned) checkpoints for FMs')
    args = parser.parse_args()

    use_finetuned = not args.pretrained  # --pretrained overrides default --finetuned

    models = list(MODEL_CONFIGS.keys()) if args.model == 'all' else [args.model]

    # Save shared metadata per position (different positions may have different window counts)
    ds_cfg = DATASET_CONFIGS[args.dataset]
    for pos in ds_cfg['positions']:
        save_shared_metadata(args.dataset, args.data_path, args.output_dir, position=pos)

    for model_name in models:
        try:
            extract_features_for_model(
                model_name=model_name,
                dataset_name=args.dataset,
                data_path=args.data_path,
                batch_size=args.batch_size,
                gpu_id=args.gpu,
                output_dir=args.output_dir,
                use_finetuned=use_finetuned,
            )
        except Exception as e:
            print(f"\nERROR extracting {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue


if __name__ == '__main__':
    main()
