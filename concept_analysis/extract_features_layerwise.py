"""
Layer-wise feature extraction for concept discovery.

Extracts intermediate representations from ALL layers of each model
(not just the final layer) for layer-wise concept analysis following
the NLMCD-ALIGN methodology (https://arxiv.org/abs/2412.06639).

Uses PyTorch forward hooks to capture intermediate activations,
adapted from the NLMCD-ALIGN Hook/ThroughModel_in pattern.

Usage:
    python extract_features_layerwise.py --model s4 --dataset realworld2016 --gpu 0
    python extract_features_layerwise.py --model all --dataset realworld2016 --gpu 0
    python extract_features_layerwise.py --model all --dataset realworld2016 --gpu 0 1 2 3
"""

import sys
import os
import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn

# Add fm-benchmarking code to path
FM_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if FM_CODE_DIR not in sys.path:
    sys.path.insert(0, FM_CODE_DIR)

# Reuse infrastructure from existing pipeline
from extract_features import (
    MODEL_CONFIGS, DATASET_CONFIGS, MODEL_INPUT_SIZE_SECONDS,
    load_dataset, get_data_path, get_windows, resample_tensor, create_model,
    _centre_crop_or_pad, build_crop_metadata,
)


# ============================================================================
# Layer registry: defines hookable layers for each model
# ============================================================================

LAYER_REGISTRY = {
    # ---------- Foundation Models ----------
    #
    # NormWear: ViT-style encoder with CLS token.
    # Each EncoderLayer outputs [B*nvar, P+1, 768] where position 0 = CLS token.
    # Following NLMCD-ALIGN, we extract both CLS and SEQ (patch) representations
    # separately. The 'normwear_cls' and 'normwear_seq' entries are virtual —
    # handled by dedicated extraction functions, not the generic hook pipeline.
    'normwear_cls': {
        'n_layers': 12,
        'layer_type': 'native',  # dedicated extraction function
        'dim': 768,
    },
    'normwear_seq': {
        'n_layers': 12,
        'layer_type': 'native',  # dedicated extraction function
        'dim': 768,
    },
    'unimts': {
        'n_layers': 10,
        'hook_paths': [f'backbone.st_gcn_networks.{i}' for i in range(10)],
        'dims': [64, 64, 64, 64, 128, 128, 128, 256, 256, 512],
    },
    'eldernet': {
        # ElderNet (torch.hub: yonbrand/ElderNet) — 5-stage ResNet1D.
        # Each stage has: stem Conv1d → ResBlock1 → ResBlock2 → BN → ReLU → Downsample.
        # We hook at ResBlock granularity to capture how representations evolve
        # within each stage, not just between stages.
        #
        # Layers:                              Output shape
        #   layer1.0  (stem conv, 3→64)        [B, 64, 300]
        #   layer1.1  (ResBlock)               [B, 64, 300]
        #   layer1.2  (ResBlock)               [B, 64, 300]
        #   layer2.1  (ResBlock, 64→128)       [B, 128, 150]
        #   layer2.2  (ResBlock)               [B, 128, 150]
        #   layer3.1  (ResBlock, 128→256)      [B, 256, 75]
        #   layer3.2  (ResBlock)               [B, 256, 75]
        #   layer4.1  (ResBlock, 256→512)      [B, 512, 15]
        #   layer4.2  (ResBlock)               [B, 512, 15]
        #   layer5.0  (conv, 512→1024)         [B, 1024, 3]
        'n_layers': 10,
        'hook_paths': [
            'eldernet.feature_extractor.layer1.0',   # stem conv
            'eldernet.feature_extractor.layer1.1',   # ResBlock
            'eldernet.feature_extractor.layer1.2',   # ResBlock
            'eldernet.feature_extractor.layer2.1',   # ResBlock (after channel expansion)
            'eldernet.feature_extractor.layer2.2',   # ResBlock
            'eldernet.feature_extractor.layer3.1',   # ResBlock
            'eldernet.feature_extractor.layer3.2',   # ResBlock
            'eldernet.feature_extractor.layer4.1',   # ResBlock
            'eldernet.feature_extractor.layer4.2',   # ResBlock
            'eldernet.feature_extractor.layer5.0',   # final conv
        ],
        'dims': [64, 64, 64, 128, 128, 256, 256, 512, 512, 1024],
    },
    'oxfordssl': {
        # OxfordSSL (torch.hub: OxWearables/ssl-wearables) — 5-stage ResNet1D.
        # Identical architecture to ElderNet, hooked at ResBlock granularity.
        'n_layers': 10,
        'hook_paths': [
            'ssl_model.feature_extractor.layer1.0',   # stem conv
            'ssl_model.feature_extractor.layer1.1',   # ResBlock
            'ssl_model.feature_extractor.layer1.2',   # ResBlock
            'ssl_model.feature_extractor.layer2.1',   # ResBlock
            'ssl_model.feature_extractor.layer2.2',   # ResBlock
            'ssl_model.feature_extractor.layer3.1',   # ResBlock
            'ssl_model.feature_extractor.layer3.2',   # ResBlock
            'ssl_model.feature_extractor.layer4.1',   # ResBlock
            'ssl_model.feature_extractor.layer4.2',   # ResBlock
            'ssl_model.feature_extractor.layer5.0',   # final conv
        ],
        'dims': [64, 64, 64, 128, 128, 256, 256, 512, 512, 1024],
    },

    # ---------- Baseline Models ----------
    's4': {
        'n_layers': 4,
        'hook_paths': [f's4_layers.{i}' for i in range(4)],
        'dim': 512,
    },
    'inception1d': {
        'n_layers': 6,
        'hook_paths': [f'layers.0.im.{i}' for i in range(6)],
        'dim': 128,  # (len(kss)+1) * nb_filters = 4*32
    },
    'xresnet1d50': {
        # XResNet1d is nn.Sequential: [stem0..2, maxpool, stage0..3, head]
        # ResNet50 uses layers=[3, 4, 6, 3] = 16 ResBlocks total.
        # Standard ResNet50 channel progression: [64,128,256,512] * expansion=4.
        # Hook every individual ResBlock for fine-grained CKA analysis.
        'n_layers': 16,
        'hook_paths': [
            # Stage 0 (seq idx 4): 3 ResBlocks, 64*4=256 channels
            '4.0', '4.1', '4.2',
            # Stage 1 (seq idx 5): 4 ResBlocks, 128*4=512 channels
            '5.0', '5.1', '5.2', '5.3',
            # Stage 2 (seq idx 6): 6 ResBlocks, 256*4=1024 channels
            '6.0', '6.1', '6.2', '6.3', '6.4', '6.5',
            # Stage 3 (seq idx 7): 3 ResBlocks, 512*4=2048 channels
            '7.0', '7.1', '7.2',
        ],
        'dims': [256]*3 + [512]*4 + [1024]*6 + [2048]*3,
    },
    'tinyhar': {
        # TinyHAR has two processing phases:
        #   (1) 4 conv blocks (layers_conv.0..3): spatial feature extraction
        #   (2) 4 post-conv stages: channel_attention, channel_aggregation,
        #       temporal_lstm, temporal_attention
        # We hook all 8 stages to capture the full processing pipeline.
        'n_layers': 8,
        'hook_paths': [
            'layers_conv.0', 'layers_conv.1', 'layers_conv.2', 'layers_conv.3',
            'channel_attention', 'channel_aggregation',
            'temporal_lstm', 'temporal_attention',
        ],
        'dims': [64, 64, 64, 64, 64, 64, 64, 64],  # all stages use filter_num=64
    },
}

# Exclude baselines (use finetuned checkpoints, not pretrained) and MonoSelfPAB
# (unreliable performance — likely incorrect preprocessing pipeline).
# Only pretrained foundation models are used for layerwise concept analysis.
BASELINE_MODELS = {'s4', 'inception1d', 'tinyhar'}
EXCLUDED_MODELS = BASELINE_MODELS

# NormWear is split into CLS/SEQ variants, but only the CLS representation was
# used for the paper, so 'normwear' requests map to CLS only. (The 'normwear_seq'
# entry remains in LAYER_REGISTRY for the dedicated extraction dispatch, but is
# not produced by default.)
NORMWEAR_VARIANTS = ('normwear_cls',)


# ============================================================================
# Hook class (adapted from NLMCD-ALIGN source/data/imagenet.py)
# ============================================================================

class Hook:
    """Captures intermediate layer outputs via PyTorch forward hooks."""

    def __init__(self):
        self.hooked = None

    def __call__(self, module, module_in, module_out):
        # Some modules return tuples (e.g., S4 returns (output, state))
        if isinstance(module_out, tuple):
            self.hooked = module_out[0]
        else:
            self.hooked = module_out

    def clear(self):
        self.hooked = None


def get_submodule(model, path):
    """Navigate dotted path to get a submodule (e.g., 'backbone.st_gcn_networks.0')."""
    parts = path.split('.')
    m = model
    for p in parts:
        if p.isdigit():
            m = m[int(p)]
        else:
            m = getattr(m, p)
    return m


# ============================================================================
# Pooling: normalize any layer output to [B, D]
# ============================================================================

def pool_to_2d(tensor, model_name, layer_idx):
    """Pool a layer's output tensor to shape [B, D].

    Different models/layers produce different shapes:
    - [B, D, T]       : 1D conv output (S4, Inception, XResNet) → mean over T
    - [B, T, D]       : transformer output (MonoSelfPAB) → mean over T
    - [B, D, T, V]    : graph conv output (UniMTS) → mean over T, V
    - [B, F, T', C]   : 2D conv output (TinyHAR) → mean over T', C
    - [B*nvar, P, E]  : NormWear patches (handled separately)
    """
    if tensor.ndim == 2:
        return tensor  # already [B, D]

    if model_name == 'unimts':
        # ST-GCN output: [B*M, C, T, V] → mean over T and V
        if tensor.ndim == 4:
            return tensor.mean(dim=[2, 3])  # [B*M, C]
        elif tensor.ndim == 3:
            return tensor.mean(dim=2)

    elif model_name == 's4':
        # S4 layers output: [B, D, L] (transposed) → mean over L
        if tensor.ndim == 3:
            return tensor.mean(dim=2)

    elif model_name == 'inception1d':
        # InceptionBlock1d: [B, C, T] → mean over T
        if tensor.ndim == 3:
            return tensor.mean(dim=2)

    elif model_name == 'xresnet1d50':
        # ResBlock: [B, C, T] → mean over T
        if tensor.ndim == 3:
            return tensor.mean(dim=2)

    elif model_name in ('eldernet', 'oxfordssl'):
        # ResNet stages: [B, C, T] → mean over T
        if tensor.ndim == 3:
            return tensor.mean(dim=2)

    elif model_name == 'tinyhar':
        if tensor.ndim == 4:
            return tensor.mean(dim=[2, 3])  # [B, F, T', C] → [B, F]
        elif tensor.ndim == 3:
            # [B, C, F] or [B, T', F] — pool dim 1
            return tensor.mean(dim=1)

    return tensor


# ============================================================================
# NormWear: CLS and SEQ token extraction
# ============================================================================
#
# Each EncoderLayer outputs [B*nvar, P+1, 768]:
#   - Position 0:   CLS token (global summary)
#   - Positions 1:: SEQ tokens (patch-level representations)

def extract_normwear_layers_with_hooks(model, x_batch, device, token_mode='cls'):
    """Extract NormWear layer representations using hooks on encoder_blocks.

    Args:
        model: NormWearClassifier instance
        x_batch: input tensor [B, C, T]
        device: torch device
        token_mode: 'cls' = CLS token only, 'seq' = mean of patch tokens

    Each encoder block outputs [B*nvar, P+1, 768] (P patches + 1 CLS token).

    CLS mode:  out[:, 0, :]       → [B*nvar, 768] → reshape → mean over nvar → [B, 768]
    SEQ mode:  out[:, 1:, :].mean(dim=1) → [B*nvar, 768] → reshape → mean over nvar → [B, 768]
    """
    hooks = []
    hook_objs = []
    n_layers = 12

    for i in range(n_layers):
        h = Hook()
        handle = model.normwear.backbone.encoder_blocks[i].register_forward_hook(h)
        hooks.append(handle)
        hook_objs.append(h)

    # Forward pass
    _ = model.normwear.get_embedding(x_batch.cpu(), sampling_rate=50, device=device)

    # Collect and pool
    features_per_layer = []
    batch_size = x_batch.shape[0]
    for h in hook_objs:
        out = h.hooked  # [B*nvar, P+1, 768]

        if token_mode == 'cls':
            # CLS token at position 0
            pooled = out[:, 0, :]  # [B*nvar, 768]
        else:
            # SEQ tokens: mean over patch positions (excluding CLS)
            pooled = out[:, 1:, :].mean(dim=1)  # [B*nvar, 768]

        # Reshape to [B, nvar, 768] and mean over nvar (sensor variates)
        nvar = pooled.shape[0] // batch_size
        if nvar > 1:
            pooled = pooled.view(batch_size, nvar, -1).mean(dim=1)  # [B, 768]
        features_per_layer.append(pooled.detach().cpu())

    # Remove hooks
    for handle in hooks:
        handle.remove()

    return features_per_layer


# ============================================================================
# Generic hook-based extraction for all other models
# ============================================================================

def extract_layers_with_hooks(model, model_name, x_batch, device):
    """Extract all layer features using forward hooks.

    Returns list of tensors, one per layer, each shape [B, D].
    """
    reg = LAYER_REGISTRY[model_name]
    n_layers = reg['n_layers']

    # Register hooks
    hooks = []
    hook_objs = []

    if 'hook_paths' in reg:
        for path in reg['hook_paths']:
            h = Hook()
            submodule = get_submodule(model, path)
            handle = submodule.register_forward_hook(h)
            hooks.append(handle)
            hook_objs.append(h)
    elif 'hook_indices' in reg:
        # XResNet1d: nn.Sequential indexed by integer
        for idx in reg['hook_indices']:
            h = Hook()
            handle = model[idx].register_forward_hook(h)
            hooks.append(handle)
            hook_objs.append(h)

    # Forward pass (we don't need the output, just the hooked intermediates)
    x = x_batch.to(device)
    with torch.no_grad():
        _ = model(x)

    # Collect and pool
    features_per_layer = []
    for i, h in enumerate(hook_objs):
        out = h.hooked
        if out is None:
            print(f"  WARNING: Hook {i} returned None for {model_name}")
            features_per_layer.append(None)
            continue
        pooled = pool_to_2d(out, model_name, i)
        features_per_layer.append(pooled.detach().cpu())

    # Remove hooks
    for handle in hooks:
        handle.remove()

    return features_per_layer


# ============================================================================
# Main extraction pipeline
# ============================================================================

def _resolve_model_name(model_name):
    """Map registry model_name to the actual MODEL_CONFIGS key for loading.

    normwear_cls / normwear_seq  →  'normwear'   (same model, different pooling)
    everything else              →  identity
    """
    if model_name in NORMWEAR_VARIANTS:
        return 'normwear'
    return model_name


def extract_all_layers(model_name, dataset_name='realworld2016', batch_size=16,
                       gpu_id=0, output_dir=None, use_finetuned=False):
    """Extract features from all layers of a model.

    Returns:
        dict mapping layer_idx -> torch.Tensor of shape (N, D)
    """
    if model_name in EXCLUDED_MODELS and not use_finetuned:
        print(f"Skipping {model_name}: excluded from pretrained layer-wise analysis. "
              f"Use --finetuned to include baseline models.")
        return None

    if model_name not in LAYER_REGISTRY:
        print(f"Skipping {model_name}: no layer registry entry")
        return None

    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    reg = LAYER_REGISTRY[model_name]
    n_layers = reg['n_layers']

    # Resolve to actual model config key
    config_name = _resolve_model_name(model_name)

    print(f"\n{'='*70}")
    print(f"Layer-wise extraction: {model_name} ({n_layers} layers) on {dataset_name}")
    if config_name != model_name:
        print(f"  (config key: {config_name})")
    print(f"Device: {device}")
    print(f"{'='*70}")

    # Load dataset — use position matching finetuned checkpoint
    ds_cfg = DATASET_CONFIGS[dataset_name]
    model_cfg = MODEL_CONFIGS[config_name]
    from extract_features import resolve_position
    position = resolve_position(config_name, dataset_name)
    data_path = get_data_path(dataset_name, position)
    print(f"Data path: {data_path} (position: {position})")

    df, memmap, lbl_itos, memmap_start, memmap_length = load_dataset(dataset_name, data_path)

    num_classes = len(lbl_itos)
    n_channels = ds_cfg['n_channels']

    # Create model. Per-MODEL crop length (6 s / 10 s), not per-dataset.
    input_size_seconds = MODEL_INPUT_SIZE_SECONDS[config_name]
    model = create_model(
        config_name,
        num_classes=num_classes,
        num_channels=n_channels,
        input_size_seconds=input_size_seconds,
        dataset_name=dataset_name,
        use_finetuned=use_finetuned,
    )
    model.eval()
    model.to(device)

    # Set dataset metadata for UniMTS
    if config_name == 'unimts':
        joint_mapping_raw = df.iloc[0].get('unimts_joint_mapping', None)
        if isinstance(joint_mapping_raw, str):
            try:
                joint_mapping_raw = eval(joint_mapping_raw)
            except Exception:
                joint_mapping_raw = None
        if joint_mapping_raw is not None:
            model.set_sensor_joint_mapping(joint_mapping_raw)
            print(f"  Set UniMTS joint mapping: {joint_mapping_raw}")

    # Slice each (long, variable-length) recording into per-model input-length
    # crops at the data rate — equal-sized/stackable, many samples per recording.
    data_fs = ds_cfg['fs_data']
    crop_len_raw = int(round(input_size_seconds * data_fs))
    print("Loading windows from memmap (slicing recordings into input-length crops)...")
    all_windows, crop_row_idx, crop_start = get_windows(
        df, memmap, memmap_start, memmap_length, n_channels, crop_len_raw)
    print(f"Windows shape: {all_windows.shape}  ({len(crop_row_idx)} crops "
          f"from {len(df)} recordings)")

    # Resample if needed.
    # For baselines (fs_model=None), check dataset-specific checkpoint hparams
    # since the model may have been trained with a different fs_model.
    from extract_features import resolve_checkpoint
    model_fs = MODEL_CONFIGS[config_name]['fs_model']

    if model_fs is None:
        ds_ckpt = resolve_checkpoint(config_name, dataset_name)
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
        print(f"Using native dataset frequency ({data_fs}Hz)")

    # Trim to the exact native sample count after resampling (crops are already
    # native length from get_windows; resampling can be off by a sample or two).
    effective_fs = model_fs if model_fs is not None else data_fs
    target_len = int(round(input_size_seconds * effective_fs))
    all_windows = _centre_crop_or_pad(all_windows, target_len)
    print(f"After centre-crop to {input_size_seconds}s @ {effective_fs}Hz "
          f"({target_len} samples): {all_windows.shape}")

    # Determine NormWear token mode
    normwear_token_mode = None
    if model_name == 'normwear_cls':
        normwear_token_mode = 'cls'
    elif model_name == 'normwear_seq':
        normwear_token_mode = 'seq'

    # Extract features in batches, collecting per-layer results
    n_windows = all_windows.shape[0]
    n_batches = (n_windows + batch_size - 1) // batch_size
    all_layer_features = [[] for _ in range(n_layers)]

    with torch.no_grad():
        for i in range(n_batches):
            start = i * batch_size
            end = min(start + batch_size, n_windows)
            x_batch = all_windows[start:end]

            if normwear_token_mode is not None:
                layer_feats = extract_normwear_layers_with_hooks(
                    model, x_batch, device,
                    token_mode=normwear_token_mode,
                )
            else:
                layer_feats = extract_layers_with_hooks(
                    model, model_name, x_batch, device
                )

            for layer_idx, feat in enumerate(layer_feats):
                if feat is not None:
                    all_layer_features[layer_idx].append(feat)

            if (i + 1) % 10 == 0 or (i + 1) == n_batches:
                print(f"  Batch {i+1}/{n_batches} done")

    # Concatenate batches per layer
    result = {}
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), 'results', 'layerwise', 'features')
    os.makedirs(output_dir, exist_ok=True)

    for layer_idx in range(n_layers):
        if all_layer_features[layer_idx]:
            features = torch.cat(all_layer_features[layer_idx], dim=0)
            result[layer_idx] = features
            print(f"  Layer {layer_idx}: {features.shape}")

            # Save
            feat_path = os.path.join(
                output_dir, f'{model_name}_{dataset_name}_layer{layer_idx}_features.pt'
            )
            torch.save(features, feat_path)
        else:
            print(f"  Layer {layer_idx}: NO FEATURES (hook failed)")

    # Save per-crop metadata once per model (labels for figure UMAP colouring).
    # Annotation-mode datasets use per-frame majority labels (crop_start+crop_len).
    meta = build_crop_metadata(df, lbl_itos, crop_row_idx,
                               crop_start=crop_start, crop_len=crop_len_raw,
                               data_path=data_path)
    meta_path = os.path.join(output_dir, f'{model_name}_{dataset_name}_metadata.pkl')
    with open(meta_path, 'wb') as fh:
        pickle.dump(meta, fh)
    print(f"  Saved metadata: {os.path.basename(meta_path)} "
          f"({len(meta['hard_labels'])} crops, {len(meta['lbl_itos'])} classes)")

    print(f"\nSaved {len(result)} layer feature files to {output_dir}")
    return result


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Extract layer-wise features for concept analysis'
    )
    parser.add_argument('--model', type=str, default='all',
                        help='Model name or "all"')
    parser.add_argument('--dataset', type=str, default='realworld2016',
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--gpu', type=int, nargs='+', default=[0],
                        help='GPU ID(s) to use. Multiple IDs enable parallel extraction.')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--finetuned', action='store_true',
                        help='Use finetuned checkpoints for FMs (default: pretrained)')
    args = parser.parse_args()

    if args.model == 'all':
        # When --finetuned, include baselines (they have finetuned checkpoints too).
        if args.finetuned:
            models = [m for m in LAYER_REGISTRY.keys() if m in EXCLUDED_MODELS]
        else:
            models = [m for m in LAYER_REGISTRY.keys() if m not in EXCLUDED_MODELS]
    elif args.model == 'normwear':
        models = list(NORMWEAR_VARIANTS)
    else:
        models = [args.model]

    gpu_ids = args.gpu

    if len(gpu_ids) == 1:
        # Sequential
        for model_name in models:
            try:
                extract_all_layers(
                    model_name=model_name,
                    dataset_name=args.dataset,
                    batch_size=args.batch_size,
                    gpu_id=gpu_ids[0],
                    output_dir=args.output_dir,
                    use_finetuned=args.finetuned,
                )
            except Exception as e:
                print(f"\nERROR extracting layers for {model_name}: {e}")
                import traceback
                traceback.print_exc()
                continue
    else:
        # Parallel across GPUs
        from queue import Queue
        from threading import Thread

        gpu_queue = Queue()
        for gid in gpu_ids:
            gpu_queue.put(gid)

        job_queue = Queue()
        for model_name in models:
            job_queue.put(model_name)

        def _extraction_worker():
            while True:
                model_name = job_queue.get()
                if model_name is None:
                    job_queue.task_done()
                    break
                gpu_id = gpu_queue.get()
                try:
                    extract_all_layers(
                        model_name=model_name,
                        dataset_name=args.dataset,
                        batch_size=args.batch_size,
                        gpu_id=gpu_id,
                        output_dir=args.output_dir,
                        use_finetuned=args.finetuned,
                    )
                except Exception as e:
                    print(f"\nERROR extracting layers for {model_name}: {e}")
                    import traceback
                    traceback.print_exc()
                finally:
                    gpu_queue.put(gpu_id)
                    job_queue.task_done()

        n_workers = min(len(gpu_ids), len(models))
        workers = []
        for _ in range(n_workers):
            t = Thread(target=_extraction_worker)
            t.start()
            workers.append(t)

        for _ in range(n_workers):
            job_queue.put(None)

        job_queue.join()
        for t in workers:
            t.join()


if __name__ == '__main__':
    main()
