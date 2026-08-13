import numpy as np
import pandas as pd
from pathlib import Path
from lite.base import Main_Lite

_REPO_ROOT = Path(__file__).resolve().parent.parent
from clinical_ts.models.movement import NormWearClassifier, UniMTSClassifier, TinyHAR
from clinical_ts.models.xresnet1d import xresnet1d50
from clinical_ts.models.inception1d import Inception1d
from clinical_ts.models.s4_model import S4Model
import torch.nn.functional as F
import torch
import torch.nn as nn


def _bootstrap_mae(targs, preds):
    """Calculate MAE for bootstrap - must be module-level for pickling."""
    return np.mean(np.abs(preds - targs))


def _bootstrap_mse(targs, preds):
    """Calculate MSE for bootstrap - must be module-level for pickling."""
    return np.mean((preds - targs) ** 2)


def _bootstrap_rmse(targs, preds):
    """Calculate RMSE for bootstrap - must be module-level for pickling."""
    return np.sqrt(np.mean((preds - targs) ** 2))


def _bootstrap_eval_scores_flat(targs, preds, classes=None):
    """
    Calculate classification metrics for bootstrap - must be module-level for pickling.
    Returns metrics as a flat numpy array for bootstrap confidence intervals.
    """
    from clinical_ts.utils.eval_utils_cafa import eval_scores

    if classes is not None:
        classes = [str(c) for c in classes]

    # eval_scores expects 2D binary arrays
    result = eval_scores(targs, preds, classes=classes, full_output=True)

    metrics_list = []

    if 'label_AUC' in result and isinstance(result['label_AUC'], dict):
        metrics_list.extend(list(result['label_AUC'].values()))

    for metric_name in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'cohen_kappa',
                        'recall_at_1', 'recall_at_2', 'recall_at_3', 'recall_at_5', 'mrr',
                        'precision_micro', 'recall_micro', 'f1_micro']:
        if metric_name in result and not np.isnan(result[metric_name]):
            metrics_list.append(result[metric_name])

    return np.array(metrics_list) if len(metrics_list) > 0 else np.array([])


class Main_Lite_Movement(Main_Lite):

    # Known sensor positions that can appear as suffixes in dataset variant names
    _KNOWN_POSITIONS = [
        "wrist", "chest", "ankle", "thigh", "lower_back", "waist",
        "phone", "front_right_hip",
        "forearm", "head", "shin", "upperarm",  # realworld2016 positions
    ]

    @staticmethod
    def _get_base_dataset_name(variant_name):
        """Extract the base dataset name from a variant name.

        Strips demographics suffix, position suffix, preserves binary/multiclass.
        Examples:
            'pamap2_chest'                   -> 'pamap2'
            'pamap2_chest_demographics_age'  -> 'pamap2'
            'wesad_demographics_age'         -> 'wesad'
            'harth_lower_back'               -> 'harth'
            'kfall'                          -> 'kfall'
        """
        import re
        # Strip demographics suffix first
        name = re.sub(r'_demographics_\w+$', '', variant_name)
        # Capture and strip binary/multiclass suffix (will re-add after position strip)
        task_suffix = ""
        match = re.search(r'_(binary|multiclass)$', name)
        if match:
            task_suffix = match.group(0)
            name = name[:match.start()]
        # Strip known position suffix
        for pos in Main_Lite_Movement._KNOWN_POSITIONS:
            if name.endswith('_' + pos):
                name = name[:-len('_' + pos)]
                break
        return name + task_suffix

    def __init__(self, hparams):
        super().__init__(hparams)

        self.label_column = "soft_labels"

        ds = self._get_base_dataset_name(hparams.finetune_dataset)

        # ── Demographics tasks (detected from full variant name) ──
        if hparams.finetune_dataset.endswith("_age") or hparams.finetune_dataset.endswith("_weight") or hparams.finetune_dataset.endswith("_height"):
            num_classes = 1
            task = "regression"
            self.label_column = "label"
            print(f"Demographic regression task")

        # ── Activity recognition datasets (matched by base name) ──
        # All HAR datasets are multi-label DETECTION tasks: the per-window target
        # is a fractional vector (per-class frame fraction); a class counts as
        # "present" if its fraction > 0. Trained with BCE-with-logits.
        elif ds == "pamap2":
            num_classes = 10
            task = "classification_multi"
        elif ds == "harth":
            num_classes = 8
            task = "classification_multi"
        elif ds == "uschad":
            num_classes = 12
            task = "classification_multi"
        elif ds == "dualsleep":
            num_classes = 6
            task = "classification_multi"
        elif ds == "kfall":
            num_classes = 36
            task = "classification_multi"
        elif ds == "har70plus":
            num_classes = 7
            task = "classification_multi"
        elif ds == "wesad":
            num_classes = 5
            task = "classification_multi"
        elif ds == "sisfall":
            num_classes = 34
            task = "classification_multi"
        elif ds.startswith("realworld"):
            num_classes = 8
            task = "classification_multi"
        elif ds == "wisdm":
            num_classes = 6
            task = "classification_multi"
        else:
            # Use num_classes from hparams if provided, otherwise warn
            if hasattr(hparams, 'num_classes') and hparams.num_classes is not None:
                num_classes = hparams.num_classes
                # Infer task type from num_classes if not explicitly specified
                if num_classes == 1:
                    task = "regression"
                else:
                    task = "classification_multi"
                print(f"Using hparams.num_classes={num_classes} with inferred task: {task}")
            else:
                print(f"WARNING: Unknown dataset {hparams.finetune_dataset}, please specify num_classes in hparams and dataset.")
                num_classes = 2  # Safe default
                task = "classification_multi"

        # Dynamic num_classes: the hardcoded per-dataset counts above can become
        # stale once incomplete-class removal (classes not performed by all
        # subjects) drops classes at prep time. For classification tasks, trust
        # the prepped lbl_itos.pkl (the actual label space on disk) over the
        # hardcoded value. Regression (num_classes=1) is left untouched.
        if task != "regression":
            try:
                import pickle as _pkl
                _data0 = str(getattr(hparams, "data", "")).split(",")[0].strip()
                if _data0:
                    _lbl_path = Path(_data0) / "lbl_itos.pkl"
                    if _lbl_path.exists():
                        with open(_lbl_path, "rb") as _f:
                            _lbl_itos = _pkl.load(_f)
                        _actual = len(_lbl_itos)
                        if _actual > 0 and _actual != num_classes:
                            print(f"  num_classes: overriding hardcoded {num_classes} -> "
                                  f"{_actual} from prepped lbl_itos.pkl "
                                  f"(incomplete-class removal may have changed the label space)")
                            num_classes = _actual
            except Exception as _e:
                print(f"  num_classes: could not read lbl_itos.pkl ({_e}); "
                      f"keeping hardcoded {num_classes}")

        print(f"Using {num_classes} classes for {hparams.finetune_dataset} with task: {task}")

        # Update hparams with detected num_classes and task_type (important for evaluation)
        # NOTE: We must update BOTH hparams (the parameter) AND self.hparams (the saved copy)
        # because self.save_hyperparameters() in the base class creates a copy BEFORE we detect num_classes
        hparams.num_classes = num_classes
        hparams.task_type = task
        self.hparams.num_classes = num_classes  # Update saved copy for _replace_with_query_attention_head
        self.hparams.task_type = task
        self.task_type = task  

        ###################################################################################################
        # Prepare loss function
        ###################################################################################################
        if task == "classification_multi":
            self.criterion = F.binary_cross_entropy_with_logits
        elif task == "regression":
            self.criterion = F.mse_loss

        # Calculate input size for model (will be recalculated for foundation models)
        input_size_model = int(self.hparams.input_size * self.hparams.fs_model)

        if hasattr(hparams, 'architecture'):
            arch = hparams.architecture.lower()

            if arch in ["xresnet1d50", "inception1d", "s4"]:
                if hparams.fs_model != hparams.fs_data:
                    print(f"Baseline model detected: Setting fs_model from {hparams.fs_model} to {hparams.fs_data} Hz (native dataset frequency)")
                    hparams.fs_model = float(hparams.fs_data)
                    # Recalculate input_size_model with correct frequency
                    input_size_model = int(self.hparams.input_size * hparams.fs_model)

            if hparams.architecture == "xresnet1d50":
                self.model = xresnet1d50(input_channels=hparams.input_channels, num_classes=num_classes)
            elif hparams.architecture == "inception1d":
                self.model = Inception1d(
                    num_classes=num_classes,
                    input_channels=hparams.input_channels,
                    kss=[39, 19, 9],
                    depth=6,
                    bottleneck_size=32,
                    nb_filters=32,
                    use_residual=True
                )
            elif hparams.architecture == "s4":
                # Configure S4 with more conservative parameters to avoid CUDA issues
                # Round l_max to next power of 2 to avoid cuFFT issues with half precision
                import math
                def next_power_of_2(x):
                    return 2 ** math.ceil(math.log2(x))

                l_max_raw = int(self.hparams.input_size * hparams.fs_model)
                l_max_power2 = next_power_of_2(l_max_raw)
                print(f"Adjusting S4 l_max from {l_max_raw} to {l_max_power2} (next power of 2) for cuFFT compatibility")

                try:
                    self.model = S4Model(
                        d_input=hparams.input_channels,
                        d_output=num_classes,
                        d_state=64,  
                        d_model=512,  
                        n_layers=4,   
                        dropout=0.2,
                        l_max=min(l_max_power2, 1024),  # Use power-of-2 length, cap at 1024
                        transposed_input=True,
                        bidirectional=False,  # Disable bidirectional to reduce complexity
                        layer_norm=True,      # Use LayerNorm instead of BatchNorm
                        pooling=True          # Enable pooling for classification
                    )
                    print(f"S4 Model created with d_model={512}, d_state={64}, n_layers={4}, l_max={min(l_max_power2, 1024)}")
                except Exception as e:
                    print(f"Failed to create S4 model with standard config: {e}")
                    print("Falling back to minimal S4 configuration...")
                    # Fallback to very minimal configuration
                    self.model = S4Model(
                        d_input=hparams.input_channels,
                        d_output=num_classes,
                        d_state=16,   # Very small state
                        d_model=128,  # Small model
                        n_layers=1,   # Single layer
                        dropout=0.1,
                        l_max=512,    # Power-of-2 sequences
                        transposed_input=True,
                        bidirectional=False,
                        layer_norm=True,
                        pooling=True
                    )
                    print(f"Using minimal S4 configuration: d_model=128, d_state=16, n_layers=1")
            elif arch in ["normwear", "normwear_upstream"]:
                print("Loading NormWear model...")
                weight_path = getattr(hparams, 'upstream_model_path', None)
                if weight_path is None:
                    # Use default NormWear checkpoint path (resolved against repo root).
                    weight_path = str(_REPO_ROOT / "checkpoints" / "normwear" /
                                      "normwear_last_checkpoint-15470-correct.pth")
                    print(f"Using default NormWear checkpoint: {weight_path}")

                # Override fs_model to match NormWear's training frequency (65 Hz)
                print(f"Overriding fs_model from {hparams.fs_model} to 65 Hz (NormWear training frequency)")
                hparams.fs_model = 65.0  # NormWear was trained at 65 Hz

                # num_channels MUST match the data: NormWear emits one variable
                # per input channel ([batch, nvar, patches, 768]) and the upstream
                # ClassificationHead is nvar-dependent (Linear over nvar*768).
                # Passing the wrong count silently builds a mismatched head.
                self.model = NormWearClassifier(
                    weight_path=weight_path,
                    num_classes=num_classes,
                    num_channels=hparams.input_channels,
                )
            elif arch in ["unimts", "unimts_upstream"]:
                print("Loading UniMTS model...")
                checkpoint_path = getattr(hparams, 'upstream_model_path', None)
                if checkpoint_path is None:
                    checkpoint_path = str(_REPO_ROOT / "checkpoints" / "unimts" / "UniMTS.pth")
                    print(f"Using default UniMTS checkpoint: {checkpoint_path}")

                # Override fs_model to match UniMTS's training frequency (20 Hz)
                print(f"Overriding fs_model from {hparams.fs_model} to 20 Hz (UniMTS training frequency)")
                hparams.fs_model = 20.0  # UniMTS was trained at 20 Hz

                self.model = UniMTSClassifier(
                    checkpoint_path=checkpoint_path,
                    num_classes=num_classes,
                    num_channels=hparams.input_channels
                )
            elif arch in ["eldernet", "eldernet_ssl", "eldernet_ft"]:
                print("Loading ElderNet model...")

                print(f"Overriding fs_model from {hparams.fs_model} to 30 Hz (ElderNet training frequency)")
                hparams.fs_model = 30.0  

                # Determine checkpoint type (SSL or fine-tuned)
                checkpoint_type = 'ft' if 'ft' in arch else 'ssl'

                from clinical_ts.models.movement import ElderNetClassifier
                self.model = ElderNetClassifier(
                    num_classes=num_classes,
                    num_channels=hparams.input_channels,
                    checkpoint_type=checkpoint_type,
                    finetune_all=getattr(hparams, 'finetune', False)
                )
            elif arch in ["oxfordssl", "oxford_ssl", "harnet", "harnet5", "harnet10", "harnet30"]:
                print("Loading Oxford SSL model...")

                # Override fs_model to match Oxford SSL's training frequency (30 Hz)
                print(f"Overriding fs_model from {hparams.fs_model} to 30 Hz (Oxford SSL training frequency)")
                hparams.fs_model = 30.0  # Oxford SSL was trained at 30 Hz

                # Determine window size from architecture name
                if 'harnet5' in arch or arch == 'harnet5':
                    window_size = 5
                elif 'harnet30' in arch or arch == 'harnet30':
                    window_size = 30
                else:
                    # Default to harnet10
                    window_size = int(hparams.input_size) if hparams.input_size in [5, 10, 30] else 10

                from clinical_ts.models.movement import OxfordSSLClassifier
                self.model = OxfordSSLClassifier(
                    num_classes=num_classes,
                    num_channels=hparams.input_channels,
                    window_size=window_size,
                    pretrained_dataset='ukb',  # UK Biobank pretrained
                    finetune_all=getattr(hparams, 'finetune', False)
                )
            elif arch in ["tinyhar", "tiny_har"]:
                print("Loading TinyHAR model (domain-specific baseline)...")

                # TinyHAR parameters
                filter_num = getattr(hparams, 'tinyhar_filters', 64)
                nb_conv_layers = getattr(hparams, 'tinyhar_conv_layers', 4)
                tinyhar_dropout = getattr(hparams, 'tinyhar_dropout', 0.1)

                self.model = TinyHAR(
                    num_channels=hparams.input_channels,
                    num_classes=num_classes,
                    sequence_length=input_size_model,
                    filter_num=filter_num,
                    nb_conv_layers=nb_conv_layers,
                    dropout=tinyhar_dropout
                )
            else:
                raise ValueError(f"Unknown architecture: {hparams.architecture}. Supported: xresnet1d50, inception1d, s4, normwear, unimts, eldernet, oxfordssl, tinyhar")
        else:
            raise ValueError(f"No architecture specified in hparams")

        # Handle linear evaluation: freeze feature extractor, only train classifier
        if hasattr(hparams, 'linear_eval') and hparams.linear_eval:
            use_query_attention = getattr(hparams, 'query_attention_head', False)
            self._setup_linear_evaluation(use_query_attention=use_query_attention)
            head_type = "query attention head" if use_query_attention else "linear classifier"
            print(f"Linear evaluation mode enabled: feature extractor frozen, only training {head_type}")

    def _setup_linear_evaluation(self, use_query_attention=False):
        """
        Setup linear evaluation by freezing feature extractor and keeping only classifier trainable.

        Args:
            use_query_attention: If True, replace linear classifier with QueryAttentionHead
        """
        import torch.nn as nn
        from clinical_ts.models.movement import QueryAttentionHead

        # Different approaches based on architecture
        arch = self.hparams.architecture.lower()

        if arch == "xresnet1d50":
            for name, param in self.model.named_parameters():
                if 'fc' in name or 'classifier' in name or 'head' in name:
                    # Keep classifier layers trainable
                    param.requires_grad = True
                    print(f"  Keeping trainable: {name}")
                else:
                    # Freeze feature extraction layers
                    param.requires_grad = False

        elif arch == "inception1d":
            # For Inception1D: freeze backbone, keep head trainable
            for name, param in self.model.named_parameters():
                if 'layers.1' in name or 'head' in name:
                    # Keep head (layers.1) trainable
                    param.requires_grad = True
                    print(f"  Keeping trainable: {name}")
                else:
                    # Freeze backbone (layers.0)
                    param.requires_grad = False

        elif arch == "s4":
            # For S4: freeze S4 layers, keep decoder trainable
            for name, param in self.model.named_parameters():
                if 'decoder' in name:
                    # Keep decoder trainable
                    param.requires_grad = True
                    print(f"  Keeping trainable: {name}")
                else:
                    # Freeze encoder and S4 layers
                    param.requires_grad = False

        elif arch in ["normwear", "normwear_upstream"]:
            # For NormWear: freeze NormWear foundation model, keep classifier trainable
            if hasattr(self.model, 'normwear'):
                for param in self.model.normwear.parameters():
                    param.requires_grad = False
                print("  Froze NormWear foundation model")

            # Keep classifier trainable
            if hasattr(self.model, 'classifier'):
                for param in self.model.classifier.parameters():
                    param.requires_grad = True
                print("  Keeping NormWear classifier trainable")

        elif arch in ["unimts", "unimts_upstream"]:
            # For UniMTS: freeze UniMTS foundation model, keep classifier trainable
            if hasattr(self.model, 'unimts'):
                # Freeze the UniMTS backbone (ST_GCN_18 and CLIP components)
                if hasattr(self.model.unimts, 'model'):
                    for param in self.model.unimts.model.parameters():
                        param.requires_grad = False
                    print("  Froze UniMTS foundation model")

                # Keep the classification head trainable
                if hasattr(self.model.unimts, 'fc'):
                    for param in self.model.unimts.fc.parameters():
                        param.requires_grad = True
                    print("  Keeping UniMTS classifier trainable")

        elif arch in ["eldernet", "eldernet_ssl", "eldernet_ft"]:
            # For ElderNet: freeze ElderNet backbone, keep classifier trainable
            if hasattr(self.model, 'eldernet'):
                for param in self.model.eldernet.parameters():
                    param.requires_grad = False
                print("  Froze ElderNet backbone")

            # Keep classifier trainable
            if hasattr(self.model, 'classifier'):
                for param in self.model.classifier.parameters():
                    param.requires_grad = True
                print("  Keeping ElderNet classifier trainable")

        elif arch in ["oxfordssl", "oxford_ssl", "harnet", "harnet5", "harnet10", "harnet30"]:
            # For Oxford SSL: freeze SSL feature extractor, keep classifier trainable
            if hasattr(self.model, 'ssl_model'):
                if hasattr(self.model.ssl_model, 'feature_extractor'):
                    for param in self.model.ssl_model.feature_extractor.parameters():
                        param.requires_grad = False
                    print("  Froze Oxford SSL feature extractor")
                elif hasattr(self.model.ssl_model, 'classifier'):
                    # If model has both feature_extractor and classifier, freeze only feature_extractor
                    # Keep the classifier trainable (already handled by torch.hub model)
                    for name, module in self.model.ssl_model.named_children():
                        if name != 'classifier':
                            for param in module.parameters():
                                param.requires_grad = False
                    print("  Froze Oxford SSL backbone (kept classifier trainable)")

        else:
            # Generic approach: freeze all but last layer
            modules = list(self.model.children())
            if len(modules) > 0:
                # Freeze all but the last module (usually classifier)
                for module in modules[:-1]:
                    for param in module.parameters():
                        param.requires_grad = False
                print(f"  Froze {len(modules)-1} modules, keeping last module trainable")

        if use_query_attention:
            self._replace_with_query_attention_head()
        else:
            self._replace_with_single_linear_head()

        # Count trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"  Linear eval setup: {trainable_params:,} / {total_params:,} parameters trainable ({100*trainable_params/total_params:.1f}%)")

    def _replace_with_single_linear_head(self):
        """Replace the wrapper's default classifier with a single nn.Linear layer.

        Called from _setup_linear_evaluation() when use_query_attention=False
        """
        import torch.nn as nn

        arch = self.hparams.architecture.lower()
        num_classes = int(self.hparams.num_classes)

        print("\n  Replacing classifier with a single nn.Linear (frozen_linear mode)...")

        if arch in ["normwear", "normwear_upstream"]:
            from clinical_ts.models.movement.normwear import NormWearClassificationHead
            n_vars = int(getattr(self.model, "num_channels", self.hparams.input_channels))
            embedding_dim = int(getattr(self.model, "embedding_dim", 768))
            self.model.classifier = NormWearClassificationHead(
                n_vars=n_vars,
                d_model=embedding_dim,
                n_classes=num_classes,
                head_dropout=0.0,
            )
            print(f"  ✓ NormWear: single Linear({n_vars * embedding_dim}, {num_classes}) "
                  f"on cls_token (head_dropout=0.0)")

        elif arch in ["unimts", "unimts_upstream"]:
            embedding_dim = 512
            if hasattr(self.model, "unimts") and hasattr(self.model.unimts, "fc"):
                self.model.unimts.fc = nn.Linear(embedding_dim, num_classes)
                print(f"  ✓ UniMTS: single Linear({embedding_dim}, {num_classes})")
            elif hasattr(self.model, "classifier"):
                self.model.classifier = nn.Linear(embedding_dim, num_classes)
                print(f"  ✓ UniMTS (no .unimts.fc): single Linear({embedding_dim}, {num_classes})")

        elif arch in ["eldernet", "eldernet_ssl", "eldernet_ft"]:
            embedding_dim = int(getattr(self.model, "embedding_dim", 1024))
            self.model.classifier = nn.Linear(embedding_dim, num_classes)
            print(f"  ✓ ElderNet: single Linear({embedding_dim}, {num_classes})")

        elif arch in ["oxfordssl", "oxford_ssl", "harnet", "harnet5", "harnet10", "harnet30"]:
            # Infer the embedding dim from the existing classifier (torch.hub builds it).
            embedding_dim = 1024
            if hasattr(self.model, "ssl_model") and hasattr(self.model.ssl_model, "classifier"):
                existing = self.model.ssl_model.classifier
                if hasattr(existing, "in_features"):
                    embedding_dim = int(existing.in_features)
                elif hasattr(existing, "weight"):
                    embedding_dim = int(existing.weight.shape[1])
                self.model.ssl_model.classifier = nn.Linear(embedding_dim, num_classes)
                print(f"  ✓ Oxford SSL: single Linear({embedding_dim}, {num_classes})")
            else:
                print(f"  ⚠ Oxford SSL: ssl_model.classifier not found; leaving head untouched")

        elif arch in ["xresnet1d50", "inception1d", "s4", "tinyhar"]:
            # Baselines aren't run in frozen_linear via the main experiment matrix,
            # but the code path is reachable from --linear-eval CLI. Leave their
            # heads alone — they're already a single Linear in the standard impl.
            print(f"  (baseline {arch}: leaving native head — already single Linear)")
        else:
            print(f"  ⚠ Single-linear head swap not implemented for {arch}; "
                  f"leaving wrapper's default head as-is.")

        # Re-assert that everything inside the new head is trainable (replacement
        # creates fresh tensors with requires_grad=True by default, but be explicit).
        head = getattr(self.model, "classifier", None)
        if head is not None:
            for p in head.parameters():
                p.requires_grad = True
        if (arch in ["unimts", "unimts_upstream"]
                and hasattr(self.model, "unimts")
                and hasattr(self.model.unimts, "fc")):
            for p in self.model.unimts.fc.parameters():
                p.requires_grad = True
        if (arch in ["oxfordssl", "oxford_ssl", "harnet", "harnet5", "harnet10", "harnet30"]
                and hasattr(self.model, "ssl_model")
                and hasattr(self.model.ssl_model, "classifier")):
            for p in self.model.ssl_model.classifier.parameters():
                p.requires_grad = True

    def _get_discriminative_param_groups(self, base_lr, factor=0.1):
        """
        Create parameter groups with discriminative learning rates for FM models.

        Groups:
          - Input/embedding layer: base_lr * factor^2  (e.g. LR/100)
          - Core/backbone:         base_lr * factor    (e.g. LR/10)
          - Classification head:   base_lr             (original LR)

        Only applies to foundation models. Baselines return None (use single LR).
        """
        arch = self.hparams.architecture.lower()

        input_params = []
        core_params = []
        head_params = []

        if arch in ["normwear", "normwear_upstream"]:
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if 'classifier' in name:
                    head_params.append(param)
                elif any(k in name for k in ['patch_embed', 'cls_token', 'pos_embed']):
                    input_params.append(param)
                else:
                    core_params.append(param)

        elif arch in ["unimts", "unimts_upstream"]:
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if 'classifier' in name or name.endswith('.fc.weight') or name.endswith('.fc.bias'):
                    head_params.append(param)
                elif 'data_bn' in name:
                    input_params.append(param)
                else:
                    core_params.append(param)

        elif arch in ["eldernet", "eldernet_ssl", "eldernet_ft"]:
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if 'classifier' in name:
                    head_params.append(param)
                else:
                    core_params.append(param)

        elif arch in ["oxfordssl", "oxford_ssl", "harnet", "harnet5", "harnet10", "harnet30"]:
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if 'classifier' in name:
                    head_params.append(param)
                else:
                    core_params.append(param)
        else:
            # Baselines: no discriminative LR
            return None

        groups = []
        lr_input = base_lr * factor * factor
        lr_core = base_lr * factor
        lr_head = base_lr

        if input_params:
            groups.append({'params': input_params, 'lr': lr_input})
        if core_params:
            groups.append({'params': core_params, 'lr': lr_core})
        if head_params:
            groups.append({'params': head_params, 'lr': lr_head})

        # Print summary
        n_input = sum(p.numel() for p in input_params)
        n_core = sum(p.numel() for p in core_params)
        n_head = sum(p.numel() for p in head_params)
        print(f"\nDiscriminative LR groups for {arch}:")
        if input_params:
            print(f"  Input layer:  {n_input:>10,} params, lr={lr_input:.2e}")
        print(f"  Core/backbone:{n_core:>10,} params, lr={lr_core:.2e}")
        print(f"  Class. head:  {n_head:>10,} params, lr={lr_head:.2e}")

        return groups

    def _replace_with_query_attention_head(self):
        """Replace linear classifier with QueryAttentionHead for better expressiveness."""
        import torch.nn as nn
        from clinical_ts.models.movement import QueryAttentionHead

        arch = self.hparams.architecture.lower()
        num_classes = self.hparams.num_classes

        print("\n  Replacing classifier with QueryAttentionHead...")

        if arch in ["normwear", "normwear_upstream"]:
            # NormWear outputs [batch, nvar, patches, 768]
            # We'll reshape to [batch, nvar*patches, 768] so query can attend over all positions
            embedding_dim = 768

            class NormWearQueryHead(nn.Module):
                """Adapter to reshape NormWear 4D output for QueryAttentionHead."""
                def __init__(self, query_head):
                    super().__init__()
                    self.query_head = query_head

                def forward(self, x):
                    # x: [batch, nvar, patches, 768]
                    batch_size = x.shape[0]
                    # Reshape to [batch, nvar*patches, 768]
                    x = x.reshape(batch_size, -1, 768)
                    # Pass to query attention (expects [batch, seq, embed])
                    return self.query_head(x)

            query_head = QueryAttentionHead(
                embedding_dim=embedding_dim,
                num_classes=num_classes,
                num_queries=1,
                num_heads=16,
                bias=False
            )
            self.model.classifier = NormWearQueryHead(query_head)
            print(f"  ✓ NormWear: QueryAttentionHead with reshape adapter (embed_dim={embedding_dim}, classes={num_classes})")

        elif arch in ["unimts", "unimts_upstream"]:
            # UniMTS outputs 512-dimensional embeddings
            embedding_dim = 512
            if hasattr(self.model, 'unimts'):
                self.model.unimts.fc = QueryAttentionHead(
                    embedding_dim=embedding_dim,
                    num_classes=num_classes,
                    num_queries=1,
                    num_heads=16,
                    bias=False
                )
            else:
                self.model.classifier = QueryAttentionHead(
                    embedding_dim=embedding_dim,
                    num_classes=num_classes,
                    num_queries=1,
                    num_heads=16,
                    bias=False
                )
            print(f"  ✓ UniMTS: QueryAttentionHead (embed_dim={embedding_dim}, classes={num_classes})")

        elif arch in ["eldernet", "eldernet_ssl", "eldernet_ft"]:
            # ElderNet outputs 1024-dimensional embeddings
            embedding_dim = getattr(self.model, 'embedding_dim', 1024)
            self.model.classifier = QueryAttentionHead(
                embedding_dim=embedding_dim,
                num_classes=num_classes,
                num_queries=1,
                num_heads=16,
                bias=False
            )
            print(f"  ✓ ElderNet: QueryAttentionHead (embed_dim={embedding_dim}, classes={num_classes})")

        elif arch in ["oxfordssl", "oxford_ssl", "harnet", "harnet5", "harnet10", "harnet30"]:
            # Oxford SSL: infer embedding dimension from existing classifier
            embedding_dim = 1024  # Default for Oxford SSL (common value)

            if hasattr(self.model, 'ssl_model'):
                # Try to infer from existing classifier
                if hasattr(self.model.ssl_model, 'classifier'):
                    if hasattr(self.model.ssl_model.classifier, 'in_features'):
                        embedding_dim = self.model.ssl_model.classifier.in_features
                    elif hasattr(self.model.ssl_model.classifier, 'weight'):
                        # Infer from weight shape [out_features, in_features]
                        embedding_dim = self.model.ssl_model.classifier.weight.shape[1]

                # Ensure embedding_dim is divisible by num_heads
                # Prefer 16 heads (approved config), fallback to divisors
                if embedding_dim % 16 == 0:
                    num_heads = 16
                elif embedding_dim % 8 == 0:
                    num_heads = 8
                elif embedding_dim % 4 == 0:
                    num_heads = 4
                else:
                    num_heads = 1

                self.model.ssl_model.classifier = QueryAttentionHead(
                    embedding_dim=embedding_dim,
                    num_classes=num_classes,
                    num_queries=1,
                    num_heads=num_heads,
                    bias=False
                )
                print(f"  ✓ Oxford SSL: QueryAttentionHead (embed_dim={embedding_dim}, heads={num_heads}, classes={num_classes})")
            else:
                print(f"  ⚠ WARNING: Could not find ssl_model in Oxford SSL")

        else:
            print(f"  ⚠ WARNING: Query attention head not implemented for {arch}")
            print(f"             Falling back to standard linear classifier")

    def setup_dataset(self, target_folder, df_mapped, lbl_itos, mean, std):
        """Movement-specific dataset setup"""

        # Extract and set metadata for models that need it (UniMTS)
        if len(df_mapped) > 0:
            first_row = df_mapped.iloc[0]

            # Set detailed channel mapping if available
            if 'detailed_channel_mapping' in df_mapped.columns:
                detailed_mapping_str = first_row['detailed_channel_mapping']
                if pd.notna(detailed_mapping_str) and isinstance(detailed_mapping_str, str):
                    try:
                        detailed_mapping = eval(detailed_mapping_str)
                        if hasattr(self.model, 'set_detailed_channel_mapping'):
                            self.model.set_detailed_channel_mapping(detailed_mapping)
                            print(f"✓ Set detailed_channel_mapping for {self.hparams.architecture}: {len(detailed_mapping)} channels")
                    except Exception as e:
                        print(f"Warning: Could not parse detailed_channel_mapping: {e}")

            # Set sensor joint mapping if available (for UniMTS)
            if 'unimts_joint_mapping' in df_mapped.columns:
                joint_mapping_str = first_row['unimts_joint_mapping']
                if pd.notna(joint_mapping_str) and isinstance(joint_mapping_str, str):
                    try:
                        joint_mapping = eval(joint_mapping_str)
                        if hasattr(self.model, 'set_sensor_joint_mapping'):
                            self.model.set_sensor_joint_mapping(joint_mapping)
                            print(f"✓ Set sensor_joint_mapping for {self.hparams.architecture}: {joint_mapping}")
                    except Exception as e:
                        print(f"Warning: Could not parse unimts_joint_mapping: {e}")

        # Update criterion based on soft label usage
        if lbl_itos is not None:
            actual_num_classes = len(lbl_itos)

            # Debug: Show what we actually have in the data
            print(f"Dataset info:")
            print(f"  lbl_itos size: {len(lbl_itos)}")

            # Check if we're using soft labels based on the criterion type
            if self.criterion == F.binary_cross_entropy_with_logits:
                try:
                    sample_labels = df_mapped['label'].head(3).tolist()
                    for i, label in enumerate(sample_labels):
                        if hasattr(label, '__len__'):
                            active_classes = np.sum(np.array(label) > 0.01)  # Classes with >1% representation
                            max_val = np.max(label) if len(label) > 0 else 0
                            print(f"    Sample {i}: {active_classes} active classes, max value: {max_val:.3f}")
                except Exception as e:
                    print(f"    Could not analyze soft labels: {e}")
            else:
                try:
                    unique_labels = sorted(df_mapped['label'].unique())
                    print(f"  Unique labels in data: {unique_labels}")
                    print(f"  Label value counts: {df_mapped['label'].value_counts().sort_index().to_dict()}")
                except Exception as e:
                    print(f"  Could not analyze unique labels (possibly soft labels): {e}")

            print(f"  Using {actual_num_classes} classes with criterion: {self.criterion.__name__}")

        return df_mapped, lbl_itos, mean, std

    def on_train_epoch_start(self):
        """
        Ensure frozen modules stay in eval mode during training.

        This is critical for frozen evaluation strategies (frozen_linear, frozen_query)
        because frozen modules containing BatchNorm or Dropout layers need to use
        eval mode behavior:
        - BatchNorm: Use running statistics (not batch statistics)
        - Dropout: Disabled (not randomly dropping activations)

        Without this, frozen BatchNorm layers would compute batch statistics during
        training, leading to training instability and suboptimal performance.
        """
        if hasattr(self, 'hparams') and hasattr(self.hparams, 'finetuning_mode'):
            if self.hparams.finetuning_mode in ['frozen_linear', 'frozen_query']:
                arch = self.hparams.architecture.lower()

                # Set frozen modules to eval mode for each architecture
                if arch in ["normwear", "normwear_upstream"]:
                    if hasattr(self.model, 'normwear'):
                        self.model.normwear.eval()

                elif arch in ["unimts", "unimts_upstream"]:
                    if hasattr(self.model, 'unimts') and hasattr(self.model.unimts, 'model'):
                        self.model.unimts.model.eval()

                elif arch in ["eldernet", "eldernet_ssl", "eldernet_ft"]:
                    if hasattr(self.model, 'eldernet'):
                        self.model.eldernet.eval()

                elif arch in ["oxfordssl", "oxford_ssl", "harnet", "harnet5", "harnet10", "harnet30"]:
                    if hasattr(self.model, 'ssl_model'):
                        if hasattr(self.model.ssl_model, 'feature_extractor'):
                            self.model.ssl_model.feature_extractor.eval()
                        else:
                            # For models where the entire ssl_model is frozen except classifier
                            for name, module in self.model.ssl_model.named_children():
                                if name != 'classifier':
                                    module.eval()

                elif arch == "xresnet1d50":
                    # Freeze all feature extraction layers (everything except fc/classifier)
                    for name, module in self.model.named_children():
                        if 'fc' not in name and 'classifier' not in name and 'head' not in name:
                            module.eval()

                elif arch == "inception1d":
                    # Freeze backbone (layers.0), keep head (layers.1) trainable
                    if hasattr(self.model, 'layers') and len(self.model.layers) > 0:
                        self.model.layers[0].eval()

                elif arch == "s4":
                    # Freeze encoder and S4 layers, keep decoder trainable
                    for name, module in self.model.named_children():
                        if 'decoder' not in name:
                            module.eval()

    def forward(self, x, **kwargs):
        """Override base class forward to handle model-specific output processing."""
        # Handle NaN values
        x[torch.isnan(x)] = 0

        output = self.model(x, **kwargs)

        return output

    def _step(self, data_batch, batch_idx, train, test=False, dataloader_idx=0):
        """Simplified _step that only handles essential shape conversions for multi-label tasks."""
        preds_all = self.forward(data_batch["seq"])

        # All datasets now provide soft labels in data_batch["label"]
        labels = data_batch["label"]

        # Handle different loss functions with appropriate label types
        if self.criterion == F.binary_cross_entropy_with_logits:
            # Multi-label detection target must be a float [B, num_classes] vector.
            # Annotation-mode datasets already supply a fractional vector via
            # SequenceToSampleLabelTransform.
            if labels.dtype != torch.float32:
                labels = labels.float()
        elif self.criterion == F.mse_loss:
            if labels.dtype != torch.float32:
                labels = labels.float()
            if preds_all.dim() == 2 and preds_all.shape[1] == 1:
                preds_all = preds_all.squeeze(1)  # [batch, 1] -> [batch]
            # Ensure labels are 1D
            if labels.dim() > 1:
                labels = labels.squeeze()
        else:
            print(f"Using labels as-is for {self.criterion.__name__}: {labels.shape}")


        loss = self.criterion(preds_all, labels)
        self.log("train_loss" if train else ("test_loss" if test else "val_loss"), loss)

        # Store predictions and targets for evaluation (use base class logic)
        if not train and not test:
            self.val_preds[dataloader_idx].append(preds_all.detach())
            self.val_targs[dataloader_idx].append(labels)
        elif not train and test:
            self.test_preds[dataloader_idx].append(preds_all.detach())
            self.test_targs[dataloader_idx].append(labels)

        return loss

    def validation_step(self, val_batch, batch_idx, dataloader_idx=0):
        """Override validation step to ensure it works."""
        return self._step(val_batch, batch_idx, train=False, test=False, dataloader_idx=dataloader_idx)

    def test_step(self, test_batch, batch_idx, dataloader_idx=0):
        """Override test step to ensure it works."""
        return self._step(test_batch, batch_idx, train=False, test=True, dataloader_idx=dataloader_idx)

    def on_validation_epoch_end(self):
        """Use base class method for comprehensive metric logging."""
        # For regression tasks, use MAE evaluation instead of AUC
        if self.criterion == F.mse_loss:
            for i in range(len(self.val_preds)):
                self._eval_regression(self.val_preds[i], self.val_targs[i], dataloader_idx=i, test=False, bootstrap=False)
                self.val_preds[i].clear()
                self.val_targs[i].clear()
        else:
            super().on_validation_epoch_end()

    def on_test_epoch_end(self):
        """Use base class method for comprehensive metric logging and prediction export."""
        # Always call base class which now properly handles both regression and classification
        # via our overridden on_valtest_epoch_eval method
        super().on_test_epoch_end()

    def _eval_regression(self, preds_list, targs_list, dataloader_idx=0, test=False, bootstrap=False):
        """Evaluation for regression tasks (e.g., age prediction)."""
        import torch
        from clinical_ts.utils.bootstrap_utils import empirical_bootstrap

        preds_all = torch.cat(preds_list).cpu().numpy()
        targs_all = torch.cat(targs_list).cpu().numpy()

        # Calculate regression metrics
        if bootstrap:
            n_iterations = getattr(self.hparams, 'bootstrap_iterations', 1000)

            # Bootstrap MAE (using module-level function for pickling)
            mae, mae_low, mae_high, _ = empirical_bootstrap(
                (targs_all, preds_all), _bootstrap_mae, n_iterations=n_iterations
            )

            # Bootstrap RMSE (using module-level function for pickling)
            rmse, rmse_low, rmse_high, _ = empirical_bootstrap(
                (targs_all, preds_all), _bootstrap_rmse, n_iterations=n_iterations
            )

            # MSE from RMSE
            mse = rmse ** 2

        else:
            # Standard metrics without bootstrap
            mae = np.mean(np.abs(preds_all - targs_all))
            mse = np.mean((preds_all - targs_all) ** 2)
            rmse = np.sqrt(mse)

        prefix = "test" if test else "val"

        # Log individual metrics
        self.log(f"{prefix}_mae{dataloader_idx}", mae)
        self.log(f"{prefix}_mse{dataloader_idx}", mse)
        self.log(f"{prefix}_rmse{dataloader_idx}", rmse)

        # Log aggregated metric for checkpoint monitoring (mimics macro_auc_agg_val0 pattern)
        self.log(f"mae_agg_{prefix}{dataloader_idx}", mae)

        if bootstrap:
            # Log confidence intervals
            self.log(f"{prefix}_mae{dataloader_idx}_low", mae_low)
            self.log(f"{prefix}_mae{dataloader_idx}_high", mae_high)
            self.log(f"{prefix}_rmse{dataloader_idx}_low", rmse_low)
            self.log(f"{prefix}_rmse{dataloader_idx}_high", rmse_high)
            print(f"epoch {self.current_epoch} {prefix}: MAE={mae:.4f} [{mae_low:.4f}, {mae_high:.4f}], RMSE={rmse:.4f} [{rmse_low:.4f}, {rmse_high:.4f}]")
        else:
            print(f"epoch {self.current_epoch} {prefix}: MAE={mae:.4f}, RMSE={rmse:.4f}")

    @staticmethod
    def _tag_auc_keys(d):
        """Append an explicit '_auc' tag to AUC-metric keys.

        The base-class eval_scores returns AUC-only metrics keyed 'macro',
        'micro', '<class>' (plus '<k>_low'/'<k>_high' under bootstrap). When that
        path is hit as a fallback, this keeps key names consistent with the
        comprehensive path (macro_auc, macro_auc_low, ...), so the downstream
        _rename + monitor lookups still resolve.
        """
        out = {}
        for k, v in d.items():
            if k.endswith("_low"):
                out[f"{k[:-4]}_auc_low"] = v
            elif k.endswith("_high"):
                out[f"{k[:-5]}_auc_high"] = v
            else:
                out[f"{k}_auc"] = v
        return out

    @staticmethod
    def _window_max_aggregate(preds, targs, idmap):
        """Max-pool per-crop predictions and labels into per-window units.

        Crops sharing an `idmap` value (i.e. belonging to the same 30 s window)
        are reduced with a per-class ``max``: a class's window-level score/label
        is its highest value across the window's crops. This implements the
        detection semantics "the activity is present in the window if present
        in any crop". Unlike the dataset's ``aggregate_predictions`` it does NOT
        assert that the per-crop labels agree (they generally don't).

        Returns (preds_agg, targs_agg) ordered by sorted unique window id.
        """
        idmap = np.asarray(idmap)
        if len(idmap) != len(preds) or len(np.unique(idmap)) == len(idmap):
            # Nothing to pool (mismatched idmap, or already one crop per window).
            return preds, targs
        preds_agg, targs_agg = [], []
        for u in np.unique(idmap):
            sel = np.where(idmap == u)[0]
            preds_agg.append(np.max(preds[sel], axis=0))
            targs_agg.append(np.max(targs[sel], axis=0))
        return np.array(preds_agg), np.array(targs_agg)

    def eval_scores(self, targs, preds, classes=None, bootstrap=False):
        """Override eval_scores to use comprehensive metrics from eval_utils_cafa."""
        try:
            # Import the comprehensive eval_scores function
            from clinical_ts.utils.eval_utils_cafa import eval_scores

            # prevent TypeError
            if classes is not None:
                classes = [str(c) for c in classes]

            # Convert targets to binary format for evaluation
            # The eval_scores function expects 2D binary arrays (samples, classes)
            if len(targs.shape) == 1:
                # Single-label classification: convert class indices to one-hot encoding
                n_classes = preds.shape[1]
                targs_binary = np.zeros((len(targs), n_classes), dtype=int)
                targs_binary[np.arange(len(targs)), targs.astype(int)] = 1
                print(f"Converted class indices to one-hot for evaluation: {targs.shape} -> {targs_binary.shape}")
            elif targs.shape[1] > 1:
                # Multi-label / soft labels: a class is treated as positive for AUROC
                # if it appeared anywhere in the crop (fraction > 0).
                targs_binary = (targs > 0.0).astype(int)
                print(f"Converted soft targets to binary for evaluation: {targs.shape} -> {targs_binary.shape}")
            else:
                # Already in correct format
                targs_binary = targs

            result = eval_scores(targs_binary, preds, classes=classes, full_output=True)

            # Check if result is actually a dictionary
            if not isinstance(result, dict):
                print(f"Warning: comprehensive eval_scores returned {type(result)} instead of dict: {result}")
                # Fallback to base class method (AUC-only) — tag keys as _auc.
                return self._tag_auc_keys(
                    super().eval_scores(targs, preds, classes=classes, bootstrap=bootstrap))

            final_result = {}

            #   "macro" -> "macro_auc", "micro" -> "micro_auc",
            #   "<class>" -> "<class>_auc"
            if 'label_AUC' in result:
                for k, v in result['label_AUC'].items():
                    final_result[f"{k}_auc"] = v

            # Add all the new classification metrics
            for metric_name in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'cohen_kappa',
                                'recall_at_1', 'recall_at_2', 'recall_at_3', 'recall_at_5', 'mrr',
                                'precision_micro', 'recall_micro']:
                if metric_name in result:
                    final_result[metric_name] = result[metric_name]

            # --- Multi-label detection metrics ------------------------------
            # The classification metrics above come from the cafa eval_scores,
            # which derives a single predicted class per sample via argmax.
            # That is correct for single-label tasks but WRONG for multi-label
            # detection tasks
            if getattr(self, 'task_type', None) == "classification_multi":
                from sklearn.metrics import f1_score, precision_score, recall_score
                tau = 0.5  # presence threshold on the sigmoid prediction
                y_true = targs_binary                       # presence (fraction > 0)
                y_pred = (preds > tau).astype(int)          # detected if sigmoid > tau
                final_result['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
                final_result['f1_micro'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
                final_result['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
                final_result['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
                final_result['precision_micro'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
                final_result['recall_micro'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
                # Hamming accuracy (mean per-class correctness); subset accuracy
                # would be near-zero and uninformative for multi-label.
                final_result['accuracy'] = float((y_pred == y_true).mean())
                for k in ['cohen_kappa', 'recall_at_1', 'recall_at_2',
                          'recall_at_3', 'recall_at_5', 'mrr']:
                    final_result.pop(k, None)

            # Add bootstrap confidence intervals if requested
            if bootstrap and 'label_AUC' in result and len(result['label_AUC']) > 0:
                from clinical_ts.utils.bootstrap_utils import empirical_bootstrap

                n_iterations = 1000
                try:
                    # Use bootstrap to compute confidence intervals
                    point, low, high, _ = empirical_bootstrap(
                        (targs_binary, preds),
                        _bootstrap_eval_scores_flat,
                        n_iterations=n_iterations,
                        score_fn_kwargs={"classes": classes}
                    )

                    # Add confidence intervals to results (CIs of the AUC values,
                    # so they keep the same "_auc" tag as the point estimates).
                    for i, k in enumerate(result['label_AUC'].keys()):
                        final_result[f"{k}_auc_low"] = low[i]
                        final_result[f"{k}_auc_high"] = high[i]

                except Exception as bootstrap_error:
                    print(f"Warning: Bootstrap failed: {bootstrap_error}")
                    print("Continuing without confidence intervals...")

            return final_result

        except Exception as e:
            print(f"Eval_score in lite/movement.py bug: {e}")
            print(f"Debug: targs shape: {targs.shape if hasattr(targs, 'shape') else type(targs)}")
            print(f"Debug: preds shape: {preds.shape if hasattr(preds, 'shape') else type(preds)}")
            print(f"Debug: classes: {classes}")
            # Fallback to base class method (AUC-only) — tag keys as _auc.
            return self._tag_auc_keys(
                super().eval_scores(targs, preds, classes=classes, bootstrap=bootstrap))

    def eval_scores_regression(self, targs, preds, bootstrap=False):
        """Evaluate regression metrics (MAE, MSE, R2)."""
        # Flatten predictions if needed
        if len(preds.shape) == 2 and preds.shape[1] == 1:
            preds = preds.flatten()
        if len(targs.shape) == 2 and targs.shape[1] == 1:
            targs = targs.flatten()

        # Calculate metrics
        mae = np.mean(np.abs(targs - preds))
        mse = np.mean((targs - preds) ** 2)
        rmse = np.sqrt(mse)

        # R2 score
        ss_res = np.sum((targs - preds) ** 2)
        ss_tot = np.sum((targs - np.mean(targs)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        result = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2
        }

        if bootstrap:
            from clinical_ts.utils.bootstrap_utils import empirical_bootstrap

            try:
                # Use module-level function for pickling compatibility
                point, low, high, _ = empirical_bootstrap(
                    (targs, preds),
                    _bootstrap_mae,
                    n_iterations=1000
                )
                result['mae_low'] = low
                result['mae_high'] = high
            except Exception as e:
                print(f"Warning: Bootstrap failed for regression: {e}")

        return result

    def on_valtest_epoch_eval(self, outputs_all, dataloader_idx, test=False):
        """Override to handle both classification and regression tasks."""
        preds_all = torch.cat(outputs_all["preds"]).cpu()
        targs_all = torch.cat(outputs_all["targs"]).cpu()

        # Check if this is a regression task
        is_regression = getattr(self, 'task_type', None) == 'regression'

        if is_regression:
            # Regression: no activation needed, predictions are raw values
            preds_all = preds_all.numpy()
            targs_all = targs_all.numpy()

            # Evaluate regression metrics (no aggregation for regression)
            res = self.eval_scores_regression(targs_all, preds_all, bootstrap=test)
            res = {k+"_noagg_"+("test" if test else "val")+str(dataloader_idx): v for k, v in res.items()}
            self.log_dict(res)

            # Print MAE result
            phase = "test" if test else "val"
            mae_key = f"mae_noagg_{phase}{dataloader_idx}"
            print(f"epoch {self.current_epoch} {phase} noagg: MAE={res[mae_key]:.4f}")

            # Aggregate predictions by subject
            agg_idmap = self.test_idmaps[dataloader_idx] if test else self.val_idmaps[dataloader_idx]
            preds_all_agg, targs_all_agg = self.val_datasets[0].aggregate_predictions(
                preds_all, targs_all, agg_idmap, aggregate_fn=np.mean
            )

            res_agg = self.eval_scores_regression(targs_all_agg, preds_all_agg, bootstrap=test)
            res_agg = {k+"_agg_"+("test" if test else "val")+str(dataloader_idx): v for k, v in res_agg.items()}
            self.log_dict(res_agg)

            # Print MAE result for aggregated
            mae_agg_key = f"mae_agg_{phase}{dataloader_idx}"
            print(f"epoch {self.current_epoch} {phase} agg: MAE={res_agg[mae_agg_key]:.4f}")

        else:
            phase = "test" if test else "val"
            is_multilabel = getattr(self, 'task_type', None) != "classification_single"

            if is_multilabel:
                # Multi-label detection: independent sigmoid per class.
                preds_all = torch.sigmoid(preds_all.float())
            else:
                # Single-label (e.g. gender demographics): softmax + one-hot targets.
                preds_all = F.softmax(preds_all.float(), dim=-1)
                targs_all = torch.eye(len(self.lbl_itos))[targs_all.long()].to(preds_all.device)

            preds_all = preds_all.numpy()
            targs_all = targs_all.numpy()

            def _rename(d, tag):
                """Append the _<tag>_<phase><idx> suffix used downstream, e.g.
                _agg_val0 / _noagg_test0. Metric names are NOT altered here — the
                AUC metrics already carry their own "_auc" suffix (set in
                eval_scores), so "macro_auc" -> "macro_auc_agg_val0" and
                "f1_macro" -> "f1_macro_agg_val0" (no spurious _auc_)."""
                out = {k + f"_{tag}_{phase}{dataloader_idx}": v for k, v in d.items()}
                return {k.replace("(", "_").replace(")", "_"): v for k, v in out.items()}

            # --- noagg: per-crop scores over the whole val/test set ---
            res_raw = self.eval_scores(targs_all, preds_all, classes=self.lbl_itos, bootstrap=test)
            res = _rename(res_raw, "noagg")
            self.log_dict(res)
            print(f"epoch {self.current_epoch} {phase} noagg: "
                  f"macro_auc={res[f'macro_auc_noagg_{phase}{dataloader_idx}']:.4f}")

            # --- agg: pool a model's crops into the eval analysis unit ---
            if is_multilabel:
                # Max-pool crops into 30 s windows, per class, for BOTH predictions
                # and labels: an activity counts as detected for the window if it
                # is detected in any crop of that window.
                agg_idmap = (self.test_window_idmaps[dataloader_idx] if test
                             else self.val_window_idmaps[dataloader_idx])
                preds_all_agg, targs_all_agg = self._window_max_aggregate(
                    preds_all, targs_all, agg_idmap)
            else:
                # Single-label
                agg_idmap = self.test_idmaps[dataloader_idx] if test else self.val_idmaps[dataloader_idx]
                preds_all_agg, targs_all_agg = self.val_datasets[0].aggregate_predictions(
                    preds_all, targs_all, agg_idmap, aggregate_fn=np.mean)
            res_agg_raw = self.eval_scores(targs_all_agg, preds_all_agg,
                                           classes=self.lbl_itos, bootstrap=test)

            res_agg = _rename(res_agg_raw, "agg")
            self.log_dict(res_agg)
            f1_key = f"f1_macro_agg_{phase}{dataloader_idx}"
            print(f"epoch {self.current_epoch} {phase} agg ("
                  f"{'30s-window max' if is_multilabel else 'subject mean'}): "
                  f"macro_auc={res_agg[f'macro_auc_agg_{phase}{dataloader_idx}']:.4f}  "
                  f"f1_macro={res_agg.get(f1_key, float('nan')):.4f}")

        # Export predictions if enabled
        if getattr(self.hparams, 'export_predictions', False) and test:
            from pathlib import Path
            prediction_dir = Path(getattr(self.hparams, 'prediction_path', '.'))
            prediction_dir.mkdir(parents=True, exist_ok=True)

            unique_sample_ids = np.unique(agg_idmap)

            self._export_predictions(
                preds=preds_all,
                targs=targs_all,
                idmap=agg_idmap,
                dataloader_idx=dataloader_idx,
                epoch=self.current_epoch,
                agg=False
            )

            # Export aggregated predictions
            self._export_predictions(
                preds=preds_all_agg,
                targs=targs_all_agg,
                idmap=unique_sample_ids,
                dataloader_idx=dataloader_idx,
                epoch=self.current_epoch,
                agg=True
            )

