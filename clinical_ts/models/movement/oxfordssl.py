"""Oxford SSL-Wearables foundation model wrapper.

ResNet-based self-supervised model trained on 700,000+ person-days of UK Biobank
wearable data using three pretext tasks (arrow of time, permutation, time-warp).

Paper: "Self-supervised learning for human activity recognition using
        700,000 person-days of wearable data" (npj Digital Medicine, 2021)
"""
import numpy as np
import torch
import torch.nn as nn


# ============================================================================
# OXFORD SSL FOUNDATION MODEL INTEGRATION
# ============================================================================

class _ClipAccG(object):
    """Clip the first ``n_acc`` channels to ``[-clip_g, +clip_g]``.

    Oxford SSL-Wearables was trained on UK Biobank Axivity AX3 data clipped to
    +-3 g (the dynamic range of the sensor). Inputs measured on devices with a
    larger range need to be clipped at inference time so the distribution
    matches what the SSL backbone was pre-trained on.
    """

    def __init__(self, clip_g: float = 3.0, n_acc: int = 3):
        self.clip_g = float(clip_g)
        self.n_acc = int(n_acc)

    def __call__(self, sample):
        data, label, static, static_cat, idxs = sample
        data = data.copy()
        n = min(self.n_acc, data.shape[-1])
        np.clip(data[..., :n], -self.clip_g, self.clip_g, out=data[..., :n])
        return (data, label, static, static_cat, idxs)

class OxfordSSLClassifier(nn.Module):
    """
    Oxford SSL-Wearables model wrapper for activity recognition.

    This model uses ResNet-based SSL with three pretext tasks:
    - Arrow of time
    - Permutation
    - Time-warp

    Trained on 700,000+ person-days of UK Biobank wearable data.

    Paper: "Self-supervised learning for human activity recognition using
            700,000 person-days of wearable data" (npj Digital Medicine, 2021)
    """

    def __init__(self, num_classes, num_channels=6, window_size=10,
                 pretrained_dataset='ukb', device='cuda', finetune_all=False):
        super().__init__()

        self.num_classes = num_classes
        self.num_channels = num_channels
        self.window_size = window_size  # 5, 10, or 30 seconds
        self.pretrained_dataset = pretrained_dataset
        self.finetune_all = finetune_all

        # Map window size to model variant
        model_variants = {5: 'harnet5', 10: 'harnet10', 30: 'harnet30'}
        if window_size not in model_variants:
            print(f"Warning: window_size {window_size}s not supported, using 10s")
            window_size = 10

        model_name = model_variants[window_size]
        self.target_length = window_size * 30  # 30 Hz sampling rate

        print(f"Loading Oxford SSL model ({model_name}, dataset: {pretrained_dataset})...")

        # Load Oxford SSL from torch.hub
        try:
            repo = 'OxWearables/ssl-wearables'
            # Load with pretrained feature extractor
            self.ssl_model = torch.hub.load(
                repo,
                model_name,
                class_num=num_classes,  # This creates the classifier head
                pretrained=True  # Load pretrained weights
            )

            print(f"✓ Oxford SSL model loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load Oxford SSL from torch.hub: {e}")
            print("Initializing with random weights...")
            # Fallback: create a simple ResNet-like architecture
            from clinical_ts.models.xresnet1d import xresnet1d50
            self.ssl_model = xresnet1d50(input_channels=3, num_classes=num_classes)

        # Freeze feature extractor if not fine-tuning
        if not finetune_all and hasattr(self.ssl_model, 'feature_extractor'):
            for param in self.ssl_model.feature_extractor.parameters():
                param.requires_grad = False
            print(f"  Froze SSL feature extractor")

        print(f"Oxford SSL initialized: {num_channels} channels -> {num_classes} classes")
        print(f"  Input requirement: 3 accelerometer channels @ 30 Hz, {window_size}s windows, clipped to +-3 g")
        print(f"  Channel extraction: using first 3 channels as accelerometer")

    def get_model_transforms(self, tfms_lst):
        """Oxford SSL pre-training clips acc to +-3 g; mirror that here.

        Runs after Resample/Normalize and before ToTensor, on the first 3
        (accelerometer) channels only.
        """
        tfms_lst.append(_ClipAccG(clip_g=3.0, n_acc=3))
        return tfms_lst

    def forward(self, x):
        """
        Forward pass through Oxford SSL.

        Args:
            x: Input tensor [batch, channels, time]
               Expected to have at least 3 channels (accelerometer)

        Returns:
            Class logits [batch, num_classes]
        """
        batch_size = x.shape[0]

        # Extract first 3 channels (assume they are accelerometer)
        if x.shape[1] > 3:
            x_acc = x[:, :3, :]  # Take first 3 channels
        elif x.shape[1] < 3:
            # Pad if less than 3 channels
            padding = torch.zeros(batch_size, 3 - x.shape[1], x.shape[2], device=x.device)
            x_acc = torch.cat([x, padding], dim=1)
        else:
            x_acc = x

        # Resample to target length if needed (window_size * 30 Hz)
        if x_acc.shape[2] != self.target_length:
            x_acc = torch.nn.functional.interpolate(
                x_acc,
                size=self.target_length,
                mode='linear',
                align_corners=False
            )

        # Forward pass through SSL model
        output = self.ssl_model(x_acc)

        return output
