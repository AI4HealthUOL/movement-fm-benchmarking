"""ElderNet foundation model wrapper.

ElderNet is trained on wrist-worn accelerometer data (3 channels, 30 Hz) from
older adults, using self-supervised learning on RUSH Memory and Aging Project
data and then fine-tuned for gait detection.

Paper: "Automated detection of gait in older adults using wrist-worn
        accelerometer data" (Scientific Reports, 2024)
"""
import torch
import torch.nn as nn


class ElderNetClassifier(nn.Module):
    """
    ElderNet model wrapper for activity recognition.

    ElderNet is trained on wrist-worn accelerometer data (3 channels, 30 Hz)
    from older adults. It uses self-supervised learning on RUSH Memory and
    Aging Project data, then fine-tuned for gait detection.

    Paper: "Automated detection of gait in older adults using wrist-worn
            accelerometer data" (Scientific Reports, 2024)
    """

    def __init__(self, num_classes, num_channels=6, checkpoint_type='ssl',
                 device='cuda', finetune_all=False):
        super().__init__()

        self.num_classes = num_classes
        self.num_channels = num_channels
        self.checkpoint_type = checkpoint_type  # 'ssl' or 'ft' (fine-tuned)
        self.finetune_all = finetune_all

        print(f"Loading ElderNet model (checkpoint: {checkpoint_type})...")

        # Load ElderNet from torch.hub
        try:
            repo = 'yonbrand/ElderNet'
            if checkpoint_type == 'ft':
                self.eldernet = torch.hub.load(repo, 'eldernet_ft')
            else:
                self.eldernet = torch.hub.load(repo, 'eldernet_ssl', pretrained=True)

            print(f"✓ ElderNet model loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load ElderNet from torch.hub: {e}")
            print("Initializing with random weights...")
            # Fallback: create a simple ResNet-like architecture
            self.eldernet = self._create_fallback_model()

        # ElderNet expects 3-channel accelerometer input at 30 Hz
        # Extract embedding dimension from ElderNet
        self.embedding_dim = self._get_embedding_dim()

        # Add classification head — Linear -> ReLU -> Linear (no dropout).
        # The 0.2 / 0.5 dropout values in the upstream ElderNet codebase live
        # in the SSL pretraining backbone (drop1 / drop2), NOT in the
        # downstream head. Their fine-tune script (main_ft.py) doesn't add
        # head dropout either, so we keep this consistent with the FT recipe.
        self.classifier = nn.Sequential(
            nn.Linear(self.embedding_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

        # Freeze ElderNet backbone if not fine-tuning
        if not finetune_all:
            for param in self.eldernet.parameters():
                param.requires_grad = False
            print(f"  Froze ElderNet backbone ({sum(p.numel() for p in self.eldernet.parameters())} params)")

        print(f"ElderNet initialized: {num_channels} channels -> {num_classes} classes")
        print(f"  Input requirement: 3 accelerometer channels @ 30 Hz")
        print(f"  Channel extraction: using first 3 channels as accelerometer")

    def _get_embedding_dim(self):
        """Determine embedding dimension by running a forward pass."""
        was_training = self.eldernet.training
        self.eldernet.eval()
        with torch.no_grad():
            dummy_input = torch.randn(2, 3, 300)  # Batch=2 to avoid BatchNorm issues with batch_size=1
            try:
                # Try to get embeddings directly
                if hasattr(self.eldernet, 'get_representation'):
                    dummy_output = self.eldernet.get_representation(dummy_input)
                elif hasattr(self.eldernet, 'feature_extractor'):
                    dummy_output = self.eldernet.feature_extractor(dummy_input)
                else:
                    # Just run forward pass and remove classification layer later
                    dummy_output = self.eldernet(dummy_input)

                if isinstance(dummy_output, tuple):
                    dummy_output = dummy_output[0]

                # Flatten if needed
                if len(dummy_output.shape) > 2:
                    dummy_output = dummy_output.view(dummy_output.size(0), -1)

                embedding_dim = dummy_output.shape[1]
                print(f"  Detected embedding dimension: {embedding_dim}")
                return embedding_dim
            except Exception as e:
                print(f"  Warning: Could not determine embedding dimension: {e}")
                return 512  # Default fallback
            finally:
                if was_training:
                    self.eldernet.train()

    def _create_fallback_model(self):
        """Create a simple ResNet-like model as fallback."""
        from clinical_ts.models.xresnet1d import xresnet1d50
        model = xresnet1d50(input_channels=3, num_classes=2)  # Binary for gait
        # Remove final classifier to use as feature extractor
        if hasattr(model, 'fc'):
            model.fc = nn.Identity()
        return model

    def forward(self, x):
        """
        Forward pass through ElderNet.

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

        # ElderNet expects 10-second windows at 30 Hz (300 samples)
        # Resample if needed
        target_length = 300
        if x_acc.shape[2] != target_length:
            x_acc = torch.nn.functional.interpolate(
                x_acc,
                size=target_length,
                mode='linear',
                align_corners=False
            )

        # Get embeddings from ElderNet
        if hasattr(self.eldernet, 'get_representation'):
            embeddings = self.eldernet.get_representation(x_acc)
        elif hasattr(self.eldernet, 'feature_extractor'):
            embeddings = self.eldernet.feature_extractor(x_acc)
        else:
            # Full forward pass (might include classification layer)
            embeddings = self.eldernet(x_acc)

        # Handle tuple outputs
        if isinstance(embeddings, tuple):
            embeddings = embeddings[0]

        # Flatten if needed
        if len(embeddings.shape) > 2:
            embeddings = embeddings.view(batch_size, -1)

        # Classification
        output = self.classifier(embeddings)

        return output
