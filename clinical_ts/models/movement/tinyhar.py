"""TinyHAR: a lightweight HAR baseline model.

Reference: Zhou et al., "TinyHAR: A Lightweight Deep Learning Model Designed for
Human Activity Recognition", ISWC 2022. https://github.com/teco-kit/ISWC22-HAR
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# TINYHAR: Lightweight HAR Baseline Model
# ============================================================================

class TinyHAR_SelfAttention(nn.Module):
    """Self-attention for cross-channel interaction in TinyHAR."""

    def __init__(self, num_channels, n_features):
        super().__init__()
        self.query = nn.Linear(n_features, n_features, bias=False)
        self.key = nn.Linear(n_features, n_features, bias=False)
        self.value = nn.Linear(n_features, n_features, bias=False)
        self.gamma = nn.Parameter(torch.tensor([0.]))

    def forward(self, x):
        """
        Input: [B, C, F] - batch, channels, features
        Output: [B, C, F]
        """
        q, k, v = self.query(x), self.key(x), self.value(x)

        # Attention: [B, C, C]
        attn = F.softmax(torch.bmm(q, k.transpose(-1, -2)), dim=-1)

        # Apply attention to values
        out = torch.bmm(attn, v)

        # Residual connection with learnable weight
        out = self.gamma * out + x

        return out


class TinyHAR_FilterWeightedAggregation(nn.Module):
    """Filter-weighted aggregation for cross-channel fusion in TinyHAR."""

    def __init__(self, num_channels, n_features):
        super().__init__()
        self.value_proj = nn.Linear(n_features, n_features)
        self.value_act = nn.ReLU()
        self.weight_proj = nn.Linear(n_features, n_features)
        self.weight_act = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        """
        Input: [B, C, F] - batch, channels, features
        Output: [B, F] - aggregated across channels
        """
        # Compute attention weights
        weights = self.weight_act(self.weight_proj(x))
        weights = self.softmax(weights)

        # Compute values
        values = self.value_act(self.value_proj(x))

        # Weighted sum
        out = torch.sum(values * weights, dim=1)

        return out


class TinyHAR_TemporalAttention(nn.Module):
    """Temporal attention aggregation for TinyHAR."""

    def __init__(self, n_features):
        super().__init__()
        self.fc = nn.Linear(n_features, 1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        """
        Input: [B, L, F] - batch, time, features
        Output: [B, F] - aggregated across time
        """
        # Compute attention weights
        weights = self.fc(x).squeeze(-1)  # [B, L]
        weights = self.softmax(weights).unsqueeze(-1)  # [B, L, 1]

        # Weighted sum
        out = torch.sum(x * weights, dim=1)  # [B, F]

        return out


class TinyHAR(nn.Module):
    """
    TinyHAR: A Lightweight Deep Learning Model for Human Activity Recognition.

    Reference: Zhou et al., "TinyHAR: A Lightweight Deep Learning Model Designed
    for Human Activity Recognition", ISWC 2022.
    https://github.com/teco-kit/ISWC22-HAR

    Architecture:
    1. Channel-wise Conv2D feature extraction (with downsampling)
    2. Cross-channel self-attention interaction
    3. Cross-channel aggregation (filter-weighted)
    4. Temporal LSTM interaction
    5. Temporal attention aggregation
    6. Linear prediction head
    """

    def __init__(
        self,
        num_channels,
        num_classes,
        sequence_length=250,
        filter_num=64,
        nb_conv_layers=4,
        filter_size=5,
        dropout=0.1,
    ):
        super().__init__()

        self.num_channels = num_channels
        self.num_classes = num_classes
        self.sequence_length = sequence_length
        self.filter_num = filter_num

        # ============= PART 1: Channel-wise Feature Extraction =============
        # Input: [B, 1, L, C] -> Output: [B, filter_num, L', C]
        layers_conv = []
        in_channels = 1
        for i in range(nb_conv_layers):
            out_channels = filter_num
            stride = (2, 1) if i % 2 == 1 else (1, 1)  # Downsample on odd layers
            layers_conv.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, (filter_size, 1), stride, padding=(filter_size//2, 0)),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(out_channels)
            ))
            in_channels = out_channels
        self.layers_conv = nn.ModuleList(layers_conv)

        # Calculate downsampled length
        self.downsampled_length = self._get_downsampled_length(sequence_length, nb_conv_layers)

        # ============= PART 2: Cross-Channel Self-Attention =============
        self.channel_attention = TinyHAR_SelfAttention(num_channels, filter_num)

        # ============= PART 3: Cross-Channel Aggregation =============
        self.channel_aggregation = TinyHAR_FilterWeightedAggregation(num_channels, filter_num)
        self.activation = nn.ReLU()

        # ============= PART 4: Temporal LSTM =============
        self.temporal_lstm = nn.LSTM(
            input_size=filter_num,
            hidden_size=filter_num,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )

        # ============= PART 5: Temporal Attention Aggregation =============
        self.temporal_attention = TinyHAR_TemporalAttention(filter_num)

        self.dropout = nn.Dropout(dropout)

        # ============= PART 6: Prediction =============
        self.classifier = nn.Linear(filter_num, num_classes)

        print(f"TinyHAR initialized: {num_channels} channels, {sequence_length} seq_len -> {num_classes} classes")
        print(f"  Conv layers: {nb_conv_layers}, filter_num: {filter_num}, downsampled_length: {self.downsampled_length}")

    def _get_downsampled_length(self, seq_len, nb_conv_layers):
        """Calculate the temporal length after conv downsampling."""
        length = seq_len
        for i in range(nb_conv_layers):
            if i % 2 == 1:  # Downsample on odd layers
                length = length // 2
        return max(1, length)

    def forward(self, x):
        """
        Forward pass.

        Input: x of shape [B, C, L] (after ToTensor transpose) or [B, L, C]
        Output: [B, num_classes]
        """
        # Handle input shape - expect [B, C, L] from ToTensor
        # Handle NaN values in input
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

        if x.dim() == 3:
            # Detect format: if dim1 is small (<= num_channels) assume [B, C, L]
            if x.shape[1] <= self.num_channels and x.shape[2] > x.shape[1]:
                # [B, C, L] -> [B, 1, L, C]
                x = x.permute(0, 2, 1).unsqueeze(1)
            else:
                # [B, L, C] -> [B, 1, L, C]
                x = x.unsqueeze(1)

        # Part 1: Conv feature extraction
        # [B, 1, L, C] -> [B, F, L', C]
        for layer in self.layers_conv:
            x = layer(x)

        # Permute for attention: [B, F, L', C] -> [B, C, L', F]
        x = x.permute(0, 3, 2, 1)

        # Part 2: Cross-channel self-attention
        # Process each time step: [B, C, F] for each t
        x = torch.cat(
            [self.channel_attention(x[:, :, t, :]).unsqueeze(2) for t in range(x.shape[2])],
            dim=2
        )
        # [B, C, L', F]

        x = self.dropout(x)

        # Part 3: Cross-channel aggregation
        # Aggregate across channels for each time step
        x = torch.cat(
            [self.channel_aggregation(x[:, :, t, :]).unsqueeze(1) for t in range(x.shape[2])],
            dim=1
        )
        # [B, L', F]
        x = self.activation(x)

        # Part 4: Temporal LSTM
        x, _ = self.temporal_lstm(x)
        # [B, L', F]

        # Part 5: Temporal attention aggregation
        x = self.temporal_attention(x)
        # [B, F]

        # Part 6: Prediction
        x = self.classifier(x)
        # [B, num_classes]

        # NaN check
        x = torch.nan_to_num(x, nan=0.0)

        return x
