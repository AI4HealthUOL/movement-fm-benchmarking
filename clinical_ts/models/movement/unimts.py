"""UniMTS foundation model: self-contained ST-GCN implementation.

Contains the skeleton graph utilities, the ST-GCN backbone, the _ScaleAccChannels
transform (g -> m/s^2) and the UniMTSClassifier used by the benchmarking pipeline.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# UNIMTS FOUNDATION MODEL INTEGRATION (SELF-CONTAINED)
# ============================================================================

def unimts_get_hop_distance(num_node, edge, max_hop=1):
    """Get hop distance matrix for graph connectivity."""
    A = np.zeros((num_node, num_node))
    for i, j in edge:
        A[j, i] = 1
        A[i, j] = 1

    # compute hop steps
    hop_dis = np.zeros((num_node, num_node)) + np.inf
    transfer_mat = [np.linalg.matrix_power(A, d) for d in range(max_hop + 1)]
    arrive_mat = (np.stack(transfer_mat) > 0)
    for d in range(max_hop, -1, -1):
        hop_dis[arrive_mat[d]] = d
    return hop_dis

def unimts_normalize_digraph(A):
    """Normalize directed graph adjacency matrix."""
    Dl = np.sum(A, 0)
    num_node = A.shape[0]
    Dn = np.zeros((num_node, num_node))
    for i in range(num_node):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i]**(-1)
    AD = np.dot(A, Dn)
    return AD

class UniMTSGraph:
    """Graph structure for UniMTS skeleton modeling."""
    def __init__(self, strategy='spatial', max_hop=1, dilation=1):
        self.max_hop = max_hop
        self.dilation = dilation
        self.get_edge()
        self.hop_dis = unimts_get_hop_distance(self.num_node, self.edge, max_hop=max_hop)
        self.get_adjacency(strategy)

    def get_edge(self):
        # Define the 22-joint skeleton connectivity
        self.num_node = 22
        self_link = [(i, i) for i in range(self.num_node)]
        neighbor_link = [(1,0), (2,1), (3,2), (4,3), (5,0), (6,5), (7,6), (8,7), (9,0), (10,9), (11,10), (12,11),
                        (13,12), (14,11), (15,14), (16,15), (17,16), (18,11), (19,18), (20,19), (21,20)]
        self.edge = self_link + neighbor_link
        self.center = 0

    def get_adjacency(self, strategy):
        valid_hop = range(0, self.max_hop + 1, self.dilation)
        adjacency = np.zeros((self.num_node, self.num_node))
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1
        normalize_adjacency = unimts_normalize_digraph(adjacency)

        if strategy == 'uniform':
            A = np.zeros((1, self.num_node, self.num_node))
            A[0] = normalize_adjacency
            self.A = A
        elif strategy == 'distance':
            A = np.zeros((len(valid_hop), self.num_node, self.num_node))
            for i, hop in enumerate(valid_hop):
                A[i][self.hop_dis == hop] = normalize_adjacency[self.hop_dis == hop]
            self.A = A
        elif strategy == 'spatial':
            A = []
            for hop in valid_hop:
                a_root = np.zeros((self.num_node, self.num_node))
                a_close = np.zeros((self.num_node, self.num_node))
                a_further = np.zeros((self.num_node, self.num_node))
                for i in range(self.num_node):
                    for j in range(self.num_node):
                        if self.hop_dis[j, i] == hop:
                            if self.hop_dis[j, self.center] == self.hop_dis[i, self.center]:
                                a_root[j, i] = normalize_adjacency[j, i]
                            elif self.hop_dis[j, self.center] > self.hop_dis[i, self.center]:
                                a_close[j, i] = normalize_adjacency[j, i]
                            else:
                                a_further[j, i] = normalize_adjacency[j, i]
                if hop == 0:
                    A.append(a_root)
                else:
                    A.append(a_root + a_close)
                    A.append(a_further)
            A = np.stack(A)
            self.A = A
        else:
            raise ValueError("Unknown strategy")

class UniMTSConvTemporalGraphical(nn.Module):
    """Graph convolution module for UniMTS."""
    def __init__(self, in_channels, out_channels, kernel_size, t_kernel_size=1, t_stride=1,
                 t_padding=0, t_dilation=1, bias=True):
        super().__init__()

        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels * kernel_size, kernel_size=(t_kernel_size, 1),
                             padding=(t_padding, 0), stride=(t_stride, 1), dilation=(t_dilation, 1), bias=bias)

    def forward(self, x, A):
        assert A.size(0) == self.kernel_size
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc//self.kernel_size, t, v)
        x = torch.einsum('nkctv,kvw->nctw', (x, A))
        return x.contiguous(), A

class UniMTSSTGCNBlock(nn.Module):
    """Spatio-temporal graph convolutional block."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0, residual=True):
        super().__init__()

        assert len(kernel_size) == 2
        assert kernel_size[0] % 2 == 1
        padding = ((kernel_size[0] - 1) // 2, 0)

        self.gcn = UniMTSConvTemporalGraphical(in_channels, out_channels, kernel_size[1])
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, (kernel_size[0], 1), (stride, 1), padding),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )

        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        res = self.residual(x)
        x, A = self.gcn(x, A)
        x = self.tcn(x) + res
        return self.relu(x), A

class UniMTSST_GCN_18(nn.Module):
    """UniMTS Spatial Temporal Graph Convolutional Network."""
    def __init__(self, in_channels, edge_importance_weighting=True, data_bn=True, **kwargs):
        super().__init__()

        # Load graph
        self.graph = UniMTSGraph()
        A = torch.tensor(self.graph.A, dtype=torch.float32, requires_grad=False)
        self.register_buffer('A', A)

        # Build networks
        spatial_kernel_size = A.size(0)
        temporal_kernel_size = 9
        kernel_size = (temporal_kernel_size, spatial_kernel_size)
        self.data_bn = nn.BatchNorm1d(in_channels * A.size(1)) if data_bn else nn.Identity()

        kwargs0 = {k: v for k, v in kwargs.items() if k != 'dropout'}
        self.st_gcn_networks = nn.ModuleList((
            UniMTSSTGCNBlock(in_channels, 64, kernel_size, 1, residual=False, **kwargs0),
            UniMTSSTGCNBlock(64, 64, kernel_size, 1, **kwargs),
            UniMTSSTGCNBlock(64, 64, kernel_size, 1, **kwargs),
            UniMTSSTGCNBlock(64, 64, kernel_size, 1, **kwargs),
            UniMTSSTGCNBlock(64, 128, kernel_size, 2, **kwargs),
            UniMTSSTGCNBlock(128, 128, kernel_size, 1, **kwargs),
            UniMTSSTGCNBlock(128, 128, kernel_size, 1, **kwargs),
            UniMTSSTGCNBlock(128, 256, kernel_size, 2, **kwargs),
            UniMTSSTGCNBlock(256, 256, kernel_size, 1, **kwargs),
            UniMTSSTGCNBlock(256, 512, kernel_size, 1, **kwargs),
        ))

        # Initialize parameters for edge importance weighting
        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([
                nn.Parameter(torch.ones(self.A.size()))
                for i in self.st_gcn_networks
            ])
        else:
            self.edge_importance = [1] * len(self.st_gcn_networks)

    def forward(self, x):
        # Data normalization
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous()
        x = x.view(N * M, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T)
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = x.view(N * M, C, T, V)

        # Forward through ST-GCN blocks
        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            x, _ = gcn(x, self.A * importance)

        # Global pooling
        x = F.avg_pool2d(x, x.size()[2:])  # (b, 512, 1, 1)
        x = x.view(N, M, -1, 1, 1).mean(dim=1)  # (b, 512, 1, 1)
        return x

class _ScaleAccChannels(object):
    """Multiply the first ``n_acc`` channels by a constant scale.

    Used to convert canonical g-units (the on-disk format from datasets/) back to
    m/s^2 for the small set of FMs (currently just UniMTS) whose pretraining used
    m/s^2 instead of g.
    """
    def __init__(self, scale: float, n_acc: int = 3):
        self.scale = float(scale)
        self.n_acc = int(n_acc)

    def __call__(self, sample):
        data, label, static, static_cat, idxs = sample
        data = data.copy()
        n = min(self.n_acc, data.shape[-1])
        data[..., :n] = data[..., :n] * self.scale
        return (data, label, static, static_cat, idxs)

class UniMTSClassifier(nn.Module):
    """Self-contained UniMTS classifier."""
    def __init__(self, checkpoint_path, num_classes, num_channels=6):
        super().__init__()

        self.num_channels = num_channels
        self.num_classes = num_classes
        self.sensor_joint_mapping = None  # Will be set from dataset metadata
        self.detailed_channel_mapping = None  # Will be set from dataset metadata (channel_name -> channel_idx)

        # Create the ST-GCN backbone
        base_channel = 6  # 3 acc + 3 gyro
        self.backbone = UniMTSST_GCN_18(in_channels=base_channel)

        # Classification head
        self.classifier = nn.Linear(512, num_classes)

        # Load pretrained weights if available
        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                # Handle different checkpoint formats
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint

                # Load backbone weights (ignore classifier weights for different num_classes)
                backbone_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith('model.acc.'):
                        # Remove 'model.acc.' prefix to match our backbone
                        new_key = k[len('model.acc.'):]
                        backbone_state_dict[new_key] = v

                self.backbone.load_state_dict(backbone_state_dict, strict=False)
                print(f"Loaded UniMTS checkpoint from {checkpoint_path}")
            except Exception as e:
                print(f"Warning: Could not load UniMTS checkpoint: {e}")
                print("Using randomly initialized weights")
        else:
            print(f"Warning: Checkpoint path {checkpoint_path} not found. Using randomly initialized weights")

    def set_sensor_joint_mapping(self, joint_mapping):
        """Set the sensor to joint mapping from dataset metadata."""
        self.sensor_joint_mapping = joint_mapping

    def set_detailed_channel_mapping(self, channel_mapping):
        """Set the detailed channel-to-joint mapping from dataset metadata."""
        self.detailed_channel_mapping = channel_mapping

    def get_model_transforms(self, tfms_lst):
        """UniMTS was pretrained on m/s^2 data. The canonical on-disk unit in
        datasets/processed_data is g, so we scale the first 3 (acc) channels by
        9.80665 here. The hook runs after Resample/Normalize and before ToTensor.
        """
        n_acc = 3
        tfms_lst.append(_ScaleAccChannels(scale=9.80665, n_acc=n_acc))
        return tfms_lst

    def _apply_detailed_channel_mapping(self, x_joints, x, batch_size, seq_len):
        """
        Apply detailed channel mapping to place sensor data at specific joints.

        Args:
            x_joints: Target tensor [batch, 6, seq_len, 22, 1]
            x: Input sensor data [batch, channels, seq_len]
            batch_size: Batch size
            seq_len: Sequence length
        """
        # Parse channel mappings to extract modality, axis, and joint info
        for channel_name, channel_idx in self.detailed_channel_mapping.items():
            if channel_idx >= x.shape[1]:  # Skip if channel doesn't exist in data
                continue

            # Parse channel name: modality_axis_joint (e.g., 'acc_x_17')
            parts = channel_name.split('_')
            if len(parts) >= 3:
                modality = parts[0]  # 'acc', 'gyro', etc.
                axis = parts[1]      # 'x', 'y', 'z', or '0' for single-channel
                joint = int(parts[2]) # Joint index

                # Map modalities to output channels
                if modality == 'acc':
                    # Map to accelerometer channels (0, 1, 2)
                    if axis == 'x':
                        out_channel = 0
                    elif axis == 'y':
                        out_channel = 1
                    elif axis == 'z':
                        out_channel = 2
                    else:
                        out_channel = 0  # Default to x for single-channel

                elif modality == 'gyro':
                    # Map to gyroscope channels (3, 4, 5)
                    if axis == 'x':
                        out_channel = 3
                    elif axis == 'y':
                        out_channel = 4
                    elif axis == 'z':
                        out_channel = 5
                    else:
                        out_channel = 3  # Default to x for single-channel

                else:
                    # For other modalities (EDA, temp, BVP), map to first available acc channel
                    # This is a simplification - in practice, you might want different handling
                    out_channel = 0

                # Place the channel data at the specified joint
                if 0 <= joint < 22 and 0 <= out_channel < 6:
                    x_joints[:, out_channel, :, joint, 0] = x[:, channel_idx, :]

    def _convert_data_format(self, x):
        """Convert input data to UniMTS expected format using sensor-specific joint mappings."""
        # Input: x [batch_size, channels, sequence_length]
        # UniMTS expects: [N, C, T, V, M] where V=22 joints, M=1 person

        batch_size, channels, seq_len = x.shape

        # Create the expected 5D tensor: [N, C, T, V, M]
        x_joints = torch.zeros(batch_size, 6, seq_len, 22, 1, device=x.device)

        # Use detailed channel mapping if available (most precise)
        if self.detailed_channel_mapping is not None:
            self._apply_detailed_channel_mapping(x_joints, x, batch_size, seq_len)
        # Otherwise use sensor joint mapping if available
        elif self.sensor_joint_mapping is not None:
            # Map sensors to specific joints based on dataset metadata
            sensor_locations = list(self.sensor_joint_mapping.keys())
            channels_per_sensor = channels // len(sensor_locations) if len(sensor_locations) > 0 else channels

            for sensor_idx, (sensor_name, joint_indices) in enumerate(self.sensor_joint_mapping.items()):
                start_ch = sensor_idx * channels_per_sensor
                end_ch = start_ch + channels_per_sensor

                if end_ch <= channels:  # Ensure we don't exceed available channels
                    sensor_data = x[:, start_ch:end_ch, :]

                    # Determine how to map channels (acc, gyro, or mixed)
                    if channels_per_sensor >= 6:  # 3 acc + 3 gyro
                        acc_data = sensor_data[:, :3, :]
                        gyro_data = sensor_data[:, 3:6, :]
                    elif channels_per_sensor == 3:  # Only acc or gyro
                        acc_data = sensor_data
                        gyro_data = sensor_data  # Use same data for both
                    else:
                        # Pad or truncate to 3 channels
                        acc_data = torch.zeros(batch_size, 3, seq_len, device=x.device)
                        acc_data[:, :min(3, channels_per_sensor), :] = sensor_data[:, :min(3, channels_per_sensor), :]
                        gyro_data = acc_data.clone()

                    # Place sensor data at specified joints for this sensor
                    for joint_idx in joint_indices:
                        x_joints[:, :3, :, joint_idx, 0] = acc_data
                        x_joints[:, 3:6, :, joint_idx, 0] = gyro_data

        else:
            # Fallback to original generic mapping
            if channels >= 6:  # 3 acc + 3 gyro (or more)
                # Place sensor data at key joints
                key_joints = [0, 5, 7, 9, 14, 21]  # Distribute across skeleton (corrected: joint 7 is right ankle)
                for joint_idx in key_joints:
                    x_joints[:, :3, :, joint_idx, 0] = x[:, :3, :]  # Accelerometer
                    x_joints[:, 3:6, :, joint_idx, 0] = x[:, 3:6, :]  # Gyroscope
            elif channels == 3:  # Only accelerometer
                # Replicate to all channels and joints
                key_joints = [0, 5, 7, 9, 14, 21]  # Distribute across skeleton (corrected: joint 7 is right ankle)
                for joint_idx in key_joints:
                    x_joints[:, :3, :, joint_idx, 0] = x  # Accelerometer
                    x_joints[:, 3:6, :, joint_idx, 0] = x  # Use acc for gyro too
            else:
                # Zero-pad to 6 channels first
                x_padded = torch.zeros(batch_size, 6, seq_len, device=x.device)
                x_padded[:, :channels, :] = x
                return self._convert_data_format(x_padded)

        return x_joints

    def forward(self, x):
        """Forward pass through UniMTS."""
        # Convert data format
        x_converted = self._convert_data_format(x)

        features = self.backbone(x_converted)  # (batch, 512, 1, 1)
        features = features.squeeze(-1).squeeze(-1)  # (batch, 512)

        # Classification
        output = self.classifier(features)

        return output

