"""Shared building blocks used across the movement foundation-model wrappers."""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# QUERY ATTENTION HEAD
# ============================================================================

class LearnableQueryAttentionPool1d(nn.Module):
    """V-JEPA (https://openreview.net/forum?id=WFYbBOEOtv) Learnable Query Attention Pooling"""
    def __init__(self, embed_dim: int, num_heads: int, output_dim: int = None, batch_first: bool = True, bias: bool = False):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) / embed_dim ** 0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim, bias=bias)
        self.num_heads = num_heads
        self.batch_first = batch_first
        self.bias = bias

    def forward(self, x):
        if self.batch_first:  # (B, Sx, E) otherwise (Sx, B, E)
            x = x.permute(1, 0, 2)  # (Sx, B, E)

        x, _ = F.multi_head_attention_forward(
            query=self.query.repeat(1, x.shape[1], 1),
            key=x,
            value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]) if self.bias else None,
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias if self.bias else None,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False
        )

        return x[0]


class QueryAttentionHead(nn.Module):
    """
    Learnable query attention pooling head (V-JEPA style)
    """
    def __init__(self, embedding_dim, num_classes, num_queries=1, num_heads=16, dropout=0.0, bias=False):
        """
        Args:
            embedding_dim: Dimension of input features from frozen backbone
            num_classes: Number of output classes
            num_queries: Not used (kept for API compatibility), always uses 1 query
            num_heads: Number of attention heads (default: 16)
            dropout: Not used (kept for API compatibility)
            bias: Whether to use bias in linear layers (default: False)
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.num_heads = num_heads

        # V-JEPA style attention pooling
        self.head = LearnableQueryAttentionPool1d(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            output_dim=num_classes,
            bias=bias
        )

    def forward(self, x):
        """
        Args:
            x: Input features [batch_size, seq_len, embedding_dim] or [batch_size, embedding_dim]
        Returns:
            logits: [batch_size, num_classes]
        """
        # Handle 2D input (batch, embed_dim)
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [batch_size, 1, embedding_dim]

        # Apply attention pooling (outputs directly to num_classes)
        logits = self.head(x)  # [batch_size, num_classes]

        return logits
