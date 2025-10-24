"""
Conformer architecture for visual-acoustic fusion in MNAF.
Implements cross-modal attention between visual and audio features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class MultiHeadCrossAttention(nn.Module):
    """
    Multi-head cross-attention between visual and audio features.
    """
    
    def __init__(
        self,
        visual_dim: int,
        audio_dim: int,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        assert hidden_dim % num_heads == 0
        
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Projections for visual features (queries)
        self.q_proj = nn.Linear(visual_dim, hidden_dim)
        self.k_proj = nn.Linear(audio_dim, hidden_dim)
        self.v_proj = nn.Linear(audio_dim, hidden_dim)
        
        # Output projection
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize attention weights."""
        for module in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    
    def forward(
        self,
        visual_features: torch.Tensor,
        audio_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Cross-attention forward pass.
        
        Args:
            visual_features: Visual features (B, seq_len_v, visual_dim)
            audio_features: Audio features (B, seq_len_a, audio_dim)
            mask: Optional attention mask
        
        Returns:
            Attended features (B, seq_len_v, hidden_dim)
        """
        B, seq_len_v, _ = visual_features.shape
        _, seq_len_a, _ = audio_features.shape
        
        # Project to queries, keys, values
        q = self.q_proj(visual_features)  # (B, seq_len_v, hidden_dim)
        k = self.k_proj(audio_features)   # (B, seq_len_a, hidden_dim)
        v = self.v_proj(audio_features)   # (B, seq_len_a, hidden_dim)
        
        # Reshape for multi-head attention
        q = q.view(B, seq_len_v, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, seq_len_a, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, seq_len_a, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attended = torch.matmul(attn_weights, v)
        
        # Reshape and project output
        attended = attended.transpose(1, 2).contiguous().view(
            B, seq_len_v, self.num_heads * self.head_dim
        )
        
        output = self.out_proj(attended)
        
        return output


class ConformerBlock(nn.Module):
    """
    Single Conformer block with feed-forward, self-attention, and convolution.
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        feed_forward_expansion_factor: int = 4
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # Feed-forward layers
        ff_dim = hidden_dim * feed_forward_expansion_factor
        self.ff1 = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # Self-attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Convolution module
        self.conv_module = ConvolutionModule(
            hidden_dim, conv_kernel_size, dropout
        )
        
        # Feed-forward layers (second)
        self.ff2 = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.norm4 = nn.LayerNorm(hidden_dim)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through Conformer block.
        
        Args:
            x: Input features (B, seq_len, hidden_dim)
            mask: Optional attention mask
        
        Returns:
            Output features (B, seq_len, hidden_dim)
        """
        # First feed-forward with residual
        residual = x
        x = self.norm1(x)
        x = self.ff1(x) + residual
        
        # Self-attention with residual
        residual = x
        x = self.norm2(x)
        x_attn, _ = self.self_attn(x, x, x, attn_mask=mask)
        x = x_attn + residual
        
        # Convolution with residual
        residual = x
        x = self.norm3(x)
        x = self.conv_module(x) + residual
        
        # Second feed-forward with residual
        residual = x
        x = self.norm4(x)
        x = self.ff2(x) + residual
        
        return x


class ConvolutionModule(nn.Module):
    """
    Convolution module for Conformer.
    """
    
    def __init__(
        self,
        hidden_dim: int,
        kernel_size: int = 31,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # Pointwise convolution
        self.pointwise_conv1 = nn.Conv1d(hidden_dim, hidden_dim * 2, 1)
        
        # Depthwise convolution
        self.depthwise_conv = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size,
            padding=kernel_size // 2, groups=hidden_dim
        )
        
        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(hidden_dim)
        
        # Activation
        self.activation = nn.SiLU()
        
        # Pointwise convolution
        self.pointwise_conv2 = nn.Conv1d(hidden_dim, hidden_dim, 1)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through convolution module.
        
        Args:
            x: Input features (B, seq_len, hidden_dim)
        
        Returns:
            Output features (B, seq_len, hidden_dim)
        """
        # Transpose for conv1d: (B, seq_len, hidden_dim) -> (B, hidden_dim, seq_len)
        x = x.transpose(1, 2)
        
        # Pointwise conv
        x = self.pointwise_conv1(x)
        
        # GLU activation
        x1, x2 = x.chunk(2, dim=1)
        x = x1 * torch.sigmoid(x2)
        
        # Depthwise conv
        x = self.depthwise_conv(x)
        
        # Batch norm
        x = self.batch_norm(x)
        
        # Activation
        x = self.activation(x)
        
        # Pointwise conv
        x = self.pointwise_conv2(x)
        
        # Dropout
        x = self.dropout(x)
        
        # Transpose back: (B, hidden_dim, seq_len) -> (B, seq_len, hidden_dim)
        x = x.transpose(1, 2)
        
        return x


class VisualAcousticConformer(nn.Module):
    """
    Main Conformer model for visual-acoustic fusion.
    """
    
    def __init__(
        self,
        visual_dim: int = 512,
        audio_dim: int = 1,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        dropout: float = 0.1,
        conv_kernel_size: int = 31
    ):
        super().__init__()
        
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.hidden_dim = hidden_dim
        
        # Input projections
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        
        # Cross-attention module
        self.cross_attention = MultiHeadCrossAttention(
            visual_dim=hidden_dim,
            audio_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Conformer blocks
        self.conformer_blocks = nn.ModuleList([
            ConformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                conv_kernel_size=conv_kernel_size,
                dropout=dropout
            ) for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights."""
        for module in [self.visual_proj, self.audio_proj, self.output_proj]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    
    def forward(
        self,
        visual_features: torch.Tensor,
        audio_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through visual-acoustic Conformer.
        
        Args:
            visual_features: Visual features (B, visual_dim)
            audio_features: Audio features (B, seq_len, audio_dim)
            mask: Optional attention mask
        
        Returns:
            Fused features (B, seq_len, hidden_dim)
        """
        # Project inputs
        visual_proj = self.visual_proj(visual_features)  # (B, hidden_dim)
        audio_proj = self.audio_proj(audio_features)     # (B, seq_len, hidden_dim)
        
        # Expand visual features for cross-attention
        visual_expanded = visual_proj.unsqueeze(1)  # (B, 1, hidden_dim)
        
        # Cross-attention: visual queries, audio keys/values
        fused_features = self.cross_attention(
            visual_expanded, audio_proj, mask
        )  # (B, 1, hidden_dim)
        
        # Expand to match audio sequence length
        seq_len = audio_proj.size(1)
        fused_features = fused_features.expand(-1, seq_len, -1)  # (B, seq_len, hidden_dim)
        
        # Add residual connection
        x = fused_features + audio_proj
        
        # Apply Conformer blocks
        for conformer_block in self.conformer_blocks:
            x = conformer_block(x, mask)
        
        # Output projection
        output = self.output_proj(x)
        output = self.dropout(output)
        
        return output
