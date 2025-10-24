"""
Acoustic Synthesis Block for MNAF.
Implements stacked convolutional layers with gating mechanism for audio synthesis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class GatedActivation(nn.Module):
    """
    Gated activation function: h = tanh(W_f * x) ⊙ σ(W_g * x)
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        self.filter_conv = nn.Conv1d(in_channels, out_channels, 1)
        self.gate_conv = nn.Conv1d(in_channels, out_channels, 1)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.filter_conv.weight)
        nn.init.zeros_(self.filter_conv.bias)
        nn.init.xavier_uniform_(self.gate_conv.weight)
        nn.init.zeros_(self.gate_conv.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through gated activation.
        
        Args:
            x: Input tensor (B, C, L)
        
        Returns:
            Gated output (B, C, L)
        """
        filter_out = torch.tanh(self.filter_conv(x))
        gate_out = torch.sigmoid(self.gate_conv(x))
        
        return filter_out * gate_out


class DilatedConvBlock(nn.Module):
    """
    Dilated convolutional block with gating mechanism.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        use_gating: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.use_gating = use_gating
        
        # Dilated convolution
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            dilation=dilation, padding=padding
        )
        
        # Gating mechanism
        if use_gating:
            self.gated_activation = GatedActivation(out_channels, out_channels)
        else:
            self.activation = nn.ReLU()
        
        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(out_channels)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Residual connection
        self.residual_conv = None
        if in_channels != out_channels:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through dilated conv block.
        
        Args:
            x: Input tensor (B, C, L)
        
        Returns:
            Output tensor (B, C, L)
        """
        residual = x
        
        # Dilated convolution
        out = self.conv(x)
        out = self.batch_norm(out)
        
        # Gating or activation
        if self.use_gating:
            out = self.gated_activation(out)
        else:
            out = self.activation(out)
        
        # Residual connection
        if self.residual_conv is not None:
            residual = self.residual_conv(residual)
        
        out = out + residual
        out = self.dropout(out)
        
        return out


class PoseConditioning(nn.Module):
    """
    Pose conditioning module for acoustic synthesis.
    """
    
    def __init__(
        self,
        pose_dim: int,
        audio_dim: int,
        hidden_dim: int = 128
    ):
        super().__init__()
        
        self.pose_dim = pose_dim
        self.audio_dim = audio_dim
        
        # Pose processing
        self.pose_mlp = nn.Sequential(
            nn.Linear(pose_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, audio_dim)
        )
        
        # Initialize weights
        for module in self.pose_mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        audio_features: torch.Tensor,
        pose_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply pose conditioning to audio features.
        
        Args:
            audio_features: Audio features (B, C, L)
            pose_embedding: Pose embedding (B, pose_dim)
        
        Returns:
            Conditioned audio features (B, C, L)
        """
        # Process pose embedding
        pose_condition = self.pose_mlp(pose_embedding)  # (B, audio_dim)
        
        # Expand pose condition to match audio sequence length
        seq_len = audio_features.size(-1)
        pose_condition = pose_condition.unsqueeze(-1).expand(-1, -1, seq_len)
        
        # Add pose conditioning
        conditioned_features = audio_features + pose_condition
        
        return conditioned_features


class AcousticSynthesisBlock(nn.Module):
    """
    Main acoustic synthesis block with stacked convolutions and gating.
    """
    
    def __init__(
        self,
        input_dim: int = 256,  # Fused features from Conformer
        pose_dim: int = 128,   # Pose embedding dimension
        hidden_dims: List[int] = [512, 256, 128],
        output_dim: int = 1,   # Mono audio output
        kernel_size: int = 3,
        dilation_rates: List[int] = [1, 2, 4, 8],
        use_gating: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.pose_dim = pose_dim
        self.output_dim = output_dim
        
        # Input projection
        self.input_proj = nn.Conv1d(input_dim, hidden_dims[0], 1)
        
        # Pose conditioning
        self.pose_conditioning = PoseConditioning(
            pose_dim=pose_dim,
            audio_dim=hidden_dims[0]
        )
        
        # Stacked dilated convolution blocks
        self.conv_blocks = nn.ModuleList()
        
        prev_dim = hidden_dims[0]
        for i, hidden_dim in enumerate(hidden_dims[1:], 1):
            # Use different dilation rates
            dilation = dilation_rates[i % len(dilation_rates)]
            
            conv_block = DilatedConvBlock(
                in_channels=prev_dim,
                out_channels=hidden_dim,
                kernel_size=kernel_size,
                dilation=dilation,
                use_gating=use_gating,
                dropout=dropout
            )
            self.conv_blocks.append(conv_block)
            prev_dim = hidden_dim
        
        # Output projection
        self.output_proj = nn.Conv1d(prev_dim, output_dim, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights."""
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
    
    def forward(
        self,
        fused_features: torch.Tensor,
        pose_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through acoustic synthesis block.
        
        Args:
            fused_features: Fused features from Conformer (B, seq_len, input_dim)
            pose_embedding: Pose embedding (B, pose_dim)
        
        Returns:
            Synthesized audio waveform (B, output_dim, seq_len)
        """
        # Transpose for conv1d: (B, seq_len, input_dim) -> (B, input_dim, seq_len)
        x = fused_features.transpose(1, 2)
        
        # Input projection
        x = self.input_proj(x)
        
        # Apply pose conditioning
        x = self.pose_conditioning(x, pose_embedding)
        
        # Apply stacked convolution blocks
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        # Output projection
        audio_output = self.output_proj(x)
        
        return audio_output


class WaveNetStyleSynthesis(nn.Module):
    """
    WaveNet-style acoustic synthesis with skip connections.
    """
    
    def __init__(
        self,
        input_dim: int = 256,
        pose_dim: int = 128,
        hidden_dim: int = 256,
        output_dim: int = 1,
        num_layers: int = 8,
        kernel_size: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.pose_dim = pose_dim
        
        # Input projection
        self.input_proj = nn.Conv1d(input_dim, hidden_dim, 1)
        
        # Pose conditioning
        self.pose_conditioning = PoseConditioning(pose_dim, hidden_dim)
        
        # WaveNet-style layers
        self.layers = nn.ModuleList()
        self.skip_connections = nn.ModuleList()
        
        for i in range(num_layers):
            dilation = 2 ** (i % 8)  # Exponential dilation
            
            # Main convolution layer
            layer = DilatedConvBlock(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                kernel_size=kernel_size,
                dilation=dilation,
                use_gating=True,
                dropout=dropout
            )
            self.layers.append(layer)
            
            # Skip connection
            skip = nn.Conv1d(hidden_dim, hidden_dim, 1)
            self.skip_connections.append(skip)
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, 1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, output_dim, 1)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights."""
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        
        for skip in self.skip_connections:
            nn.init.xavier_uniform_(skip.weight)
            nn.init.zeros_(skip.bias)
    
    def forward(
        self,
        fused_features: torch.Tensor,
        pose_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through WaveNet-style synthesis.
        
        Args:
            fused_features: Fused features (B, seq_len, input_dim)
            pose_embedding: Pose embedding (B, pose_dim)
        
        Returns:
            Synthesized audio (B, output_dim, seq_len)
        """
        # Transpose for conv1d
        x = fused_features.transpose(1, 2)
        
        # Input projection
        x = self.input_proj(x)
        
        # Pose conditioning
        x = self.pose_conditioning(x, pose_embedding)
        
        # Apply WaveNet layers with skip connections
        skip_outputs = []
        
        for layer, skip in zip(self.layers, self.skip_connections):
            x = layer(x)
            skip_outputs.append(skip(x))
        
        # Sum skip connections
        skip_sum = torch.stack(skip_outputs, dim=0).sum(dim=0)
        
        # Output layers
        audio_output = self.output_layers(skip_sum)
        
        return audio_output
