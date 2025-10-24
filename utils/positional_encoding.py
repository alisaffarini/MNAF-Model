"""
Positional encoding module for listener and speaker poses.
Converts 3D positions and orientations into learned embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class PoseEncoder(nn.Module):
    """
    MLP-based pose encoder that maps listener and speaker poses to embeddings.
    
    Input format:
    - Listener pose: [x, y, z, roll, pitch, yaw] (6D)
    - Speaker pose: [x, y, z] (3D)
    - Total input: 9D concatenated vector
    """
    
    def __init__(
        self,
        input_dim: int = 9,  # 6D listener + 3D speaker
        hidden_dims: list = [128, 256, 512],
        output_dim: int = 128,
        activation: str = "relu",
        dropout: float = 0.1
    ):
        """
        Initialize the pose encoder.
        
        Args:
            input_dim: Input dimension (listener + speaker pose)
            hidden_dims: List of hidden layer dimensions
            output_dim: Output embedding dimension
            activation: Activation function ('relu', 'gelu', 'silu')
            dropout: Dropout rate
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                self._get_activation(activation),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Final output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function module."""
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "silu": nn.SiLU(),
            "leaky_relu": nn.LeakyReLU(0.2),
            "tanh": nn.Tanh()
        }
        return activations.get(activation.lower(), nn.ReLU())
    
    def _initialize_weights(self):
        """Initialize MLP weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, poses: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the pose encoder.
        
        Args:
            poses: Input poses of shape (B, 9) or (B, N, 9)
                  Format: [listener_x, listener_y, listener_z, 
                          listener_roll, listener_pitch, listener_yaw,
                          speaker_x, speaker_y, speaker_z]
        
        Returns:
            Pose embeddings of shape (B, output_dim) or (B, N, output_dim)
        """
        return self.mlp(poses)


class SeparatePoseEncoder(nn.Module):
    """
    Separate encoders for listener and speaker poses with cross-attention.
    """
    
    def __init__(
        self,
        listener_dim: int = 6,  # 3D pos + 3D rot
        speaker_dim: int = 3,   # 3D pos
        hidden_dim: int = 128,
        output_dim: int = 128,
        use_cross_attention: bool = True
    ):
        super().__init__()
        
        self.use_cross_attention = use_cross_attention
        
        # Separate encoders
        self.listener_encoder = nn.Sequential(
            nn.Linear(listener_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.speaker_encoder = nn.Sequential(
            nn.Linear(speaker_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Cross-attention mechanism
        if use_cross_attention:
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=output_dim,
                num_heads=8,
                dropout=0.1,
                batch_first=True
            )
        
        # Final projection
        self.final_projection = nn.Linear(output_dim * 2, output_dim)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, listener_pose: torch.Tensor, speaker_pose: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with separate pose encoding.
        
        Args:
            listener_pose: Listener pose (B, 6)
            speaker_pose: Speaker pose (B, 3)
        
        Returns:
            Combined pose embedding (B, output_dim)
        """
        # Encode poses separately
        listener_emb = self.listener_encoder(listener_pose)  # (B, output_dim)
        speaker_emb = self.speaker_encoder(speaker_pose)    # (B, output_dim)
        
        if self.use_cross_attention:
            # Reshape for attention
            listener_emb = listener_emb.unsqueeze(1)  # (B, 1, output_dim)
            speaker_emb = speaker_emb.unsqueeze(1)   # (B, 1, output_dim)
            
            # Cross-attention
            attended_listener, _ = self.cross_attention(
                listener_emb, speaker_emb, speaker_emb
            )
            attended_speaker, _ = self.cross_attention(
                speaker_emb, listener_emb, listener_emb
            )
            
            # Concatenate attended features
            combined = torch.cat([
                attended_listener.squeeze(1),
                attended_speaker.squeeze(1)
            ], dim=-1)
        else:
            # Simple concatenation
            combined = torch.cat([listener_emb, speaker_emb], dim=-1)
        
        # Final projection
        output = self.final_projection(combined)
        
        return output


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for spatial coordinates.
    Useful for encoding continuous spatial positions.
    """
    
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-torch.log(torch.tensor(10000.0)) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (B, seq_len, d_model)
        
        Returns:
            Input with positional encoding added
        """
        return x + self.pe[:, :x.size(1)]
