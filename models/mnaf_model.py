"""
Main MNAF (Multimodal Neural Acoustic Fields) model.
Orchestrates all components: Visual Encoder -> Conformer -> Acoustic Synthesis.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple

from .visual_encoder import VisualEncoder
from .conformer import VisualAcousticConformer
from .acoustic_synthesis import AcousticSynthesisBlock
from ..utils.positional_encoding import PoseEncoder


class MNAFModel(nn.Module):
    """
    Main MNAF model combining visual, acoustic, and spatial information.
    
    Architecture:
    1. Visual Encoder: RGB image -> visual features
    2. Pose Encoder: listener/speaker poses -> pose embedding
    3. Conformer: visual features + audio -> fused features
    4. Acoustic Synthesis: fused features + pose -> synthesized audio
    """
    
    def __init__(
        self,
        config: Dict[str, Any]
    ):
        super().__init__()
        
        self.config = config
        
        # Extract configuration
        visual_config = config['model']['visual_encoder']
        pose_config = config['model']['pose_encoder']
        conformer_config = config['model']['conformer']
        synthesis_config = config['model']['acoustic_synthesis']
        
        # Initialize components
        self.visual_encoder = VisualEncoder(
            pretrained=visual_config['pretrained'],
            freeze_weights=visual_config['freeze_weights'],
            feature_dim=visual_config['feature_dim'],
            input_size=tuple(visual_config['input_size'])
        )
        
        self.pose_encoder = PoseEncoder(
            input_dim=pose_config['input_dim'],
            hidden_dims=pose_config['hidden_dims'],
            output_dim=pose_config['output_dim'],
            activation=pose_config['activation']
        )
        
        self.conformer = VisualAcousticConformer(
            visual_dim=visual_config['feature_dim'],
            audio_dim=conformer_config['audio_dim'],
            hidden_dim=conformer_config['hidden_dim'],
            num_heads=conformer_config['num_heads'],
            num_layers=conformer_config['num_layers'],
            dropout=conformer_config['dropout']
        )
        
        self.acoustic_synthesis = AcousticSynthesisBlock(
            input_dim=conformer_config['hidden_dim'],
            pose_dim=pose_config['output_dim'],
            hidden_dims=synthesis_config['hidden_dims'],
            output_dim=synthesis_config['output_dim'],
            kernel_size=synthesis_config['kernel_size'],
            dilation_rates=synthesis_config['dilation_rates'],
            use_gating=synthesis_config['use_gating']
        )
        
        # Audio preprocessing
        self.audio_preprocess = AudioPreprocessor(
            sample_rate=config['training']['sample_rate'],
            audio_length=config['training']['audio_length']
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights."""
        # Only initialize non-pretrained components
        for module in [self.pose_encoder, self.conformer, self.acoustic_synthesis]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Conv1d):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
    
    def forward(
        self,
        visual_image: torch.Tensor,
        source_audio: torch.Tensor,
        listener_pose: torch.Tensor,
        speaker_pose: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through the complete MNAF model.
        
        Args:
            visual_image: RGB image (B, C, H, W)
            source_audio: Source audio waveform (B, T)
            listener_pose: Listener pose (B, 6) [x, y, z, roll, pitch, yaw]
            speaker_pose: Speaker pose (B, 3) [x, y, z]
            mask: Optional attention mask
        
        Returns:
            Synthesized audio waveform (B, T)
        """
        # 1. Visual encoding
        visual_features = self.visual_encoder(visual_image)  # (B, visual_dim)
        
        # 2. Pose encoding
        poses = torch.cat([listener_pose, speaker_pose], dim=-1)  # (B, 9)
        pose_embedding = self.pose_encoder(poses)  # (B, pose_dim)
        
        # 3. Audio preprocessing
        processed_audio = self.audio_preprocess(source_audio)  # (B, T)
        
        # 4. Visual-acoustic fusion via Conformer
        fused_features = self.conformer(
            visual_features=visual_features,
            audio_features=processed_audio.unsqueeze(-1),  # (B, T, 1)
            mask=mask
        )  # (B, T, hidden_dim)
        
        # 5. Acoustic synthesis
        synthesized_audio = self.acoustic_synthesis(
            fused_features=fused_features,
            pose_embedding=pose_embedding
        )  # (B, 1, T)
        
        # Return mono audio
        return synthesized_audio.squeeze(1)  # (B, T)
    
    def encode_visual(self, visual_image: torch.Tensor) -> torch.Tensor:
        """Extract visual features only."""
        return self.visual_encoder(visual_image)
    
    def encode_poses(self, listener_pose: torch.Tensor, speaker_pose: torch.Tensor) -> torch.Tensor:
        """Extract pose embeddings only."""
        poses = torch.cat([listener_pose, speaker_pose], dim=-1)
        return self.pose_encoder(poses)
    
    def fuse_modalities(
        self,
        visual_features: torch.Tensor,
        audio_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Fuse visual and audio features."""
        return self.conformer(visual_features, audio_features, mask)
    
    def synthesize_audio(
        self,
        fused_features: torch.Tensor,
        pose_embedding: torch.Tensor
    ) -> torch.Tensor:
        """Synthesize audio from fused features."""
        return self.acoustic_synthesis(fused_features, pose_embedding).squeeze(1)
    
    def get_model_size(self) -> Dict[str, int]:
        """Get model size information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'visual_encoder_params': sum(p.numel() for p in self.visual_encoder.parameters()),
            'pose_encoder_params': sum(p.numel() for p in self.pose_encoder.parameters()),
            'conformer_params': sum(p.numel() for p in self.conformer.parameters()),
            'synthesis_params': sum(p.numel() for p in self.acoustic_synthesis.parameters())
        }


class AudioPreprocessor(nn.Module):
    """
    Audio preprocessing module for consistent input format.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        audio_length: float = 4.0,
        normalize: bool = True
    ):
        super().__init__()
        
        self.sample_rate = sample_rate
        self.audio_length = audio_length
        self.target_length = int(sample_rate * audio_length)
        self.normalize = normalize
    
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Preprocess audio to consistent format.
        
        Args:
            audio: Input audio (B, T) or (B, T, C)
        
        Returns:
            Preprocessed audio (B, target_length)
        """
        # Handle stereo audio
        if audio.dim() == 3:
            audio = audio.mean(dim=-1)  # Convert to mono
        
        # Ensure correct length
        if audio.size(-1) != self.target_length:
            if audio.size(-1) > self.target_length:
                # Truncate
                audio = audio[..., :self.target_length]
            else:
                # Pad
                padding = self.target_length - audio.size(-1)
                audio = torch.nn.functional.pad(audio, (0, padding))
        
        # Normalize
        if self.normalize:
            audio = audio / (torch.std(audio, dim=-1, keepdim=True) + 1e-8)
        
        return audio


class MNAFWithPhysicsHooks(MNAFModel):
    """
    MNAF model with hooks for future PINN integration.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Physics-related attributes
        self.physics_enabled = False
        self.spatial_points = None  # For spatial field prediction
        
    def enable_physics_mode(self, spatial_points: Optional[torch.Tensor] = None):
        """Enable physics-informed training mode."""
        self.physics_enabled = True
        self.spatial_points = spatial_points
    
    def disable_physics_mode(self):
        """Disable physics-informed training mode."""
        self.physics_enabled = False
        self.spatial_points = None
    
    def predict_spatial_field(
        self,
        visual_image: torch.Tensor,
        source_audio: torch.Tensor,
        spatial_points: torch.Tensor,
        listener_pose: torch.Tensor,
        speaker_pose: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict acoustic field at multiple spatial points.
        Hook for future PINN implementation.
        
        Args:
            visual_image: RGB image (B, C, H, W)
            source_audio: Source audio (B, T)
            spatial_points: Spatial query points (B, N, 3)
            listener_pose: Listener pose (B, 6)
            speaker_pose: Speaker pose (B, 3)
        
        Returns:
            Predicted acoustic field (B, N, T)
        """
        # For now, just return zeros as placeholder
        # This will be implemented when PINN is added
        B, N, _ = spatial_points.shape
        T = source_audio.size(-1)
        
        return torch.zeros(B, N, T, device=source_audio.device)
    
    def compute_physics_loss(
        self,
        predicted_field: torch.Tensor,
        spatial_points: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute physics loss based on wave equation.
        Hook for future PINN implementation.
        
        Args:
            predicted_field: Predicted acoustic field (B, N, T)
            spatial_points: Spatial points (B, N, 3)
        
        Returns:
            Physics loss scalar
        """
        # Placeholder implementation
        return torch.tensor(0.0, device=predicted_field.device)
