"""
Visual Encoder implementation using ResNet18 with DietNeRF-style feature extraction.
This module extracts visual features from RGB images for multimodal fusion.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Tuple, Optional


class VisualEncoder(nn.Module):
    """
    ResNet18-based visual encoder for extracting features from RGB images.
    Uses pretrained weights and freezes them for feature extraction only.
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        freeze_weights: bool = True,
        feature_dim: int = 512,
        input_size: Tuple[int, int, int] = (3, 224, 224)
    ):
        """
        Initialize the visual encoder.
        
        Args:
            pretrained: Whether to use pretrained ImageNet weights
            freeze_weights: Whether to freeze the backbone weights
            feature_dim: Output feature dimension
            input_size: Input image size (C, H, W)
        """
        super().__init__()
        
        self.input_size = input_size
        self.feature_dim = feature_dim
        
        # Load pretrained ResNet18
        self.backbone = models.resnet18(pretrained=pretrained)
        
        # Remove the final classification layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
        
        # Add adaptive pooling and projection layer
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection = nn.Linear(512, feature_dim)  # ResNet18 outputs 512 features
        
        # Freeze backbone weights if requested
        if freeze_weights:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Initialize projection layer
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the visual encoder.
        
        Args:
            x: Input RGB images of shape (B, C, H, W)
            
        Returns:
            Visual features of shape (B, feature_dim)
        """
        # Extract features using ResNet18 backbone
        features = self.backbone(x)  # (B, 512, H', W')
        
        # Global average pooling
        pooled = self.adaptive_pool(features)  # (B, 512, 1, 1)
        pooled = pooled.view(pooled.size(0), -1)  # (B, 512)
        
        # Project to desired feature dimension
        visual_features = self.projection(pooled)  # (B, feature_dim)
        
        return visual_features
    
    def get_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get spatial feature map before global pooling.
        Useful for attention mechanisms in the Conformer.
        
        Args:
            x: Input RGB images of shape (B, C, H, W)
            
        Returns:
            Spatial feature map of shape (B, 512, H', W')
        """
        return self.backbone(x)
    
    def get_feature_dim(self) -> int:
        """Get the output feature dimension."""
        return self.feature_dim
    
    def get_spatial_feature_dim(self) -> int:
        """Get the spatial feature dimension before projection."""
        return 512


class VisualEncoderWithSpatialFeatures(nn.Module):
    """
    Extended visual encoder that preserves spatial information for attention mechanisms.
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        freeze_weights: bool = True,
        spatial_feature_dim: int = 512,
        global_feature_dim: int = 256
    ):
        super().__init__()
        
        self.spatial_feature_dim = spatial_feature_dim
        self.global_feature_dim = global_feature_dim
        
        # Load pretrained ResNet18
        self.backbone = models.resnet18(pretrained=pretrained)
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
        
        # Project spatial features
        self.spatial_projection = nn.Conv2d(512, spatial_feature_dim, 1)
        
        # Project global features
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_projection = nn.Linear(512, global_feature_dim)
        
        if freeze_weights:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Initialize projections
        nn.init.xavier_uniform_(self.spatial_projection.weight)
        nn.init.zeros_(self.spatial_projection.bias)
        nn.init.xavier_uniform_(self.global_projection.weight)
        nn.init.zeros_(self.global_projection.bias)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both spatial and global features.
        
        Args:
            x: Input RGB images of shape (B, C, H, W)
            
        Returns:
            Tuple of (spatial_features, global_features)
            - spatial_features: (B, spatial_feature_dim, H', W')
            - global_features: (B, global_feature_dim)
        """
        # Extract backbone features
        backbone_features = self.backbone(x)  # (B, 512, H', W')
        
        # Spatial features for attention
        spatial_features = self.spatial_projection(backbone_features)
        
        # Global features for fusion
        global_pooled = self.global_pool(backbone_features)
        global_pooled = global_pooled.view(global_pooled.size(0), -1)
        global_features = self.global_projection(global_pooled)
        
        return spatial_features, global_features
