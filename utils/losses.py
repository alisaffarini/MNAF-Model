"""
Loss functions for MNAF training.
Implements composite loss combining waveform, spectrogram, and perceptual losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from typing import Dict, Optional, Tuple
import numpy as np


class WaveformLoss(nn.Module):
    """
    Waveform-level loss functions (L1 and L2).
    """
    
    def __init__(self, loss_type: str = "l1", reduction: str = "mean"):
        super().__init__()
        
        self.loss_type = loss_type.lower()
        self.reduction = reduction
        
        if self.loss_type == "l1":
            self.loss_fn = nn.L1Loss(reduction=reduction)
        elif self.loss_type == "l2":
            self.loss_fn = nn.MSELoss(reduction=reduction)
        elif self.loss_type == "smooth_l1":
            self.loss_fn = nn.SmoothL1Loss(reduction=reduction)
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute waveform loss.
        
        Args:
            pred: Predicted audio waveform (B, T)
            target: Target audio waveform (B, T)
        
        Returns:
            Waveform loss scalar
        """
        return self.loss_fn(pred, target)


class SpectrogramLoss(nn.Module):
    """
    Spectrogram-based loss using STFT.
    """
    
    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: Optional[int] = None,
        window: str = "hann",
        loss_type: str = "l1",
        log_magnitude: bool = True
    ):
        super().__init__()
        
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.log_magnitude = log_magnitude
        
        # STFT parameters
        self.stft_params = {
            'n_fft': n_fft,
            'hop_length': hop_length,
            'win_length': self.win_length,
            'window': window,
            'return_complex': True
        }
        
        # Loss function
        if loss_type.lower() == "l1":
            self.loss_fn = nn.L1Loss()
        elif loss_type.lower() == "l2":
            self.loss_fn = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute spectrogram loss.
        
        Args:
            pred: Predicted audio waveform (B, T)
            target: Target audio waveform (B, T)
        
        Returns:
            Spectrogram loss scalar
        """
        # Create window tensor on same device as input
        window = torch.hann_window(self.win_length, device=pred.device)
        
        # Compute STFT
        pred_stft = torch.stft(
            pred, 
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True
        )
        target_stft = torch.stft(
            target,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True
        )
        
        # Get magnitude spectrograms
        pred_mag = torch.abs(pred_stft)
        target_mag = torch.abs(target_stft)
        
        # Apply log if requested
        if self.log_magnitude:
            pred_mag = torch.log(pred_mag + 1e-8)
            target_mag = torch.log(target_mag + 1e-8)
        
        # Compute loss
        loss = self.loss_fn(pred_mag, target_mag)
        
        return loss


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using pre-trained audio features.
    """
    
    def __init__(
        self,
        feature_extractor: str = "mel_spectrogram",
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 256,
        loss_type: str = "l2"
    ):
        super().__init__()
        
        self.feature_extractor = feature_extractor
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        
        # Mel spectrogram transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0
        )
        
        # Loss function
        if loss_type.lower() == "l1":
            self.loss_fn = nn.L1Loss()
        elif loss_type.lower() == "l2":
            self.loss_fn = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute perceptual loss.
        
        Args:
            pred: Predicted audio waveform (B, T)
            target: Target audio waveform (B, T)
        
        Returns:
            Perceptual loss scalar
        """
        # Move mel_transform to same device as input
        if self.mel_transform.mel_scale.fb.device != pred.device:
            self.mel_transform = self.mel_transform.to(pred.device)
        
        # Compute mel spectrograms
        pred_mel = self.mel_transform(pred)
        target_mel = self.mel_transform(target)
        
        # Apply log
        pred_mel = torch.log(pred_mel + 1e-8)
        target_mel = torch.log(target_mel + 1e-8)
        
        # Compute loss
        loss = self.loss_fn(pred_mel, target_mel)
        
        return loss


class MultiScaleSpectrogramLoss(nn.Module):
    """
    Multi-scale spectrogram loss using different STFT parameters.
    """
    
    def __init__(
        self,
        scales: list = [(1024, 256), (512, 128), (256, 64)],
        loss_type: str = "l1",
        log_magnitude: bool = True
    ):
        super().__init__()
        
        self.scales = scales
        self.log_magnitude = log_magnitude
        
        # Loss function
        if loss_type.lower() == "l1":
            self.loss_fn = nn.L1Loss()
        elif loss_type.lower() == "l2":
            self.loss_fn = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute multi-scale spectrogram loss.
        
        Args:
            pred: Predicted audio waveform (B, T)
            target: Target audio waveform (B, T)
        
        Returns:
            Multi-scale spectrogram loss scalar
        """
        total_loss = 0.0
        
        for n_fft, hop_length in self.scales:
            # Compute STFT
            pred_stft = torch.stft(
                pred, n_fft=n_fft, hop_length=hop_length,
                win_length=n_fft, window=torch.hann_window(n_fft, device=pred.device),
                return_complex=True
            )
            target_stft = torch.stft(
                target, n_fft=n_fft, hop_length=hop_length,
                win_length=n_fft, window=torch.hann_window(n_fft, device=target.device),
                return_complex=True
            )
            
            # Get magnitude spectrograms
            pred_mag = torch.abs(pred_stft)
            target_mag = torch.abs(target_stft)
            
            # Apply log if requested
            if self.log_magnitude:
                pred_mag = torch.log(pred_mag + 1e-8)
                target_mag = torch.log(target_mag + 1e-8)
            
            # Compute loss
            scale_loss = self.loss_fn(pred_mag, target_mag)
            total_loss += scale_loss
        
        return total_loss / len(self.scales)


class CompositeLoss(nn.Module):
    """
    Composite loss combining multiple loss functions.
    """
    
    def __init__(
        self,
        waveform_weight: float = 1.0,
        spectrogram_weight: float = 0.5,
        perceptual_weight: float = 0.1,
        multi_scale_weight: float = 0.3,
        waveform_loss_type: str = "l1",
        spectrogram_loss_type: str = "l1",
        perceptual_loss_type: str = "l2",
        multi_scale_loss_type: str = "l1",
        n_fft: int = 1024,
        hop_length: int = 256
    ):
        super().__init__()
        
        self.waveform_weight = waveform_weight
        self.spectrogram_weight = spectrogram_weight
        self.perceptual_weight = perceptual_weight
        self.multi_scale_weight = multi_scale_weight
        
        # Initialize loss functions
        self.waveform_loss = WaveformLoss(
            loss_type=waveform_loss_type,
            reduction="mean"
        )
        
        self.spectrogram_loss = SpectrogramLoss(
            n_fft=n_fft,
            hop_length=hop_length,
            loss_type=spectrogram_loss_type,
            log_magnitude=True
        )
        
        self.perceptual_loss = PerceptualLoss(
            feature_extractor="mel_spectrogram",
            loss_type=perceptual_loss_type
        )
        
        self.multi_scale_loss = MultiScaleSpectrogramLoss(
            scales=[(1024, 256), (512, 128), (256, 64)],
            loss_type=multi_scale_loss_type,
            log_magnitude=True
        )
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        return_components: bool = False
    ) -> torch.Tensor:
        """
        Compute composite loss.
        
        Args:
            pred: Predicted audio waveform (B, T)
            target: Target audio waveform (B, T)
            return_components: Whether to return individual loss components
        
        Returns:
            Composite loss scalar or dict of losses
        """
        # Compute individual losses
        waveform_loss = self.waveform_loss(pred, target)
        spectrogram_loss = self.spectrogram_loss(pred, target)
        perceptual_loss = self.perceptual_loss(pred, target)
        multi_scale_loss = self.multi_scale_loss(pred, target)
        
        # Compute weighted composite loss
        total_loss = (
            self.waveform_weight * waveform_loss +
            self.spectrogram_weight * spectrogram_loss +
            self.perceptual_weight * perceptual_loss +
            self.multi_scale_weight * multi_scale_loss
        )
        
        if return_components:
            return {
                'total_loss': total_loss,
                'waveform_loss': waveform_loss,
                'spectrogram_loss': spectrogram_loss,
                'perceptual_loss': perceptual_loss,
                'multi_scale_loss': multi_scale_loss
            }
        
        return total_loss


class PhysicsLoss(nn.Module):
    """
    Physics-informed loss for wave equation constraints.
    Placeholder for future PINN integration.
    """
    
    def __init__(self, wave_speed: float = 343.0):
        super().__init__()
        self.wave_speed = wave_speed
    
    def forward(
        self,
        predicted_field: torch.Tensor,
        spatial_points: torch.Tensor,
        time_points: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute physics loss based on wave equation.
        
        Args:
            predicted_field: Predicted acoustic field (B, N, T)
            spatial_points: Spatial coordinates (B, N, 3)
            time_points: Time coordinates (B, T)
        
        Returns:
            Physics loss scalar
        """
        # Placeholder implementation
        # This will be implemented when PINN is added
        return torch.tensor(0.0, device=predicted_field.device)
