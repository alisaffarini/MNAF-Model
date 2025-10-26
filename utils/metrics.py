"""
Evaluation metrics for MNAF model.
Implements audio quality metrics like SDR, SIR, SAR, and perceptual metrics.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional
import librosa


class AudioMetrics:
    """
    Collection of audio quality metrics.
    """
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
    
    def signal_to_distortion_ratio(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute Signal-to-Distortion Ratio (SDR).
        
        Args:
            pred: Predicted audio (B, T)
            target: Target audio (B, T)
        
        Returns:
            SDR values (B,)
        """
        # Convert to numpy for computation
        pred_np = pred.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        
        sdr_values = []
        for i in range(pred_np.shape[0]):
            sdr = self._compute_sdr(pred_np[i], target_np[i])
            sdr_values.append(sdr)
        
        return torch.tensor(sdr_values, device=pred.device)
    
    def _compute_sdr(self, pred: np.ndarray, target: np.ndarray) -> float:
        """Compute SDR for single audio sample."""
        # Ensure same length
        min_len = min(len(pred), len(target))
        pred = pred[:min_len]
        target = target[:min_len]
        
        # Compute SDR
        signal_power = np.sum(target ** 2)
        noise_power = np.sum((pred - target) ** 2)
        
        # Handle edge cases to prevent -inf
        epsilon = 1e-10
        
        if signal_power < epsilon:
            # Target is essentially silence - return very negative SDR
            return -100.0
        
        if noise_power < epsilon:
            # Perfect prediction
            return 100.0
        
        sdr = 10 * np.log10(signal_power / noise_power)
        
        # Clamp to reasonable range to prevent numerical issues
        sdr = np.clip(sdr, -100.0, 100.0)
        
        return sdr
    
    def signal_to_interference_ratio(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute Signal-to-Interference Ratio (SIR).
        Simplified implementation.
        """
        # For now, use SDR as approximation
        return self.signal_to_distortion_ratio(pred, target)
    
    def signal_to_artifacts_ratio(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute Signal-to-Artifacts Ratio (SAR).
        Simplified implementation.
        """
        # For now, use SDR as approximation
        return self.signal_to_distortion_ratio(pred, target)
    
    def spectral_distance(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute spectral distance between predicted and target audio.
        """
        # Compute magnitude spectrograms
        pred_stft = torch.stft(pred, n_fft=1024, hop_length=256, return_complex=True)
        target_stft = torch.stft(target, n_fft=1024, hop_length=256, return_complex=True)
        
        pred_mag = torch.abs(pred_stft)
        target_mag = torch.abs(target_stft)
        
        # Compute L2 distance
        spectral_dist = F.mse_loss(pred_mag, target_mag, reduction='none')
        spectral_dist = torch.mean(spectral_dist, dim=(1, 2))  # Average over frequency and time
        
        return spectral_dist
    
    def perceptual_evaluation_speech_quality(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Simplified PESQ-like metric using spectral features.
        """
        # Compute mel spectrograms
        pred_mel = self._compute_mel_spectrogram(pred)
        target_mel = self._compute_mel_spectrogram(target)
        
        # Compute perceptual distance
        perceptual_dist = F.mse_loss(pred_mel, target_mel, reduction='none')
        perceptual_dist = torch.mean(perceptual_dist, dim=(1, 2))
        
        return perceptual_dist
    
    def _compute_mel_spectrogram(self, audio: torch.Tensor) -> torch.Tensor:
        """Compute mel spectrogram."""
        # Use librosa-style mel spectrogram
        stft = torch.stft(audio, n_fft=1024, hop_length=256, return_complex=True)
        magnitude = torch.abs(stft)
        
        # Simple mel filter approximation
        mel_spectrogram = torch.log(magnitude + 1e-8)
        
        return mel_spectrogram


class MetricsCalculator:
    """
    Comprehensive metrics calculator for MNAF evaluation.
    """
    
    def __init__(self, sample_rate: int = 16000):
        self.audio_metrics = AudioMetrics(sample_rate)
    
    def compute_all_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all available metrics.
        
        Args:
            pred: Predicted audio (B, T)
            target: Target audio (B, T)
        
        Returns:
            Dictionary of metric values
        """
        metrics = {}
        
        # Audio quality metrics
        metrics['sdr'] = self.audio_metrics.signal_to_distortion_ratio(pred, target)
        metrics['sir'] = self.audio_metrics.signal_to_interference_ratio(pred, target)
        metrics['sar'] = self.audio_metrics.signal_to_artifacts_ratio(pred, target)
        metrics['spectral_distance'] = self.audio_metrics.spectral_distance(pred, target)
        metrics['perceptual_distance'] = self.audio_metrics.perceptual_evaluation_speech_quality(pred, target)
        
        # Statistical metrics
        metrics['mse'] = F.mse_loss(pred, target, reduction='none').mean(dim=1)
        metrics['mae'] = F.l1_loss(pred, target, reduction='none').mean(dim=1)
        
        return metrics
    
    def compute_average_metrics(self, metrics: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Compute average metrics across batch."""
        avg_metrics = {}
        
        for key, values in metrics.items():
            avg_metrics[key] = torch.mean(values).item()
        
        return avg_metrics
    
    def format_metrics(self, metrics: Dict[str, float], precision: int = 4) -> str:
        """Format metrics for logging."""
        formatted = []
        
        for key, value in metrics.items():
            formatted.append(f"{key}: {value:.{precision}f}")
        
        return " | ".join(formatted)
