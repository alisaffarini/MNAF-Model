"""
Training script for MNAF model.
Implements GPU-enabled training with experiment management and logging.
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import argparse
from pathlib import Path
import json
from datetime import datetime

# Add repo root to path
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

# Import MNAF components
from models import MNAFModel, MNAFWithPhysicsHooks
from data.soundspaces_dataset import SoundSpacesDataset, create_dataloader
from utils.losses import CompositeLoss
from utils.metrics import MetricsCalculator


class ExperimentManager:
    """
    Manages experiment logging, checkpointing, and configuration.
    """
    
    def __init__(self, config: dict, experiment_name: str = None):
        self.config = config
        self.experiment_name = experiment_name or f"mnaf_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Create experiment directory
        self.experiment_dir = Path("experiments") / self.experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.checkpoint_dir = self.experiment_dir / "checkpoints"
        self.log_dir = self.experiment_dir / "logs"
        self.config_dir = self.experiment_dir / "configs"
        
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)
        self.config_dir.mkdir(exist_ok=True)
        
        # Save configuration
        self._save_config()
        
        # Initialize TensorBoard writer
        self.writer = SummaryWriter(self.log_dir)
        
        print(f"Experiment: {self.experiment_name}")
        print(f"Experiment directory: {self.experiment_dir}")
    
    def _save_config(self):
        """Save experiment configuration."""
        config_path = self.config_dir / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
    
    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        epoch: int,
        loss: float,
        metrics: dict = None
    ):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'config': self.config
        }
        
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / "latest.pth"
        torch.save(checkpoint, latest_path)
    
    def load_checkpoint(self, model: nn.Module, optimizer: optim.Optimizer = None, epoch: int = None):
        """Load model checkpoint."""
        if epoch is not None:
            checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        else:
            checkpoint_path = self.checkpoint_dir / "latest.pth"
        
        if not checkpoint_path.exists():
            print(f"No checkpoint found at {checkpoint_path}")
            return None
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return checkpoint
    
    def log_metrics(self, metrics: dict, step: int, prefix: str = ""):
        """Log metrics to TensorBoard."""
        for key, value in metrics.items():
            self.writer.add_scalar(f"{prefix}/{key}", value, step)
    
    def close(self):
        """Close TensorBoard writer."""
        self.writer.close()


class MNAFTrainer:
    """
    Main trainer class for MNAF model.
    """
    
    def __init__(self, config_path: str):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize experiment manager
        self.exp_manager = ExperimentManager(
            self.config,
            self.config.get('experiment', {}).get('name', None)
        )
        
        # Set device
        self.device = torch.device(self.config['hardware']['device'] if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize model
        self.model = self._create_model()
        self.model.to(self.device)
        
        # Initialize optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # Initialize loss function
        self.criterion = self._create_loss_function()
        
        # Initialize metrics calculator
        self.metrics_calculator = MetricsCalculator(
            sample_rate=self.config['training']['sample_rate']
        )
        
        # Initialize data loaders
        self.train_loader, self.val_loader = self._create_data_loaders()
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        
        print(f"Model parameters: {self._count_parameters()}")
    
    def _create_model(self) -> nn.Module:
        """Create MNAF model."""
        # Pass full config to model (it expects config['model'] internally)
        if self.config.get('experiment', {}).get('use_physics_hooks', False):
            model = MNAFWithPhysicsHooks(self.config)
        else:
            model = MNAFModel(self.config)
        
        return model
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer."""
        optimizer_config = self.config['training']
        
        # Convert to float in case YAML loads as string
        lr = float(optimizer_config['learning_rate'])
        wd = float(optimizer_config.get('weight_decay', 0))
        
        if optimizer_config['optimizer'].lower() == 'adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=wd
            )
        elif optimizer_config['optimizer'].lower() == 'adamw':
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=wd
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_config['optimizer']}")
        
        return optimizer
    
    def _create_scheduler(self) -> optim.lr_scheduler._LRScheduler:
        """Create learning rate scheduler."""
        scheduler_config = self.config['training']
        
        if scheduler_config['scheduler'].lower() == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=scheduler_config['num_epochs']
            )
        elif scheduler_config['scheduler'].lower() == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config.get('step_size', 30),
                gamma=scheduler_config.get('gamma', 0.1)
            )
        else:
            scheduler = optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)
        
        return scheduler
    
    def _create_loss_function(self) -> nn.Module:
        """Create loss function."""
        loss_config = self.config['training']['loss_weights']
        
        criterion = CompositeLoss(
            waveform_weight=loss_config['waveform'],
            spectrogram_weight=loss_config['spectrogram'],
            perceptual_weight=loss_config['perceptual'],
            multi_scale_weight=loss_config.get('multi_scale', 0.3),
            n_fft=self.config['training']['n_fft'],
            hop_length=self.config['training']['hop_length']
        )
        
        return criterion
    
    def _create_data_loaders(self) -> tuple:
        """Create training and validation data loaders."""
        data_config = self.config['data']
        
        # Create datasets
        train_dataset = SoundSpacesDataset(
            data_root=data_config['dataset_path'],
            split='train',
            sample_rate=self.config['training']['sample_rate'],
            audio_length=self.config['training']['audio_length'],
            augmentation=data_config['augmentation'].get('enabled', True)
        )
        
        val_dataset = SoundSpacesDataset(
            data_root=data_config['dataset_path'],
            split='val',
            sample_rate=self.config['training']['sample_rate'],
            audio_length=self.config['training']['audio_length'],
            augmentation=False
        )
        
        # Create data loaders
        train_loader = create_dataloader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=data_config['num_workers'],
            pin_memory=data_config['pin_memory']
        )
        
        val_loader = create_dataloader(
            val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=data_config['num_workers'],
            pin_memory=data_config['pin_memory']
        )
        
        return train_loader, val_loader
    
    def _count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def train_epoch(self) -> dict:
        """Train for one epoch."""
        self.model.train()
        
        epoch_loss = 0.0
        epoch_metrics = {}
        
        # Zero gradients at start
        self.optimizer.zero_grad()
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        # Gradient accumulation
        accumulation_steps = self.config['hardware'].get('gradient_accumulation_steps', 1)
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            source_audio, visual_image, listener_pose, speaker_pose, target_audio = batch
            
            source_audio = source_audio.to(self.device)
            visual_image = visual_image.to(self.device)
            listener_pose = listener_pose.to(self.device)
            speaker_pose = speaker_pose.to(self.device)
            target_audio = target_audio.to(self.device)
            
            # Forward pass
            predicted_audio = self.model(
                visual_image=visual_image,
                source_audio=source_audio,
                listener_pose=listener_pose,
                speaker_pose=speaker_pose
            )
            
            # Compute loss (scale by accumulation steps)
            loss_dict = self.criterion(predicted_audio, target_audio, return_components=True)
            loss = loss_dict['total_loss'] / accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Update weights every accumulation_steps
            if (batch_idx + 1) % accumulation_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()
                
                # Clear CUDA cache periodically
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # Update metrics
            epoch_loss += loss.item() * accumulation_steps  # Unscale for logging
            
            # Log batch metrics
            if batch_idx % self.config['logging']['log_interval'] == 0:
                batch_metrics = self.metrics_calculator.compute_all_metrics(predicted_audio, target_audio)
                avg_metrics = self.metrics_calculator.compute_average_metrics(batch_metrics)
                
                # Log to TensorBoard
                step = self.current_epoch * len(self.train_loader) + batch_idx
                self.exp_manager.log_metrics(avg_metrics, step, "train")
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'sdr': f"{avg_metrics['sdr']:.2f}"
                })
        
        # Compute epoch averages
        epoch_loss /= len(self.train_loader)
        
        return {
            'loss': epoch_loss,
            'lr': self.optimizer.param_groups[0]['lr']
        }
    
    def validate_epoch(self) -> dict:
        """Validate for one epoch."""
        self.model.eval()
        
        epoch_loss = 0.0
        epoch_metrics = {}
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move data to device
                source_audio, visual_image, listener_pose, speaker_pose, target_audio = batch
                
                source_audio = source_audio.to(self.device)
                visual_image = visual_image.to(self.device)
                listener_pose = listener_pose.to(self.device)
                speaker_pose = speaker_pose.to(self.device)
                target_audio = target_audio.to(self.device)
                
                # Forward pass
                predicted_audio = self.model(
                    visual_image=visual_image,
                    source_audio=source_audio,
                    listener_pose=listener_pose,
                    speaker_pose=speaker_pose
                )
                
                # Compute loss
                loss_dict = self.criterion(predicted_audio, target_audio, return_components=True)
                loss = loss_dict['total_loss']
                
                # Compute metrics
                batch_metrics = self.metrics_calculator.compute_all_metrics(predicted_audio, target_audio)
                avg_metrics = self.metrics_calculator.compute_average_metrics(batch_metrics)
                
                epoch_loss += loss.item()
                
                # Accumulate metrics
                for key, value in avg_metrics.items():
                    if key not in epoch_metrics:
                        epoch_metrics[key] = []
                    epoch_metrics[key].append(value)
                
                # Clear cache periodically
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # Compute epoch averages
        epoch_loss /= len(self.val_loader)
        for key in epoch_metrics:
            # Filter out non-finite values (inf, -inf, nan) before averaging
            values = np.array(epoch_metrics[key])
            finite_values = values[np.isfinite(values)]
            if len(finite_values) > 0:
                epoch_metrics[key] = np.mean(finite_values)
            else:
                # If all values are non-finite, use a default
                epoch_metrics[key] = -100.0 if 'sdr' in key.lower() else 0.0
        
        return {
            'loss': epoch_loss,
            **epoch_metrics
        }
    
    def train(self):
        """Main training loop."""
        num_epochs = self.config['training']['num_epochs']
        
        print(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Training
            train_metrics = self.train_epoch()
            
            # Validation
            val_metrics = self.validate_epoch()
            
            # Update learning rate
            self.scheduler.step()
            
            # Log epoch metrics
            epoch_step = epoch
            self.exp_manager.log_metrics(train_metrics, epoch_step, "train")
            self.exp_manager.log_metrics(val_metrics, epoch_step, "val")
            
            # Print epoch summary
            print(f"Epoch {epoch}:")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  Val SDR: {val_metrics['sdr']:.2f}")
            
            # Save checkpoint
            if epoch % self.config['logging']['save_interval'] == 0:
                self.exp_manager.save_checkpoint(
                    self.model, self.optimizer, epoch, val_metrics['loss'], val_metrics
                )
            
            # Save best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.exp_manager.save_checkpoint(
                    self.model, self.optimizer, epoch, val_metrics['loss'], val_metrics
                )
                print(f"  New best model saved! Val Loss: {val_metrics['loss']:.4f}")
        
        print("Training completed!")
        self.exp_manager.close()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train MNAF model")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                       help="Path to configuration file")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = MNAFTrainer(args.config)
    
    # Resume from checkpoint if specified
    if args.resume:
        checkpoint = trainer.exp_manager.load_checkpoint(trainer.model, trainer.optimizer)
        if checkpoint:
            trainer.current_epoch = checkpoint['epoch']
            print(f"Resumed from epoch {trainer.current_epoch}")
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
