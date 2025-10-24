"""
Experiment manager for MNAF training.
Handles logging, checkpointing, and configuration management.
"""

import os
import yaml
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import shutil


class ExperimentManager:
    """
    Comprehensive experiment management for MNAF training.
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        experiment_name: Optional[str] = None,
        base_dir: str = "experiments"
    ):
        """
        Initialize experiment manager.
        
        Args:
            config: Training configuration dictionary
            experiment_name: Name for the experiment (auto-generated if None)
            base_dir: Base directory for experiments
        """
        self.config = config
        self.base_dir = Path(base_dir)
        
        # Generate experiment name if not provided
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = config.get('experiment', {}).get('name', 'mnaf')
            self.experiment_name = f"{model_name}_{timestamp}"
        else:
            self.experiment_name = experiment_name
        
        # Create experiment directory structure
        self.experiment_dir = self.base_dir / self.experiment_name
        self._create_directory_structure()
        
        # Initialize logging
        self.writer = SummaryWriter(self.log_dir)
        
        # Save initial configuration
        self._save_config()
        self._save_git_info()
        
        print(f"Experiment: {self.experiment_name}")
        print(f"Directory: {self.experiment_dir}")
    
    def _create_directory_structure(self):
        """Create experiment directory structure."""
        self.checkpoint_dir = self.experiment_dir / "checkpoints"
        self.log_dir = self.experiment_dir / "logs"
        self.config_dir = self.experiment_dir / "configs"
        self.results_dir = self.experiment_dir / "results"
        self.visualizations_dir = self.experiment_dir / "visualizations"
        
        # Create directories
        for directory in [
            self.checkpoint_dir, self.log_dir, self.config_dir,
            self.results_dir, self.visualizations_dir
        ]:
            directory.mkdir(parents=True, exist_ok=True)
    
    def _save_config(self):
        """Save experiment configuration."""
        config_path = self.config_dir / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, indent=2)
        
        # Also save as JSON for easy loading
        json_path = self.config_dir / "config.json"
        with open(json_path, 'w') as f:
            json.dump(self.config, f, indent=2)
    
    def _save_git_info(self):
        """Save git information if available."""
        try:
            import subprocess
            
            # Get git commit hash
            commit_hash = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], 
                stderr=subprocess.DEVNULL
            ).decode('utf-8').strip()
            
            # Get git status
            git_status = subprocess.check_output(
                ['git', 'status', '--porcelain'],
                stderr=subprocess.DEVNULL
            ).decode('utf-8')
            
            git_info = {
                'commit_hash': commit_hash,
                'has_uncommitted_changes': len(git_status.strip()) > 0,
                'timestamp': datetime.now().isoformat()
            }
            
            git_info_path = self.config_dir / "git_info.json"
            with open(git_info_path, 'w') as f:
                json.dump(git_info, f, indent=2)
                
        except (subprocess.CalledProcessError, FileNotFoundError):
            # Git not available or not a git repository
            pass
    
    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        epoch: int,
        loss: float,
        metrics: Optional[Dict[str, float]] = None,
        is_best: bool = False,
        additional_info: Optional[Dict[str, Any]] = None
    ):
        """
        Save model checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            loss: Current loss value
            metrics: Optional metrics dictionary
            is_best: Whether this is the best model so far
            additional_info: Additional information to save
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'config': self.config,
            'timestamp': datetime.now().isoformat()
        }
        
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        if additional_info is not None:
            checkpoint['additional_info'] = additional_info
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / "latest.pth"
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            print(f"New best model saved at epoch {epoch}")
    
    def load_checkpoint(
        self,
        model: nn.Module,
        optimizer: Optional[optim.Optimizer] = None,
        checkpoint_path: Optional[str] = None,
        load_best: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        Load model checkpoint.
        
        Args:
            model: Model to load state into
            optimizer: Optional optimizer to load state into
            checkpoint_path: Specific checkpoint path to load
            load_best: Whether to load the best model
        
        Returns:
            Checkpoint dictionary or None if not found
        """
        if checkpoint_path is not None:
            path = Path(checkpoint_path)
        elif load_best:
            path = self.checkpoint_dir / "best_model.pth"
        else:
            path = self.checkpoint_dir / "latest.pth"
        
        if not path.exists():
            print(f"No checkpoint found at {path}")
            return None
        
        print(f"Loading checkpoint from {path}")
        checkpoint = torch.load(path, map_location='cpu')
        
        # Load model state
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state if provided
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return checkpoint
    
    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ""):
        """Log metrics to TensorBoard."""
        for key, value in metrics.items():
            self.writer.add_scalar(f"{prefix}/{key}", value, step)
    
    def log_image(self, tag: str, image: torch.Tensor, step: int):
        """Log image to TensorBoard."""
        self.writer.add_image(tag, image, step)
    
    def log_audio(self, tag: str, audio: torch.Tensor, step: int, sample_rate: int = 16000):
        """Log audio to TensorBoard."""
        self.writer.add_audio(tag, audio, step, sample_rate=sample_rate)
    
    def log_histogram(self, tag: str, values: torch.Tensor, step: int):
        """Log histogram to TensorBoard."""
        self.writer.add_histogram(tag, values, step)
    
    def log_model_graph(self, model: nn.Module, input_sample: torch.Tensor):
        """Log model graph to TensorBoard."""
        self.writer.add_graph(model, input_sample)
    
    def save_results(self, results: Dict[str, Any], filename: str = "results.json"):
        """Save results to JSON file."""
        results_path = self.results_dir / filename
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    def save_model_summary(self, model: nn.Module):
        """Save model summary information."""
        summary = {
            'total_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'model_size_mb': sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
        }
        
        # Get model architecture info
        if hasattr(model, 'get_model_size'):
            summary.update(model.get_model_size())
        
        summary_path = self.results_dir / "model_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        return summary
    
    def create_backup(self, backup_name: Optional[str] = None):
        """Create backup of experiment directory."""
        if backup_name is None:
            backup_name = f"{self.experiment_name}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        backup_path = self.base_dir / backup_name
        shutil.copytree(self.experiment_dir, backup_path)
        
        print(f"Experiment backed up to: {backup_path}")
        return backup_path
    
    def cleanup_old_checkpoints(self, keep_last: int = 5):
        """Clean up old checkpoints, keeping only the most recent ones."""
        checkpoint_files = list(self.checkpoint_dir.glob("checkpoint_epoch_*.pth"))
        checkpoint_files.sort(key=lambda x: int(x.stem.split('_')[-1]))
        
        # Remove old checkpoints
        for old_checkpoint in checkpoint_files[:-keep_last]:
            old_checkpoint.unlink()
            print(f"Removed old checkpoint: {old_checkpoint}")
    
    def get_experiment_info(self) -> Dict[str, Any]:
        """Get experiment information."""
        return {
            'experiment_name': self.experiment_name,
            'experiment_dir': str(self.experiment_dir),
            'config': self.config,
            'created_at': datetime.now().isoformat()
        }
    
    def close(self):
        """Close TensorBoard writer and clean up."""
        self.writer.close()
        print(f"Experiment {self.experiment_name} closed")


class ExperimentTracker:
    """
    Simple experiment tracking for monitoring multiple experiments.
    """
    
    def __init__(self, base_dir: str = "experiments"):
        self.base_dir = Path(base_dir)
        self.tracker_file = self.base_dir / "experiment_tracker.json"
        
        # Load existing tracker
        if self.tracker_file.exists():
            with open(self.tracker_file, 'r') as f:
                self.experiments = json.load(f)
        else:
            self.experiments = {}
    
    def register_experiment(self, experiment_name: str, config: Dict[str, Any]):
        """Register a new experiment."""
        self.experiments[experiment_name] = {
            'config': config,
            'created_at': datetime.now().isoformat(),
            'status': 'running'
        }
        self._save_tracker()
    
    def update_experiment_status(self, experiment_name: str, status: str):
        """Update experiment status."""
        if experiment_name in self.experiments:
            self.experiments[experiment_name]['status'] = status
            self.experiments[experiment_name]['updated_at'] = datetime.now().isoformat()
            self._save_tracker()
    
    def get_experiment_list(self) -> Dict[str, Any]:
        """Get list of all experiments."""
        return self.experiments
    
    def _save_tracker(self):
        """Save tracker to file."""
        with open(self.tracker_file, 'w') as f:
            json.dump(self.experiments, f, indent=2)
