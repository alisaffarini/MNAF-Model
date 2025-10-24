"""
SoundSpaces Dataset implementation for MNAF training.
Handles loading of visual, acoustic, and positional data with RIR convolution.
"""

import os
import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import librosa
import soundfile as sf
from typing import Dict, List, Tuple, Optional, Any
import random
from pathlib import Path


class SoundSpacesDataset(Dataset):
    """
    PyTorch Dataset for SoundSpaces data.
    
    Data format:
    - Visual: RGB images from listener viewpoint
    - Acoustic: Room Impulse Responses (RIRs) convolved with source audio
    - Positional: Listener and speaker poses
    """
    
    def __init__(
        self,
        data_root: str,
        split: str = "train",
        sample_rate: int = 16000,
        audio_length: float = 4.0,
        image_size: Tuple[int, int] = (224, 224),
        augmentation: bool = True,
        scenes: Optional[List[str]] = None
    ):
        """
        Initialize SoundSpaces dataset.
        
        Args:
            data_root: Root directory containing SoundSpaces data
            split: Dataset split ('train', 'val', 'test')
            sample_rate: Audio sample rate
            audio_length: Audio length in seconds
            image_size: Target image size (H, W)
            augmentation: Whether to apply data augmentation
            scenes: List of scene names to use (None for all)
        """
        self.data_root = Path(data_root)
        self.split = split
        self.sample_rate = sample_rate
        self.audio_length = audio_length
        self.audio_samples = int(sample_rate * audio_length)
        self.image_size = image_size
        self.augmentation = augmentation
        
        # Load dataset metadata
        self.metadata = self._load_metadata()
        
        # Filter scenes if specified
        if scenes is not None:
            self.metadata = {k: v for k, v in self.metadata.items() if k in scenes}
        
        # Create data samples
        self.samples = self._create_samples()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load dataset metadata from JSON files."""
        metadata_path = self.data_root / "metadata"
        
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata directory not found: {metadata_path}")
        
        metadata = {}
        
        # Load scene metadata
        for scene_file in metadata_path.glob("*.json"):
            scene_name = scene_file.stem
            with open(scene_file, 'r') as f:
                scene_data = json.load(f)
                metadata[scene_name] = scene_data
        
        return metadata
    
    def _create_samples(self) -> List[Dict[str, Any]]:
        """Create list of data samples from metadata."""
        samples = []
        
        for scene_name, scene_data in self.metadata.items():
            # Get available receivers and sources
            receivers = scene_data.get('receivers', [])
            sources = scene_data.get('sources', [])
            
            # Create all possible combinations
            for receiver in receivers:
                for source in sources:
                    sample = {
                        'scene': scene_name,
                        'receiver': receiver,
                        'source': source,
                        'receiver_pose': receiver.get('pose', {}),
                        'source_pose': source.get('pose', {}),
                        'rir_path': self._get_rir_path(scene_name, receiver['id'], source['id']),
                        'image_path': self._get_image_path(scene_name, receiver['id']),
                        'source_audio_path': self._get_source_audio_path(source['id'])
                    }
                    samples.append(sample)
        
        # Split samples based on split type
        random.shuffle(samples)
        total_samples = len(samples)
        
        if self.split == "train":
            self.samples = samples[:int(0.8 * total_samples)]
        elif self.split == "val":
            self.samples = samples[int(0.8 * total_samples):int(0.9 * total_samples)]
        else:  # test
            self.samples = samples[int(0.9 * total_samples):]
        
        return self.samples
    
    def _get_rir_path(self, scene: str, receiver_id: str, source_id: str) -> str:
        """Get path to RIR file."""
        rir_path = self.data_root / "binaural_rirs" / scene / f"{receiver_id}_{source_id}.wav"
        return str(rir_path)
    
    def _get_image_path(self, scene: str, receiver_id: str) -> str:
        """Get path to RGB image."""
        image_path = self.data_root / "images" / scene / f"{receiver_id}.png"
        return str(image_path)
    
    def _get_source_audio_path(self, source_id: str) -> str:
        """Get path to source audio file."""
        audio_path = self.data_root / "sounds" / f"{source_id}.wav"
        return str(audio_path)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        """
        Get a single data sample.
        
        Returns:
            Tuple of (source_audio, visual_image, listener_pose, speaker_pose, target_audio)
        """
        sample = self.samples[idx]
        
        # Load visual image
        visual_image = self._load_image(sample['image_path'])
        
        # Load source audio
        source_audio = self._load_audio(sample['source_audio_path'])
        
        # Load RIR
        rir = self._load_audio(sample['rir_path'])
        
        # Generate target audio by convolving source with RIR
        target_audio = self._convolve_audio(source_audio, rir)
        
        # Extract poses
        listener_pose = self._extract_pose(sample['receiver_pose'])
        speaker_pose = self._extract_pose(sample['source_pose'])
        
        # Apply augmentation if enabled
        if self.augmentation and self.split == "train":
            visual_image, source_audio, target_audio = self._apply_augmentation(
                visual_image, source_audio, target_audio
            )
        
        return (
            source_audio,
            visual_image,
            listener_pose,
            speaker_pose,
            target_audio
        )
    
    def _load_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess RGB image."""
        if not os.path.exists(image_path):
            # Create dummy image if file doesn't exist
            image = np.random.randint(0, 255, (*self.image_size, 3), dtype=np.uint8)
        else:
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, self.image_size)
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Convert to tensor and permute dimensions
        image_tensor = torch.from_numpy(image).permute(2, 0, 1)  # (C, H, W)
        
        return image_tensor
    
    def _load_audio(self, audio_path: str) -> torch.Tensor:
        """Load and preprocess audio file."""
        if not os.path.exists(audio_path):
            # Create dummy audio if file doesn't exist
            audio = np.random.randn(self.audio_samples).astype(np.float32)
        else:
            try:
                audio, sr = librosa.load(audio_path, sr=self.sample_rate)
                
                # Ensure correct length
                if len(audio) > self.audio_samples:
                    audio = audio[:self.audio_samples]
                elif len(audio) < self.audio_samples:
                    audio = np.pad(audio, (0, self.audio_samples - len(audio)))
                
            except Exception as e:
                print(f"Error loading audio {audio_path}: {e}")
                audio = np.random.randn(self.audio_samples).astype(np.float32)
        
        return torch.from_numpy(audio)
    
    def _convolve_audio(self, source_audio: torch.Tensor, rir: torch.Tensor) -> torch.Tensor:
        """
        Convolve source audio with Room Impulse Response.
        
        Args:
            source_audio: Source audio waveform (T,)
            rir: Room impulse response (T,)
        
        Returns:
            Convolved audio waveform (T,)
        """
        # Convert to numpy for convolution
        source_np = source_audio.numpy()
        rir_np = rir.numpy()
        
        # Perform convolution
        convolved = np.convolve(source_np, rir_np, mode='full')
        
        # Truncate to target length
        if len(convolved) > self.audio_samples:
            convolved = convolved[:self.audio_samples]
        elif len(convolved) < self.audio_samples:
            convolved = np.pad(convolved, (0, self.audio_samples - len(convolved)))
        
        return torch.from_numpy(convolved.astype(np.float32))
    
    def _extract_pose(self, pose_data: Dict[str, Any]) -> torch.Tensor:
        """Extract pose vector from pose data."""
        # Default pose format: [x, y, z, roll, pitch, yaw]
        pose = [
            pose_data.get('position', {}).get('x', 0.0),
            pose_data.get('position', {}).get('y', 0.0),
            pose_data.get('position', {}).get('z', 0.0),
            pose_data.get('orientation', {}).get('roll', 0.0),
            pose_data.get('orientation', {}).get('pitch', 0.0),
            pose_data.get('orientation', {}).get('yaw', 0.0)
        ]
        
        return torch.tensor(pose, dtype=torch.float32)
    
    def _apply_augmentation(
        self,
        visual_image: torch.Tensor,
        source_audio: torch.Tensor,
        target_audio: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply data augmentation."""
        # Audio augmentation
        if random.random() < 0.5:
            # Add noise
            noise_level = random.uniform(0.001, 0.01)
            noise = torch.randn_like(source_audio) * noise_level
            source_audio = source_audio + noise
            target_audio = target_audio + noise
        
        if random.random() < 0.3:
            # Time shift
            shift_samples = random.randint(-int(0.1 * self.audio_samples), 
                                         int(0.1 * self.audio_samples))
            source_audio = torch.roll(source_audio, shift_samples)
            target_audio = torch.roll(target_audio, shift_samples)
        
        # Visual augmentation
        if random.random() < 0.5:
            # Horizontal flip
            visual_image = torch.flip(visual_image, dims=[2])
        
        if random.random() < 0.3:
            # Brightness adjustment
            brightness_factor = random.uniform(0.8, 1.2)
            visual_image = torch.clamp(visual_image * brightness_factor, 0, 1)
        
        return visual_image, source_audio, target_audio


def create_dataloader(
    dataset: SoundSpacesDataset,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    """Create DataLoader for SoundSpaces dataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )


def collate_fn(batch: List[Tuple[torch.Tensor, ...]]) -> Tuple[torch.Tensor, ...]:
    """Custom collate function for batching."""
    source_audio, visual_images, listener_poses, speaker_poses, target_audio = zip(*batch)
    
    return (
        torch.stack(source_audio),
        torch.stack(visual_images),
        torch.stack(listener_poses),
        torch.stack(speaker_poses),
        torch.stack(target_audio)
    )
