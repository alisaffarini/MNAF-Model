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
        """Load dataset metadata from SoundSpaces format (pickle files)."""
        metadata_path = self.data_root / "metadata"
        
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata directory not found: {metadata_path}")
        
        metadata = {}
        
        # Load scene metadata from mp3d directory (SoundSpaces format)
        mp3d_path = metadata_path / "mp3d"
        if mp3d_path.exists():
            for scene_dir in mp3d_path.iterdir():
                if scene_dir.is_dir():
                    scene_name = scene_dir.name
                    graph_file = scene_dir / "graph.pkl"
                    if graph_file.exists():
                        try:
                            import pickle
                            with open(graph_file, 'rb') as f:
                                graph_data = pickle.load(f)
                                metadata[scene_name] = {
                                    'graph': graph_data,
                                    'scene_name': scene_name,
                                    'dataset': 'mp3d'
                                }
                        except Exception as e:
                            print(f"Warning: Could not load {graph_file}: {e}")
        
        # Also check replica directory if it exists
        replica_path = metadata_path / "replica"
        if replica_path.exists():
            for scene_dir in replica_path.iterdir():
                if scene_dir.is_dir():
                    scene_name = scene_dir.name
                    graph_file = scene_dir / "graph.pkl"
                    if graph_file.exists():
                        try:
                            import pickle
                            with open(graph_file, 'rb') as f:
                                graph_data = pickle.load(f)
                                metadata[scene_name] = {
                                    'graph': graph_data,
                                    'scene_name': scene_name,
                                    'dataset': 'replica'
                                }
                        except Exception as e:
                            print(f"Warning: Could not load {graph_file}: {e}")
        
        return metadata
    
    def _create_samples(self) -> List[Dict[str, Any]]:
        """Create list of data samples from SoundSpaces metadata."""
        samples = []
        
        for scene_name, scene_data in self.metadata.items():
            graph = scene_data.get('graph')
            dataset = scene_data.get('dataset', 'mp3d')
            
            if graph is None:
                continue
                
            # Extract nodes from NetworkX graph
            node_list = list(graph.nodes())
            
            # Create a limited number of samples for testing
            # Use only first 3 nodes as sources and first 10 nodes as receivers
            source_nodes = node_list[:3]  # Only 3 sources
            receiver_nodes = node_list[:10]  # Only 10 receivers
            
            for source_node_id in source_nodes:
                for receiver_node_id in receiver_nodes:
                    if source_node_id != receiver_node_id:  # Don't use same node as source and receiver
                        # Get node positions from graph
                        source_point = graph.nodes[source_node_id].get('point', (0, 0, 0))
                        receiver_point = graph.nodes[receiver_node_id].get('point', (0, 0, 0))
                        
                        # Convert numpy arrays to lists if needed
                        if hasattr(source_point, 'tolist'):
                            source_point = source_point.tolist()
                        if hasattr(receiver_point, 'tolist'):
                            receiver_point = receiver_point.tolist()
                        
                        sample = {
                            'scene': scene_name,
                            'dataset': dataset,
                            'receiver_id': receiver_node_id,
                            'source_id': source_node_id,
                            'receiver_pose': receiver_point,
                            'source_pose': source_point,
                            'rir_path': self._get_rir_path(scene_name, receiver_node_id, source_node_id, dataset),
                            'image_path': self._get_image_path(scene_name, receiver_node_id, dataset),
                            'source_audio_path': self._get_source_audio_path(source_node_id)
                        }
                        samples.append(sample)
        
        # Split samples based on split type
        random.shuffle(samples)
        total_samples = len(samples)
        
        if self.split == "train":
            samples = samples[:int(0.8 * total_samples)]
        elif self.split == "val":
            samples = samples[int(0.8 * total_samples):int(0.9 * total_samples)]
        else:  # test
            samples = samples[int(0.9 * total_samples):]
        
        return samples
    
    def _get_rir_path(self, scene: str, receiver_id: int, source_id: int, dataset: str = 'mp3d') -> str:
        """Get path to RIR file."""
        rir_path = self.data_root / "binaural_rirs" / dataset / scene / "0" / f"{receiver_id}_{source_id}.wav"
        return str(rir_path)
    
    def _get_image_path(self, scene: str, receiver_id: int, dataset: str = 'mp3d') -> str:
        """Get path to RGB image."""
        # For now, return a placeholder path since we don't have actual images
        # In a real implementation, you'd load actual RGB images
        image_path = self.data_root / "images" / dataset / scene / f"{receiver_id}.jpg"
        return str(image_path)
    
    def _get_source_audio_path(self, source_id: int) -> str:
        """Get path to source audio file."""
        # Use a predefined list of common sound files to avoid slow directory scanning
        common_sounds = [
            "telephone.wav",
            "beeps.wav", 
            "bell.wav",
            "alarm.wav",
            "fan.wav",
            "engine_1.wav",
            "helicopter.wav",
            "birds1.wav",
            "water_waves_1.wav",
            "machinery.wav"
        ]
        
        sounds_dir = self.data_root / "sounds" / "1s_all"
        if sounds_dir.exists():
            # Use modulo to cycle through the predefined sounds
            sound_name = common_sounds[source_id % len(common_sounds)]
            sound_file = sounds_dir / sound_name
            if sound_file.exists():
                return str(sound_file)
        
        # Fallback to telephone.wav
        return str(self.data_root / "sounds" / "1s_all" / "telephone.wav")
    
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
        listener_pose = self._extract_pose(sample['receiver_pose'], is_listener=True)
        speaker_pose = self._extract_pose(sample['source_pose'], is_listener=False)
        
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
        
        # CRITICAL FIX: Normalize to prevent scale mismatch
        # Convolution can amplify signal massively (30x+), but model expects [-1, 1] range
        max_val = np.abs(convolved).max()
        if max_val > 0:
            convolved = convolved / max_val
        
        return torch.from_numpy(convolved.astype(np.float32))
    
    def _extract_pose(self, pose_data, is_listener: bool = False) -> torch.Tensor:
        """Extract pose vector from pose data."""
        # Handle different pose formats
        if isinstance(pose_data, (tuple, list)):
            # Simple position tuple: (x, y, z)
            pose = list(pose_data[:3])  # Ensure only 3 elements
            # Pad listener pose with zero orientation
            if is_listener and len(pose) == 3:
                pose.extend([0.0, 0.0, 0.0])  # Add [roll, pitch, yaw] = [0, 0, 0]
        elif isinstance(pose_data, dict):
            # Dictionary format: {position: {x, y, z}, orientation: {roll, pitch, yaw}}
            pose = [
                pose_data.get('position', {}).get('x', 0.0),
                pose_data.get('position', {}).get('y', 0.0),
                pose_data.get('position', {}).get('z', 0.0),
            ]
            if is_listener:
                pose.extend([
                    pose_data.get('orientation', {}).get('roll', 0.0),
                    pose_data.get('orientation', {}).get('pitch', 0.0),
                    pose_data.get('orientation', {}).get('yaw', 0.0)
                ])
        else:
            # Fallback
            pose = [0.0, 0.0, 0.0]
            if is_listener:
                pose.extend([0.0, 0.0, 0.0])
        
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
