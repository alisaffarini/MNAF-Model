# Multimodal Neural Acoustic Fields (MNAF)

This repository implements the Multimodal Neural Acoustic Fields (MNAF) model for immersive mixed reality audio synthesis, as described in the paper "Multimodal Neural Acoustic Fields for Immersive Mixed Reality".

## Overview

MNAF is a neural network architecture that synthesizes realistic audio for novel viewpoints in 3D scenes by combining:
- **Visual information** from RGB images (encoded via ResNet18)
- **Acoustic information** from source audio signals
- **Spatial information** from listener and speaker poses

The model uses a Conformer-based architecture for visual-acoustic fusion and stacked convolutional layers with gating mechanisms for audio synthesis.

## Repository Structure

```
MNAF_Repo/
├── data/
│   ├── soundspaces_dataset.py      # PyTorch Dataset for SoundSpaces
│   ├── download_data.sh            # Script to download SoundSpaces data
├── models/
│   ├── __init__.py
│   ├── visual_encoder.py           # ResNet18 visual feature extraction
│   ├── conformer.py                # Visual-acoustic fusion (Conformer)
│   ├── acoustic_synthesis.py       # Audio synthesis with gating
│   ├── mnaf_model.py               # Main MNAF model orchestrator
├── configs/
│   ├── default.yaml                # Training configuration
├── utils/
│   ├── losses.py                   # Composite loss functions
│   ├── metrics.py                  # Audio quality metrics
│   ├── positional_encoding.py      # Pose encoding MLP
├── training/
│   ├── train.py                    # Main training script
│   ├── experiment_manager.py       # Experiment logging & checkpointing
├── README.md
├── requirements.txt
```

## Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd MNAF_Repo
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Download SoundSpaces dataset:**
```bash
cd data
chmod +x download_data.sh
./download_data.sh
```

## Quick Start

### Training

1. **Configure training parameters** in `configs/default.yaml`

2. **Start training:**
```bash
python training/train.py --config configs/default.yaml
```

3. **Monitor training** with TensorBoard:
```bash
tensorboard --logdir experiments/
```

### Configuration

Key configuration parameters in `configs/default.yaml`:

- **Model architecture**: Visual encoder, Conformer, and synthesis block parameters
- **Training settings**: Batch size, learning rate, number of epochs
- **Loss weights**: Waveform, spectrogram, and perceptual loss weights
- **Data settings**: Dataset path, augmentation parameters
- **Hardware**: GPU settings, mixed precision

## Model Architecture

### Components

1. **Visual Encoder** (`visual_encoder.py`)
   - ResNet18 backbone with pretrained weights
   - Frozen feature extraction
   - Outputs visual feature embeddings

2. **Pose Encoder** (`positional_encoding.py`)
   - MLP-based pose encoding
   - Input: Listener pose (6D) + Speaker pose (3D)
   - Output: Pose embedding vector

3. **Visual-Acoustic Conformer** (`conformer.py`)
   - Cross-modal attention between visual and audio features
   - Multi-head attention with Conformer blocks
   - Fuses visual and acoustic information

4. **Acoustic Synthesis Block** (`acoustic_synthesis.py`)
   - Stacked dilated convolutions
   - Gated activation mechanism
   - Pose-conditioned audio synthesis

### Data Flow

```
RGB Image → Visual Encoder → Visual Features
                                    ↓
Source Audio → Conformer ← Visual Features → Fused Features
                                    ↓
Listener/Speaker Poses → Pose Encoder → Pose Embedding → Acoustic Synthesis → Synthesized Audio
```

## Loss Functions

The model uses a composite loss combining:

- **Waveform Loss**: L1/L2 loss on raw audio samples
- **Spectrogram Loss**: L1 loss on log-magnitude spectrograms
- **Perceptual Loss**: L2 loss on mel spectrogram features
- **Multi-scale Loss**: Spectrogram loss at multiple time scales

## Dataset

The implementation uses the SoundSpaces dataset, which provides:
- Room Impulse Responses (RIRs) for acoustic simulation
- RGB images from listener viewpoints
- Source audio signals
- Listener and speaker pose information

### Data Format

Each training sample contains:
- `source_audio`: Original audio signal
- `visual_image`: RGB image from listener viewpoint
- `listener_pose`: 6D pose (position + orientation)
- `speaker_pose`: 3D position
- `target_audio`: RIR-convolved audio (ground truth)

## Training

### GPU Requirements

- **Minimum**: 4GB VRAM (as specified in requirements)
- **Recommended**: 8GB+ VRAM for larger batch sizes
- **Mixed Precision**: Enabled by default for memory efficiency

### Training Process

1. **Data Loading**: SoundSpaces dataset with augmentation
2. **Forward Pass**: Visual encoding → Conformer fusion → Audio synthesis
3. **Loss Computation**: Composite loss with multiple components
4. **Backward Pass**: Gradient computation and optimization
5. **Evaluation**: Audio quality metrics (SDR, spectral distance)

### Monitoring

- **TensorBoard**: Real-time loss and metric visualization
- **Checkpointing**: Automatic model saving and resuming
- **Experiment Management**: Organized logging and configuration tracking

## Evaluation Metrics

- **SDR**: Signal-to-Distortion Ratio
- **SIR**: Signal-to-Interference Ratio  
- **SAR**: Signal-to-Artifacts Ratio
- **Spectral Distance**: L2 distance in frequency domain
- **Perceptual Distance**: Mel spectrogram-based metric

## Future Extensions

### Physics-Informed Neural Networks (PINN)

The implementation includes hooks for future PINN integration:

- **Physics Loss**: Wave equation constraints
- **Spatial Field Prediction**: Acoustic field at multiple points
- **Physics Training**: Combined supervised + physics loss

### Model Variants

- **WaveNet-style Synthesis**: Alternative audio synthesis architecture
- **Separate Pose Encoders**: Individual encoders for listener/speaker
- **Spatial Visual Features**: Preserved spatial information for attention

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in `configs/default.yaml`
   - Enable gradient accumulation
   - Use mixed precision training

2. **Dataset Loading Errors**
   - Verify SoundSpaces dataset structure
   - Check file permissions
   - Use dummy data for testing

3. **Training Instability**
   - Adjust learning rate
   - Modify loss weights
   - Check data preprocessing

### Performance Optimization

- **Data Loading**: Increase `num_workers` for faster data loading
- **Model Architecture**: Adjust hidden dimensions based on GPU memory
- **Mixed Precision**: Enable for faster training and lower memory usage

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{mnaf2024,
  title={Multimodal Neural Acoustic Fields for Immersive Mixed Reality},
  author={[Authors]},
  journal={[Journal/Conference]},
  year={2024}
}
```

## References

- [DietNeRF](https://github.com/ajayjain/DietNeRF): Visual encoder inspiration
- [SoundSpaces](https://github.com/facebookresearch/sound-spaces): Dataset source
- [Conformer](https://arxiv.org/abs/2005.08100): Architecture reference

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- SoundSpaces team for the dataset
- DietNeRF authors for visual encoding inspiration
- PyTorch team for the deep learning framework
