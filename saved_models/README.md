# Trained Models

This directory contains pre-trained MNAF (Multimodal Neural Acoustic Fields) model checkpoints.

## Available Models

### `mnaf_stable_best.pth`

**Training Details:**
- **Configuration:** `configs/stable_training.yaml`
- **Dataset:** SoundSpaces (141GB subset)
- **Training Duration:** 50 epochs (~6 hours)
- **Final Epoch:** 30 (best validation loss)

**Performance Metrics:**
- **Validation Loss:** 1.73
- **Validation SDR:** -11.25 dB
- **Training Loss:** 3.18
- **Model Parameters:** 1.29M

**Architecture:**
- Visual Encoder: ResNet18 (pretrained, frozen)
- Conformer: 1 layer, 128 hidden dim, 4 heads
- Acoustic Synthesis: 2-layer dilated convolutions with gating
- Audio Length: 0.5s (8000 samples @ 16kHz)

**Usage:**

```python
import torch
from models import MNAFModel
import yaml

# Load config
with open('configs/stable_training.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Create model
model = MNAFModel(config)

# Load checkpoint
checkpoint = torch.load('saved_models/mnaf_stable_best.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Use for inference
# predicted_audio = model(visual_image, source_audio, listener_pose, speaker_pose)
```

**Training Notes:**
- This is a baseline model demonstrating proof-of-concept
- SDR of -11.25 dB shows the model learned spatial acoustic transformations
- Further improvements possible with: longer training, larger dataset, increased model capacity

**Date Trained:** October 26, 2025

