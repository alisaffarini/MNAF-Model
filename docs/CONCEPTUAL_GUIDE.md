# MNAF Conceptual & Computational Guide
## Understanding Your Codebase for Contactless ANC

---

## 1. THE BIG PICTURE: What Your Model Actually Does

### The Core Problem
**Given:**
- A "dry" source audio signal (speech, noise, etc.)
- A visual scene (RGB image)
- Where the listener is standing (position + head orientation)
- Where the sound source is (position)

**Predict:**
- What the listener would hear at their specific location with that head orientation

### Why This Matters for ANC
For contactless ANC (Active Noise Cancellation), you need to:
1. **Predict the acoustic field** at microphone locations
2. **Generate anti-phase signals** to cancel unwanted noise
3. **Account for room acoustics** (reflections, reverberation)

Your MNAF model does #1 and #3. It learns to predict how sound propagates through a space based on visual geometry and spatial relationships.

---

## 2. THE COMPUTATIONAL FLOW

### Step-by-Step Data Flow

```
INPUT:
├─ source_audio: (Batch, Time) - e.g., (8, 64000) for 4 seconds at 16kHz
├─ visual_image: (Batch, 3, 224, 224) - RGB image from listener viewpoint
├─ listener_pose: (Batch, 6) - [x, y, z, roll, pitch, yaw]
└─ speaker_pose: (Batch, 3) - [x, y, z]

                            ↓

STAGE 1: VISUAL ENCODING
├─ ResNet18 backbone (frozen, pretrained on ImageNet)
├─ Extracts spatial/geometric features from RGB
├─ Global average pooling → (Batch, 512)
└─ Linear projection → (Batch, 512) visual features
   
   PURPOSE: Capture room geometry, materials, surfaces that affect acoustics

                            ↓

STAGE 2: POSE ENCODING
├─ Concatenate [listener_pose, speaker_pose] → (Batch, 9)
├─ 3-layer MLP with ReLU activations
└─ Output: (Batch, 128) pose embedding

   PURPOSE: Encode spatial relationships between source and listener

                            ↓

STAGE 3: AUDIO PREPROCESSING
├─ Normalize audio to consistent length (64000 samples)
├─ Convert stereo to mono if needed
└─ Standardize amplitude → (Batch, Time)

                            ↓

STAGE 4: VISUAL-ACOUSTIC FUSION (Conformer)
├─ Audio projection: (Batch, Time, 1) → (Batch, Time, 256)
├─ Visual projection: (Batch, 512) → (Batch, 256)
├─ Cross-attention: Visual queries attend to audio keys/values
├─ 6 Conformer blocks with:
│   ├─ Feed-forward network
│   ├─ Self-attention
│   ├─ Convolution module (temporal modeling)
│   └─ Feed-forward network
└─ Output: (Batch, Time, 256) fused features

   PURPOSE: Learn how visual geometry modulates audio propagation

                            ↓

STAGE 5: ACOUSTIC SYNTHESIS
├─ Input projection: (Batch, Time, 256) → (Batch, 512, Time)
├─ Pose conditioning: Add pose-dependent modulation
├─ Stacked dilated convolutions with gating:
│   ├─ Dilation rates: [1, 2, 4, 8] for multi-scale receptive fields
│   ├─ Gated activation: tanh(Wf*x) ⊙ σ(Wg*x)
│   └─ Residual connections
└─ Output projection: (Batch, 512, Time) → (Batch, 1, Time)

   PURPOSE: Generate the output waveform conditioned on all context

                            ↓

OUTPUT: synthesized_audio (Batch, Time)
```

---

## 3. KEY COMPUTATIONAL CONCEPTS

### 3.1 Why Conformer for Fusion?

**Problem:** Audio is temporal (changes over time), but visual features are static (single image).

**Solution:** The Conformer combines:
- **Self-attention:** Captures long-range temporal dependencies in audio
- **Convolution:** Captures local temporal patterns (like early reflections)
- **Cross-attention:** Lets visual features modulate audio based on geometry

**Computational Insight:**
```python
# Visual features broadcast across time
visual_expanded = visual_features.unsqueeze(1)  # (B, 1, 256)
visual_expanded = visual_expanded.expand(-1, seq_len, -1)  # (B, Time, 256)

# Cross-attention: "Use visual features to weight audio features"
attended = cross_attention(visual_query, audio_keys, audio_values)
```

This means: "For each time step in the audio, apply a visual-geometry-aware weighting."

### 3.2 Why Gated Convolutions?

**Gated Activation Formula:**
```
h = tanh(W_filter * x) ⊙ sigmoid(W_gate * x)
```

**Purpose:**
- `tanh()` branch: Extracts features
- `sigmoid()` branch: Learns what to pass through (gate)
- Element-wise multiply (⊙): Selective feature propagation

**Why it matters for acoustics:**
- Some frequency bands may be attenuated by materials (absorptive walls)
- Some paths may be blocked (occlusion)
- Gates learn which features to keep vs. suppress

### 3.3 Dilated Convolutions for Multi-Scale

**Dilation rates: [1, 2, 4, 8]**

```
Rate 1: ###  (sees 3 consecutive samples)
Rate 2: #_#_#  (sees 5 samples with gaps)
Rate 4: #___#___#  (sees 9 samples with larger gaps)
Rate 8: #_______#_______#  (sees 17 samples)
```

**Acoustic interpretation:**
- Rate 1: Direct sound (immediate time steps)
- Rate 2-4: Early reflections (tens of samples away)
- Rate 8: Late reverberation (hundreds of samples away)

Without dilation, you'd need very deep networks to capture long-range effects.

---

## 4. THE TRAINING OBJECTIVE

### 4.1 Composite Loss Function

Your model trains with **4 loss components**:

#### A. Waveform Loss (L1 or L2)
```python
loss_waveform = |predicted_audio - target_audio|
```
- **Pro:** Simple, direct time-domain supervision
- **Con:** Sensitive to small time shifts (phase misalignment)

#### B. Spectrogram Loss (STFT magnitude)
```python
pred_mag = |STFT(predicted)|
target_mag = |STFT(target)|
loss_spec = |log(pred_mag + ε) - log(target_mag + ε)|
```
- **Pro:** Phase-invariant, focuses on frequency content
- **Con:** Ignores phase (problematic for ANC!)

#### C. Multi-Scale Spectrogram Loss
```python
loss = avg([loss_spec(n_fft=1024), loss_spec(n_fft=512), loss_spec(n_fft=256)])
```
- **Pro:** Captures both fine-grained and coarse spectral structure
- **Con:** Still no phase supervision

#### D. Perceptual Loss (Mel spectrogram)
```python
pred_mel = MelSpectrogram(predicted)
target_mel = MelSpectrogram(target)
loss_perceptual = |log(pred_mel) - log(target_mel)|
```
- **Pro:** Mimics human hearing (perceptually weighted frequencies)
- **Con:** Optimized for speech quality, not control accuracy

### 4.2 Loss Weighting Strategy

Default weights in your config:
```yaml
waveform: 1.0        # Time-domain accuracy
spectrogram: 0.5     # Frequency content
perceptual: 0.1      # Perceptual quality
multi_scale: 0.3     # Multi-resolution spectral
```

**For ANC, you'll want:**
- **Higher waveform weight** (need sample-accurate predictions)
- **Add phase loss** (critical for interference/cancellation)
- **Add time-domain impulse response loss** (for transfer function learning)

---

## 5. WHAT'S MISSING FOR ANC

### 5.1 Phase Information

**Current Issue:**
- STFT magnitude losses ignore phase
- Waveform loss has phase implicitly, but it's weak

**Why phase matters for ANC:**
```
Noise signal:     sin(2πft + φ₁)
Anti-noise:      -sin(2πft + φ₁)  [exact phase match needed]
Result:           0 (cancellation)
```

If your phase is off by even 10°, you get poor cancellation.

**Solution for future:**
Add explicit phase losses:
```python
# Instantaneous phase difference
phase_pred = torch.angle(STFT(pred))
phase_target = torch.angle(STFT(target))
loss_phase = |phase_pred - phase_target|
```

### 5.2 Multi-Channel Output

**Current:** Your model outputs mono audio `(Batch, Time)`

**For ANC:** You need multi-channel for speaker arrays
```python
# Future output shape
synthesized_audio: (Batch, NumMicrophones, Time)
```

**How to extend:**
Modify the final output projection:
```python
# In AcousticSynthesisBlock
self.output_proj = nn.Conv1d(prev_dim, num_channels, 1)
```

### 5.3 Impulse Response Mode

**For transfer function learning:**
```python
# Input: unit impulse
source_audio = torch.zeros(batch, time)
source_audio[:, 0] = 1.0  # Delta function

# Output: Learned impulse response
predicted_ir = model(visual, source_audio, listener_pose, speaker_pose)
```

This gives you the **Room Impulse Response (RIR)** directly, which is exactly what you need for:
1. Predicting secondary path for FxLMS
2. Designing control filters offline
3. Validating against geometric acoustics

---

## 6. WHAT THE MODEL IS LEARNING (IMPLICITLY)

### 6.1 Acoustic Phenomena Captured

#### Direct Path Propagation
- **What:** Sound traveling straight from source to listener
- **How learned:** Pose encoder + early layers of synthesis network
- **Evidence:** High dilation=1 layer activations early in waveform

#### Early Reflections
- **What:** First-order reflections off walls/floor/ceiling
- **How learned:** Visual features + mid-level dilated convolutions
- **Evidence:** Dilation=2-4 layers respond to geometric features

#### Late Reverberation
- **What:** Dense, exponentially decaying tail of reflections
- **How learned:** Deep Conformer layers + high dilation rates
- **Evidence:** Dilation=8 layers + final Conformer blocks

#### Material-Dependent Absorption
- **What:** Frequency-dependent attenuation (carpet vs. concrete)
- **How learned:** Visual features (texture/color) modulate gated convolutions
- **Evidence:** Gate activations correlate with visual features

### 6.2 Spatial Cues

#### Interaural Time Difference (ITD)
- **What:** Time delay between left/right ears
- **How learned:** Listener yaw in pose encoder → delay in synthesis
- **Evidence:** Would see in stereo output (you have mono now)

#### Interaural Level Difference (ILD)
- **What:** Amplitude difference between left/right ears
- **How learned:** Head-shadowing effects from pose
- **Evidence:** Would see in stereo output

#### Distance Attenuation
- **What:** 1/r amplitude decay with distance
- **How learned:** Euclidean distance in pose → amplitude scaling
- **Evidence:** Check correlation: `distance = ||listener_pos - speaker_pos||` vs output energy

---

## 7. COMPUTATIONAL CONSIDERATIONS

### 7.1 Why 16 kHz Sample Rate?

**Trade-off:**
- **Pro:** Faster training, lower memory
- **Con:** Nyquist limit = 8 kHz (limits frequency range)

**For ANC:**
- **Low-frequency noise (50-800 Hz):** 16 kHz is fine
- **Broadband noise (up to 4 kHz):** 16 kHz is adequate
- **High-frequency (>5 kHz):** Need 44.1 kHz

Your config uses 16 kHz, which is reasonable for speech and low-frequency environmental noise.

### 7.2 Receptive Field

**Conformer + Dilated Convs give large receptive field:**
```
6 Conformer blocks × attention (full sequence)
+ Dilated convs [1,2,4,8] × kernel_size=3
= Effective receptive field ≈ full sequence
```

**Why it matters:**
- Early reflections arrive 10-50 ms after direct sound
- At 16 kHz: 160-800 samples
- Your model can see up to 64000 samples (4 seconds)

**For ANC:**
This is **more than sufficient**. Control filters typically need 50-200 ms (800-3200 samples).

### 7.3 Model Size

From your architecture:
```
Visual encoder: ~11M parameters (ResNet18, frozen)
Pose encoder: ~0.3M parameters
Conformer: ~8M parameters (6 layers × 256 hidden × 8 heads)
Synthesis: ~2M parameters (dilated convs + gating)
---
Total trainable: ~10M parameters
```

**For real-time ANC:**
- Inference speed matters more than training speed
- 10M parameters is manageable on GPU
- For edge deployment, you'd quantize/prune

---

## 8. HOW TO THINK ABOUT EXTENDING THIS

### 8.1 From Rendering to Control

**Current model (forward problem):**
```
Given: (Visual, Source Audio, Poses)
Predict: Output Audio
```

**ANC needs (inverse/control problem):**
```
Given: (Visual, Noise Source, Desired Silent Zone, Mic/Speaker Positions)
Predict: Anti-noise Signals for Each Speaker
```

**Bridge:**
1. Use current model to predict **acoustic field** at multiple locations
2. Use predicted field to design **control filters** (FxLMS, H∞, etc.)
3. Apply control filters to generate anti-noise

### 8.2 Multi-Point Prediction

**Extend the model:**
```python
class MNAFArrayPredictor(MNAFModel):
    def predict_field(self, visual, source_audio, mic_positions):
        """
        Args:
            mic_positions: (Batch, NumMics, 3)
        Returns:
            field: (Batch, NumMics, Time)
        """
        outputs = []
        for mic_idx in range(mic_positions.shape[1]):
            listener_pose = torch.cat([
                mic_positions[:, mic_idx],  # Position
                torch.zeros(batch, 3)        # Zero rotation
            ], dim=-1)
            
            output = self.forward(visual, source_audio, listener_pose, speaker_pose)
            outputs.append(output)
        
        return torch.stack(outputs, dim=1)
```

### 8.3 Adding Physics Constraints (Future PINN)

Your code has hooks for physics-informed neural networks:
```python
class MNAFWithPhysicsHooks(MNAFModel):
    def compute_physics_loss(self, predicted_field, spatial_points):
        # Wave equation: ∇²p - (1/c²)∂²p/∂t² = 0
        # Compute spatial and temporal derivatives
        # Penalize deviations from wave equation
```

**Why this matters:**
- Pure data-driven learning might violate physics (e.g., sound faster than light)
- Physics constraints improve generalization to unseen geometries
- Critical for safety-critical applications (ANC in cars, etc.)

---

## 9. VALIDATION STRATEGY FOR ANC

### 9.1 Metrics That Matter

**For general audio (current):**
- SDR (Signal-to-Distortion Ratio): How close to target?
- Spectral distance: Frequency content accuracy
- Perceptual quality: Does it sound good?

**For ANC (future):**
- **Direct path delay error:** |t_pred - t_actual| < 0.5 ms
- **ITD error:** (for stereo/arrays) |ITD_pred - ITD_actual| < 50 μs
- **Cancellation performance:** Attenuation in dB at control points
- **Quiet zone size:** How large is the region of >10 dB attenuation?

### 9.2 Test Cases

**Sanity checks (should work now):**
1. **Unit impulse input:** Output should resemble RIR
2. **Distance test:** Move listener farther → amplitude should decrease
3. **Rotation test:** Rotate listener 180° → should affect directional cues
4. **Occlusion test:** Insert visual obstacle → should attenuate direct path

**ANC-specific tests (future):**
1. **Array coherence:** Predict at 4-8 microphones → phases should be physically consistent
2. **Superposition:** Predict(source1 + source2) ≈ Predict(source1) + Predict(source2)
3. **Causality:** Zero input before time 0 → zero output before time 0 + propagation delay

---

## 10. PRACTICAL NEXT STEPS

### Phase 1: Validate Current Model (Weeks 1-2)
1. ✅ Set up venv (you're doing this now!)
2. Download SoundSpaces data (run `data/download_data.sh`)
3. Train baseline MNAF model on 2-3 scenes (small subset)
4. Validate sanity checks (impulse, distance, rotation tests)
5. Visualize learned features (attention maps, gate activations)

### Phase 2: Add Phase & Multi-Channel (Weeks 3-4)
1. Implement explicit phase loss in `utils/losses.py`
2. Modify synthesis block to output multiple channels
3. Create multi-mic dataset wrapper
4. Train and validate time-domain alignment

### Phase 3: Export Transfer Functions (Week 5)
1. Implement impulse-mode in dataset
2. Predict IRs for various positions
3. Compare against SoundSpaces ground truth
4. Export IRs as `.wav` files for offline ANC design

### Phase 4: ANC Prototype (Weeks 6-8)
1. Implement FxLMS or LMS controller using predicted IRs
2. Simulate window noise (multiple point sources)
3. Test cancellation in simulation
4. Measure attenuation vs. frequency

---

## 11. KEY EQUATIONS & REFERENCES

### Acoustic Wave Equation
```
∇²p - (1/c²)∂²p/∂t² = S(x,t)
```
- `p`: acoustic pressure
- `c`: speed of sound (343 m/s)
- `S`: source term

### Room Impulse Response (RIR)
```
p(x, t) = (s * h)(t)
```
- `s(t)`: source signal
- `h(t)`: impulse response from source to listener
- `*`: convolution

### FxLMS Update Rule
```
e(n) = d(n) + y(n)           # Error = desired + output
w(n+1) = w(n) - μ·e(n)·x'(n) # Update filter
```
- `e(n)`: error signal
- `w(n)`: control filter coefficients
- `x'(n)`: filtered-x signal (through secondary path)

---

## 12. CONCLUSION

### What You Have
- ✅ Complete MNAF implementation
- ✅ Visual-acoustic fusion via Conformer
- ✅ Spatial encoding via pose MLP
- ✅ Multi-scale temporal modeling via dilated convolutions
- ✅ Training pipeline with metrics and logging

### What You Need for ANC
- 🔲 Explicit phase supervision
- 🔲 Multi-channel output
- 🔲 Impulse response extraction mode
- 🔲 Array coherence validation
- 🔲 Control filter design layer

### The Path Forward
Your codebase is **solid** for learning acoustic propagation. The architecture is appropriate, the training pipeline is complete, and the data format is correct.

**The main extensions needed:**
1. **Add phase losses** (easy, ~50 lines in `losses.py`)
2. **Multi-channel output** (easy, change 1 line in `acoustic_synthesis.py`)
3. **Impulse mode** (easy, add flag to dataset)
4. **ANC controller** (medium, ~200-300 lines, new module)

You're much closer than you think. The foundational modeling work is done—now it's about adapting it for the control problem.

---

**Questions to ask yourself as you work:**
1. Does the predicted direct-path delay match geometry? (c = 343 m/s)
2. Do the predicted reflections align with walls in the visual input?
3. Does attenuation follow 1/r for free-field?
4. Are phase relationships physically plausible?
5. Can I reconstruct the acoustic field at new points consistently?

If yes to all → You're ready for ANC.

