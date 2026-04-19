# DPMs-ANT: Complete Reproduction Plan

## Bridging Data Gaps in Diffusion Models with Adversarial Noise-Based Transfer Learning

**Paper**: ICML 2024 | **Code**: https://github.com/ShinyGua/DPMs-ANT

---

## SECTION 1: FILE STRUCTURE

```
DPMs-ANT/
├── configs/                           # Configuration files (LAST)
│   ├── ddpm_ant_config.yaml          # DDPM training config
│   ├── ldm_ant_config.yaml           # LDM training config
│   └── eval_config.yaml              # Evaluation settings
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── diffusion_model.py       # DDPM/LDM base model (CORE #1)
│   │   ├── unet.py                  # U-Net architecture (CORE #2)
│   │   ├── adaptor.py                # Houlsby adapter (CORE #3)
│   │   └── classifier.py             # Domain classifier (CORE #4)
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train_ant.py             # Main training loop (CORE #5)
│   │   ├── adversarial_noise.py     # Adversarial noise selection (CORE #6)
│   │   └── similarity_loss.py       # Similarity-guided loss
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── fid_score.py             # FID computation
│   │   ├── lpips_score.py           # Intra-LPIPS computation
│   │   └── generate_samples.py       # Sample generation
│   └── data/
│       ├── __init__.py
│       ├── dataset.py               # Few-shot dataset loader
│       └── transforms.py            # Image transforms
├── scripts/
│   ├── train_ddpm_ant.py             # DDPM-ANT training script
│   ├── train_ldm_ant.py             # LDM-ANT training script
│   ├── evaluate.py                   # Evaluation script
│   └── generate.py                   # Sample generation
├── notebooks/
│   ├── toy_data_demo.ipynb           # 2D toy data visualization
│   └── experiments.ipynb             # Main experiments
├── checkpoints/                      # Model checkpoints
├── samples/                          # Generated samples
├── requirements.txt                   # Dependencies (LAST)
├── README.md                          # Documentation (LAST)
└── main.py                            # Entry point
```

---

## SECTION 2: IMPLEMENTATION COMPONENTS

### 2.1 Core Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    DPMs-ANT System                              │
├─────────────────────────────────────────────────────────────────┤
│ Source: FFHQ/LSUN    Target: 10-shot images                     │
│        ↓                        ↓                                │
│ ┌─────────────────┐      ┌───────────────────┐                   │
│ │ Pre-trained     │      │ Binary Classifier │                   │
│ │ DDPM/LDM U-Net  │      │ pφ (S vs T)       │                   │
│ │ εθ (frozen)     │      └───────────────────┘                   │
│ └────────┬────────┘                 │                             │
│          │                          │ Similarity                  │
│          │                          ▼                             │
│          │               ┌─────────────────────┐                  │
│          │               │ Adaptor Module ψ    │                  │
│          │               │ (Houlsby style)     │                  │
│          │               └──────────┬──────────┘                  │
│          │                          │                              │
│          ▼                          ▼                              │
│ ┌─────────────────────────────────────────────┐                   │
│ │     Adversarial Noise Selection (J=10)      │                   │
│ │  min_ψ max_ε L = ||ε* - εθ+ψ - γ∇log pφ||²  │                   │
│ └─────────────────────────────────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Algorithm 1: Training DPMs-ANT

```python
# Algorithm 1 from paper (Page 5)
def train_dpms_ant(classifier, diffusion_model, iterations=300):
    Input: binary classifier pφ, pre-trained DPMs εθ, learning rate η
    
    for iteration in range(iterations):
        x0 ~ q(x0)                        # Sample from target domain
        t ~ Uniform({1, ..., T})          # Random timestep
        ε ~ N(0, I)                      # Initial Gaussian noise
        
        # Adversarial noise selection (J=10 steps)
        for j = 0, ..., J-1:
            ε_j = ε_j + ω * ∇_ε_j ||ε_j - εθ(x_t)||²
            ε_j = Normalize(ε_j)
        ε* = ε_J                          # Worst-case noise
        
        # Compute noised image
        x*_t = √ᾱ_t x0 + √(1-ᾱ_t) ε*
        
        # Similarity-guided loss (Eq. 8)
        L = ||ε* - εθ,ψ(x*_t,t) - γ̂σ_t² ∇_x*_t log pφ(y=T|x*_t)||²
        
        # Update only adaptor ψ (θ is frozen)
        ψ = ψ - η * ∇_ψ L
```

### 2.3 Key Formulas

#### Forward Diffusion Process
```
q(x_t|x_0) = N(x_t; √ᾱ_t * x_0, (1-ᾱ_t)I)
x_t = √ᾱ_t * x_0 + √(1-ᾱ_t) * ε
```

#### Similarity-Guided Loss (Eq. 5)
```
L(ψ) = E[||ε - εθ(x_t,t) - γ̂σ_t² ∇_x_t log pφ(y=T|x_t)||²]
where γ̂σ_t² = (1-ᾱ_{t-1}) * √(α_t/(1-ᾱ_t))
```

#### Adversarial Noise Update (Eq. 7)
```
ε_{j+1} = Normalize(ε_j + ω * ∇_ε_j ||ε_j - εθ(x_t)||²)
```

#### Adaptor Formula
```
x_l^t = θ^l(x_{l-1}^t) + ψ^l(x_{l-1}^t)
where ψ^l = W_up * ReLU(W_down(x))
```

### 2.4 Hyperparameters Summary

| Parameter | Value | Description |
|-----------|-------|-------------|
| γ (gamma) | 5.0 | Similarity guidance scale |
| ω (omega) | 0.02 | Noise learning rate |
| J | 10 | Gradient ascent steps |
| c | 4 (DDPM), 2 (LDM) | Compression ratio |
| d | 8 | Bottleneck dimension |
| LR (DDPM) | 5×10⁻⁵ | Learning rate |
| LR (LDM) | 1×10⁻⁵ | Learning rate |
| Batch size | 40 | Training batch |
| Iterations | ~300 | Training iterations |
| T | 1000 | Diffusion timesteps |

### 2.5 Implementation Files Detail

#### src/models/unet.py - U-Net Backbone
- Standard U-Net with attention at 16x16 resolution
- Timestep embedding using sinusoidal positional encoding
- Residual blocks with GroupNorm

#### src/models/adaptor.py - Houlsby Adapter
- Down projection: channels → channels//c
- ReLU activation
- Up projection: channels//c → channels
- **Zero initialization** for identity mapping

#### src/models/classifier.py - Domain Classifier
- CNN-based binary classifier
- Takes noised images at timestep t
- Outputs pφ(y=T|x_t)

#### src/training/adversarial_noise.py - Noise Selection
- Multi-step gradient ascent (J=10)
- Normalization after each step
- Ignores similarity guidance term (hard to differentiate)

#### src/training/train_ant.py - Main Training
- Combines all components
- Alternates between noise optimization and model update
- Only updates adaptor parameters

---

## SECTION 3: VALIDATION APPROACH

### 3.1 Datasets for Validation

| Source Domain | Target Domains (10-shot each) |
|--------------|-------------------------------|
| FFHQ (70k) | Babies, Sunglasses,，油画类:Raphael, Picasso, Van Gogh |
| LSUN Church | Landscape drawings, Sketches |

### 3.2 Evaluation Metrics

| Metric | What it Measures | Target Value |
|--------|-----------------|--------------|
| **Intra-LPIPS** | Diversity (higher=more diverse) | ~0.6-0.7 |
| **FID** | Quality (lower=better) | ~15-25 |

### 3.3 Validation Experiments

1. **Basic Training Test**
   - Train on 10-shot Sunglasses from FFHQ
   - Check: Loss decreases, samples improve

2. **Parameter Efficiency**
   - Verify only 1.3-1.6% parameters updated
   - Check: ~4M params vs ~250M total

3. **Ablation Studies**
   - Without similarity guidance (γ=0)
   - Without adversarial noise (J=0)
   - Different adaptor sizes (c=2,4,8)

4. **Comparison with Baselines**
   - CDC (GAN-based)
   - DCL (Contrastive)
   - Direct fine-tuning

### 3.4 Expected Results

From paper Table 1 (FFHQ→Sunglasses):
- Intra-LPIPS: 0.613 ± 0.023
- FID: 20.06
- Parameters: 4.1M (1.6%)

---

## SECTION 4: ENVIRONMENT SETUP

### 4.1 Requirements

```
torch>=1.12.0
torchvision>=0.13.0
numpy>=1.21.0
pillow>=9.0.0
pyyaml>=5.4.0
tqdm>=4.64.0
lpips>=0.1.4          # For perceptual loss
clean-fid>=0.1.0      # For FID score
scipy>=1.7.0
matplotlib>=3.5.0
```

### 4.2 Hardware Requirements

- GPU: NVIDIA GPU with 16GB+ VRAM (A100 recommended)
- RAM: 32GB+
- Storage: 100GB+ for datasets

### 4.3 Pre-trained Models Needed

1. DDPM pre-trained on FFHQ (256×256)
   - Available from: https://github.com/hojonathanho/diffusion

2. LDM pre-trained on CelebA/FFHQ
   - Available from: https://github.com/CompVis/latent-diffusion

3. ImageNet pre-trained classifier for domain distinction
   - Can use standard ResNet-18

### 4.4 Installation Steps

```bash
# Clone repository
git clone https://github.com/ShinyGua/DPMs-ANT.git
cd DPMs-ANT

# Create environment
conda create -n dpms_ant python=3.9
conda activate dpms_ant

# Install PyTorch
pip install torch torchvision

# Install dependencies
pip install -r requirements.txt

# Download pre-trained models
bash scripts/download_pretrained.sh
```

---

## SECTION 5: IMPLEMENTATION STRATEGY

### Phase 1: Foundation (Days 1-3)
1. Set up project structure
2. Implement U-Net backbone with timestep embedding
3. Implement DDPM forward/reverse process
4. Test basic sampling

### Phase 2: Adaptor & Classifier (Days 4-6)
1. Implement Houlsby adaptor module
2. Implement domain classifier
3. Integrate adaptor into U-Net
4. Verify parameter efficiency

### Phase 3: Training Pipeline (Days 7-10)
1. Implement adversarial noise selection
2. Implement similarity-guided loss
3. Combine into full training loop
4. Debug and optimize

### Phase 4: Evaluation (Days 11-14)
1. Implement Intra-LPIPS metric
2. Implement FID score computation
3. Run experiments
4. Compare with baselines

### Phase 5: Documentation (Days 15-16)
1. Create README.md
2. Create requirements.txt
3. Add example scripts

### Key Implementation Notes:

1. **Zero Initialization**: Adaptor MUST be initialized to zero
2. **Frozen Base**: Only adaptor parameters are trainable
3. **Noise Normalization**: Normalize after each gradient step
4. **Classifier on Noised Images**: Train classifier on x_t at various t
5. **Inner Loop J=10**: Standard for adversarial noise selection
