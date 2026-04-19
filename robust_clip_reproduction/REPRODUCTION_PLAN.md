# Robust CLIP: Unsupervised Adversarial Fine-Tuning - Reproduction Plan

## 1. Project Overview

**Paper Title:** Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings for Robust Large Vision-Language Models

**Core Contribution:** FARE (Fine-tuning for Adversarially Robust Embeddings) - an unsupervised adversarial fine-tuning scheme that makes the CLIP vision encoder robust to adversarial attacks while preserving clean performance on downstream tasks.

**Key Achievement:** Replace original CLIP encoder in LVLMs (LLaVA, OpenFlamingo) with robust FARE-CLIP without retraining downstream models.

---

## 2. System Architecture

### 2.1 Overall Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         FARE Training Pipeline                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐     ┌─────────────────┐     ┌──────────────────────┐    │
│  │  ImageNet   │────▶│  FARE Loss      │────▶│  CLIP Vision Encoder │    │
│  │  Dataset     │     │  (Eq. 3)        │     │  Fine-tuning         │    │
│  │  (unsupervised)     │                 │     │                      │    │
│  └──────────────┘     └─────────────────┘     └──────────────────────┘    │
│                             │                             │               │
│                             ▼                             ▼               │
│                     ┌─────────────────┐           ┌──────────────────┐   │
│                     │  PGD Attack     │           │  FARE-CLIP       │   │
│                     │  (Inner Max)    │           │  Model           │   │
│                     └─────────────────┘           └──────────────────┘   │
│                                                                     │      │
└─────────────────────────────────────────────────────────────────────┘      │
                                        │                                      │
                                        ▼                                      │
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Downstream Evaluation                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────────┐    ┌─────────────────┐    ┌────────────────────┐     │
│  │  Zero-Shot       │    │  OpenFlamingo   │    │  LLaVA-1.5        │     │
│  │  Classification  │    │  (9B)           │    │  (7B)              │     │
│  └──────────────────┘    └─────────────────┘    └────────────────────┘     │
│                                                                             │
│  Tasks: COCO, Flickr30k, VQAv2, TextVQA, ImageNet, 13 zero-shot datasets   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Component Breakdown

#### A. Original CLIP Encoder (Frozen)
- **Model:** ViT-L/14 (Vision Transformer Large with 14 patch size)
- **Input:** Images at 224×224 resolution
- **Output:** D-dimensional embedding (D=768 for ViT-L)
- **Components:**
  - Image encoder φ: I → R^D
  - Text encoder ψ: T → R^D
  - Used for zero-shot classification via cosine similarity

#### B. FARE Fine-tuning Module
- **Purpose:** Make vision encoder robust while preserving original embeddings
- **Input:** Images x from ImageNet (unsupervised - no labels used)
- **Loss Function:** L_FARE(φ, x) = max_{||z-x||_∞ ≤ ε} ||φ(z) - φ_Org(x)||²_2
- **Training:** 2 epochs, 10 PGD steps, ε=2/255 or ε=4/255

#### C. PGD Attack (Inner Maximization)
- **Threat Model:** ℓ∞ bounded perturbations
- **Parameters:**
  - Steps: 10 (for training)
  - Step size: 1/255
  - ε: 2/255 or 4/255
  - Random start: Yes

#### D. LVLM Integration
- Replace frozen CLIP vision encoder with FARE-CLIP
- No retraining of projection layers or LLMs required

---

## 3. Algorithms and Formulas

### 3.1 FARE Loss (Core Algorithm)

```python
# Pseudocode for FARE Loss Computation
def fare_loss(phi, phi_org, x, epsilon, num_steps, step_size):
    """
    Computes the FARE loss for a single image.
    
    Args:
        phi: Fine-tuned vision encoder
        phi_org: Original CLIP vision encoder  
        x: Input image tensor
        epsilon: Perturbation radius (2/255 or 4/255)
        num_steps: Number of PGD steps
        step_size: PGD step size
        
    Returns:
        Scalar loss value
    """
    # Initialize random perturbation within epsilon ball
    delta = torch.rand_like(x) * 2 * epsilon - epsilon
    
    # Get original embedding (frozen, no gradient)
    with torch.no_grad():
        org_embedding = phi_org(x)
    
    # PGD iterations for inner maximization
    for _ in range(num_steps):
        # Forward pass through perturbed image
        perturbed_embedding = phi(x + delta)
        
        # Compute loss (squared L2 distance)
        loss = F.mse_loss(perturbed_embedding, org_embedding)
        
        # Backward pass to get gradients
        loss.backward()
        
        # Update perturbation (gradient ascent)
        delta.data = delta.data + step_size * delta.grad.sign()
        
        # Project back to epsilon ball
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        
        # Zero gradients for next iteration
        delta.grad.zero_()
    
    # Compute final loss with worst-case perturbation
    final_embedding = phi(x + delta)
    return F.mse_loss(final_embedding, org_embedding)
```

### 3.2 Mathematical Formulation

#### Equation 3 (FARE Loss):
```
L_FARE(φ, x) = max_{||z-x||_∞ ≤ ε} ||φ(z) - φ_Org(x)||²_2
```

Where:
- φ: Fine-tuned vision encoder
- φ_Org: Original (frozen) CLIP vision encoder  
- x: Input image
- ε: Perturbation radius (2/255 or 4/255)
- z: Adversarial perturbation

#### Training Objective:
```
φ_FT = arg min_φ Σ_i L_FARE(φ, x_i)
```

Where:
- {x_i}_i=1^n: ImageNet training images (unsupervised, no labels)
- φ_FT: Weights of robust CLIP vision encoder

### 3.3 TeCoA Loss (Supervised Baseline - for comparison)

```python
def teco_loss(phi, text_embeddings, labels, images, epsilon, num_steps):
    """
    TeCoA (Text-guided Contrastive Adversarial Training) loss.
    
    Uses cross-entropy loss with zero-shot classifier from CLIP.
    """
    # Get image embeddings
    image_embeddings = phi(images)
    
    # Normalize embeddings
    image_embeddings = F.normalize(image_embeddings, dim=-1)
    text_embeddings = F.normalize(text_embeddings, dim=-1)
    
    # Compute logits (cosine similarity)
    logits = image_embeddings @ text_embeddings.T
    
    # Cross-entropy loss
    loss = F.cross_entropy(logits, labels)
    
    return loss
```

### 3.4 Zero-Shot Classification

```python
def zero_shot_classify(image, text_prompts, image_encoder, text_encoder):
    """
    Zero-shot classification using CLIP.
    
    Args:
        image: Input image tensor
        text_prompts: List of text prompts like "A photo of {class}"
        image_encoder: CLIP image encoder
        text_encoder: CLIP text encoder
        
    Returns:
        Predicted class index
    """
    # Encode image
    image_features = image_encoder(image)
    image_features = F.normalize(image_features, dim=-1)
    
    # Encode text prompts
    text_features = text_encoder(text_prompts)
    text_features = F.normalize(text_features, dim=-1)
    
    # Compute cosine similarity
    similarities = image_features @ text_features.T
    
    # Return class with highest similarity
    return torch.argmax(similarities, dim=-1)
```

### 3.5 PGD Attack Implementation

```python
def pgd_attack(images, model, epsilon, num_steps, step_size, loss_fn='ce'):
    """
    Projected Gradient Descent (PGD) attack.
    
    Args:
        images: Clean image tensors
        model: Target model (classifier, LVLM)
        epsilon: Perturbation budget
        num_steps: Number of attack iterations
        step_size: Step size per iteration
        loss_fn: Loss function ('ce', 'dlr', 'targeted_dlr')
        
    Returns:
        Adversarial images
    """
    delta = torch.zeros_like(images).uniform_(-epsilon, epsilon)
    delta.requires_grad = True
    
    for i in range(num_steps):
        # Forward pass
        outputs = model(images + delta)
        
        # Compute loss based on attack type
        if loss_fn == 'ce':
            loss = F.cross_entropy(outputs, targets)
        elif loss_fn == 'dlr':
            # DLR loss (Differentiated Loss Ratio)
            loss = -dlr_loss(outputs, targets)
        elif loss_fn == 'targeted_dlr':
            # Targeted DLR for multi-class
            loss = targeted_dlr_loss(outputs, target_class)
        
        # Backward
        model.zero_grad()
        loss.backward()
        
        # Update (gradient ascent for attack)
        delta.data = delta.data + step_size * delta.grad.sign()
        
        # Project
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        delta.grad.zero_()
    
    return images + delta.detach()
```

### 3.6 Theorem 3.1 (Embedding Preservation Bound)

**Theorem:** Let φ_Org, φ_FT be the original and fine-tuned image embeddings and ψ be the text embedding of CLIP. Then:

```
|cos(φ_FT(x), ψ(t)) - cos(φ_Org(x), ψ(t))| ≤ min(2/||φ_Org(x)||_2, 2/||φ_FT(x)||_2) * ||φ_FT(x) - φ_Org(x)||_2
```

**Implication:** If we keep the ℓ2-distance between original and fine-tuned embeddings small, the cosine similarity (used for zero-shot classification) is also preserved.

---

## 4. Implementation Details

### 4.1 Training Configuration

| Parameter | Value |
|-----------|-------|
| Dataset | ImageNet (unsupervised - no labels) |
| Resolution | 224×224 |
| Architecture | ViT-L/14 (CLIP) |
| Epochs | 2 |
| Batch Size | 128 (effective) |
| Optimizer | AdamW |
| Learning Rate | 1e-5 (with cosine decay) |
| Weight Decay | 1e-4 |
| LR Schedule | Cosine decay with linear warmup (7% of steps to peak) |
| PGD Steps | 10 |
| PGD Step Size | 1/255 |
| ε (training) | 2/255 or 4/255 |
| Momentum (AdamW) | β1=0.9, β2=0.95 |

### 4.2 Evaluation Configuration

#### Attack Settings:
- **Untargeted:** APGD with CE + APGD with DLR (100 iterations each)
- **Targeted:** APGD with targeted DLR (100 iterations)
- **Stealthy Targeted:** 10,000 iterations for Tables 3
- **ε values:** 2/255 and 4/255

#### Datasets:
- **Image Captioning:** COCO (500 samples for adversarial), Flickr30k
- **VQA:** VQAv2, TextVQA
- **Zero-shot Classification:** CalTech101, StanfordCars, CIFAR10, CIFAR100, DTD, EuroSAT, FGVC Aircraft, Flowers, ImageNet-R, ImageNet-Sketch, PCAM, OxfordPets, STL-10, ImageNet

### 4.3 Key Implementation Notes

1. **Class Token Only:** Early experiments showed using only the class token in the fine-tuning loss is sufficient (not all tokens).

2. **No Labels for FARE:** Unlike TeCoA, FARE does not use ImageNet labels - purely unsupervised.

3. **Frozen Original Encoder:** φ_Org is never updated during training - only φ (fine-tuned encoder) is trained.

4. **Embedding Preservation:** As L_FARE → 0, we have ||φ(x) - φ_Org(x)||²_2 → 0, meaning clean performance is preserved.

---

## 5. File Structure

```
robust_clip_reproduction/
├── README.md
├── requirements.txt
├── config/
│   └── config.yaml
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── clip_encoder.py        # CLIP ViT-L/14 encoder wrapper
│   │   ├── fare_model.py          # FARE fine-tuning module
│   │   └── lvlm_wrapper.py        # LLaVA, OpenFlamingo wrappers
│   ├── training/
│   │   ├── __init__.py
│   │   ├── fare_trainer.py        # Main FARE training loop
│   │   ├── pgd_attack.py          # PGD implementation
│   │   └── losses.py              # FARE and TeCoA losses
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── zero_shot_eval.py      # Zero-shot classification
│   │   ├── lvlm_eval.py           # LLaVA/OpenFlamingo evaluation
│   │   ├── attacks.py            # AutoAttack, targeted attacks
│   │   └── metrics.py             # CIDEr, VQA accuracy
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py             # ImageNet dataset loader
│   │   └── transforms.py          # Image preprocessing
│   └── utils/
│       ├── __init__.py
│       ├── logging.py             # Logging utilities
│       └── checkpoint.py          # Model saving/loading
├── scripts/
│   ├── train_fare.sh              # Training script
│   ├── eval_robustness.sh         # Evaluation script
│   └── download_models.sh         # Model download script
├── experiments/
│   └── logs/                      # Training logs
└── results/                       # Evaluation results
```

---

## 6. Implementation Roadmap

### Phase 1: Setup and Data Preparation (Week 1)
1. Set up environment with PyTorch, transformers, CLIP
2. Download ImageNet dataset
3. Download pre-trained CLIP ViT-L/14 from OpenAI
4. Verify baseline CLIP zero-shot performance

### Phase 2: FARE Training Implementation (Week 2)
1. Implement FARE loss (Eq. 3)
2. Implement PGD for inner maximization
3. Implement training loop with AdamW optimizer
4. Test with ViT-B/32 (smaller model for debugging)
5. Scale to ViT-L/14

### Phase 3: Model Training (Week 3)
1. Train FARE2 (ε=2/255) for 2 epochs
2. Train FARE4 (ε=4/255) for 2 epochs
3. Save checkpoints

### Phase 4: Evaluation - Zero-Shot Classification (Week 4)
1. Implement zero-shot classification pipeline
2. Evaluate on 14 datasets (clean + adversarial)
3. Compare with CLIP and TeCoA

### Phase 5: Evaluation - LVLMs (Week 5)
1. Integrate with LLaVA-1.5 (replace vision encoder)
2. Evaluate on COCO, Flickr30k, VQAv2, TextVQA
3. Run untargeted and targeted attacks

### Phase 6: Additional Experiments (Week 6)
1. Hallucination evaluation (POPE benchmark)
2. Chain-of-thought (SQA-I)
3. Jailbreaking attacks (Qi et al.)
4. Transfer attack evaluation

---

## 7. Expected Results

### Zero-Shot Classification (Table 4):
| Model | Clean (Avg) | Robust ε=2/255 | Robust ε=4/255 |
|-------|-------------|----------------|----------------|
| CLIP | ~73% | 0% | 0% |
| TeCoA2 | ~60% | ~44% | ~20% |
| FARE2 | ~67% | ~43% | ~20% |
| TeCoA4 | ~54% | ~42% | ~32% |
| FARE4 | ~61% | ~46% | ~32% |

### LVLM Performance (LLaVA + COCO CIDEr):
| Model | Clean | Robust ε=2/255 | Robust ε=4/255 |
|-------|-------|----------------|----------------|
| CLIP | ~115 | ~4 | ~3 |
| TeCoA2 | ~98 | ~44 | ~30 |
| FARE2 | ~110 | ~53 | ~31 |
| TeCoA4 | ~88 | ~51 | ~35 |
| FARE4 | ~102 | ~57 | ~41 |

### Targeted Attack Success Rate (ε=4/255):
- CLIP: 100%
- TeCoA4: 0%
- FARE4: 0%

---

## 8. Key Insights from Paper

1. **Unsupervised > Supervised for Downstream:** FARE preserves clean performance better than TeCoA because it doesn't overfit to ImageNet labels.

2. **Embedding Preservation Matters:** The FARE loss ensures ||φ(x) - φ_Org(x)||² → 0, which preserves cosine similarity (Theorem 3.1).

3. **Drop-in Replacement:** FARE-CLIP can replace original CLIP in LVLMs without retraining.

4. **Robustness Transfer:** Adversarial robustness transfers to:
   - Zero-shot classification
   - Image captioning (COCO, Flickr30k)
   - VQA (VQAv2, TextVQA)
   - Chain-of-thought reasoning
   - Jailbreaking defense

5. **Trade-off Control:** Smaller ε (2/255) gives better clean performance; larger ε (4/255) gives better robustness.

---

## 9. Dependencies

```
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.30.0
open-clip-torch>=2.0.0
clip-benchmark>=0.1.0
pillow>=9.0.0
numpy>=1.21.0
tqdm>=4.60.0
pyyaml>=6.0
```

---

## 10. References for Implementation

- Original CLIP: Radford et al., "Learning Transferable Visual Models from Natural Language Supervision"
- TeCoA: Mao et al., "Understanding Zero-Shot Adversarial Robustness for Large-Scale Models"
- AutoAttack: Croce & Hein, "Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-Free Attacks"
- LLaVA: Liu et al., "Visual Instruction Tuning"
- OpenFlamingo: Awadalla et al., "OpenFlamingo: An Open-Source Framework for Training Large Autoregressive Vision-Language Models"