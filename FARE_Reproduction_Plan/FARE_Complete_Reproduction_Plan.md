# FARE: Fine-tuning for Adversarially Robust Embeddings
## Complete Reproduction Plan

---

## 1. Paper Overview

**Title**: Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings for Robust Large Vision-Language Models

**Authors**: Christian Schlarmann, Naman Deep Singh, Francesco Croce, Matthias Hein

**Key Contribution**: FARE - an unsupervised adversarial fine-tuning scheme for CLIP vision encoder that achieves robustness while preserving original features, enabling direct replacement in LVLMs without retraining.

**GitHub**: https://github.com/

---

## 2. System Architecture

### 2.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    FARE Training Pipeline                        │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │   ImageNet   │───▶│  CLIP Model  │───▶│ Original     │       │
│  │   Dataset    │    │  (Frozen)    │    │ Embeddings   │       │
│  └──────────────┘    └──────────────┘    │ ϕOrg(x)      │       │
│         │                   │            └──────────────┘       │
│         ▼                   │                   ▲               │
│  ┌──────────────┐           │                   │               │
│  │  PGD Attack  │           │                   │               │
│  │  (Adversarial│───────────┼───────────────────┘               │
│  │   Perturb.)  │           │                                   │
│  └──────────────┘           │                                   │
│         │                   ▼                                   │
│         │            ┌──────────────┐    ┌──────────────┐       │
│         └───────────▶│  CLIP Model  │───▶│  FARE Loss   │       │
│                      │  (Trainable) │    │  Computation │       │
│                      │  ϕFT        │    │  L_FARE      │       │
│                      └──────────────┘    └──────────────┘       │
│                             │                    │              │
│                             ▼                    ▼              │
│                      ┌──────────────┐    ┌──────────────┐       │
│                      │  Updated     │    │  Backprop    │       │
│                      │  Parameters  │◀───│  & Update    │       │
│                      └──────────────┘    └──────────────┘       │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Component Breakdown

| Component | Purpose | Details |
|-----------|---------|---------|
| **Original CLIP Encoder (ϕOrg)** | Generate reference embeddings | Frozen, from OpenAI/Radford et al. 2021 |
| **Trainable CLIP Encoder (ϕFT)** | Learn robust embeddings | Same architecture as ϕOrg, fine-tuned |
| **PGD Attack Module** | Generate adversarial perturbations | ℓ∞ bounded, 10 steps, step size 1/255 |
| **FARE Loss Module** | Compute embedding preservation loss | Squared ℓ2 distance between embeddings |
| **Optimizer** | Update trainable parameters | AdamW with cosine LR schedule |

---

## 3. Mathematical Formulations

### 3.1 Core FARE Loss Function

**Equation (3) from paper:**
```
LFARE(ϕ, x) = max_{||z - x||_∞ ≤ ε} ||ϕ(z) - ϕOrg(x)||²₂
```

### 3.2 Full Training Objective

**Equation:**
```
ϕFT = arg min_ϕ Σ_i LFARE(ϕ, xi)

Where:
- ϕFT: Fine-tuned (robust) vision encoder
- ϕ: Trainable parameters
- xi: Training images from ImageNet
- ϕOrg(x): Original CLIP embedding (fixed reference)
- z: Adversarial perturbation within ε-ball
- ε: Perturbation radius (2/255 or 4/255)
```

### 3.3 Comparison: TeCoA Supervised Loss (Baseline)

**Equation (1):**
```
LTeCoA(y, f(ϕ, x)) = -log[ e^(fy(ϕ,x)) / Σ_k e^(fk(ϕ,x)) ]
```

**Equation (2) - Adversarial Training Form:**
```
ϕFT = arg min_ϕ Σ_i max_{||z - xi||_∞ ≤ ε} LTeCoA(yi, f(ϕ, z))
```

### 3.4 Theoretical Guarantee (Theorem 3.1)

**Bound on Cosine Similarity Change:**
```
|cos(ϕFT(x), ψ(t)) - cos(ϕOrg(x), ψ(t))| ≤ min(2/||ϕOrg(x)||₂, 2/||ϕFT(x)||₂) × ||ϕFT(x) - ϕOrg(x)||₂
```

This ensures that preserving ℓ2 distance between embeddings also preserves zero-shot classification performance.

### 3.5 Embedding Loss Metrics (Appendix C.4)

**Clean Embedding Loss:**
```
Lclean(x) = ||ϕFT(x) - ϕOrg(x)||²₂
```

**Adversarial Embedding Loss:**
```
Ladv(x) = max_{z: ||z-x||_∞ ≤ ε} ||ϕFT(z) - ϕOrg(x)||²₂
```

---

## 4. Complete Hyperparameters

### 4.1 Training Hyperparameters

| Parameter | Value | Source |
|-----------|-------|--------|
| **Architecture** | ViT-L/14 | Paper Section 4 |
| **Training Dataset** | ImageNet (224×224) | Paper Section 4 |
| **Epochs** | 2 | Paper Section 4, App B.1 |
| **Batch Size** | 128 | Paper App B.1 |
| **Optimizer** | AdamW | Paper App B.1 |
| **β1** | 0.9 | Paper App B.1 |
| **β2** | 0.95 | Paper App B.1 |
| **Learning Rate** | 1e-5 | Paper App B.1, B.3 |
| **Weight Decay** | 1e-4 | Paper App B.1, B.3 |
| **LR Schedule** | Cosine decay with linear warmup | Paper App B.1 |
| **Warmup** | 7% of total training steps | Paper App B.1 |

### 4.2 Adversarial Training Hyperparameters

| Parameter | Value | Source |
|-----------|-------|--------|
| **PGD Steps** | 10 | Paper Section 4 |
| **Step Size** | 1/255 | Paper App B.1 |
| **Perturbation Radii** | 2/255, 4/255 | Paper Section 4 |
| **Threat Model** | ℓ∞ | Paper Section 3.1 |

### 4.3 Model Variants

| Model | Training ε | Purpose |
|-------|------------|---------|
| **FARE2** | 2/255 | Higher clean performance, good robustness |
| **FARE4** | 4/255 | Maximum robustness for LVLM attacks |
| **TeCoA2** | 2/255 | Supervised baseline |
| **TeCoA4** | 4/255 | Supervised baseline |

---

## 5. Algorithm Implementation Details

### 5.1 FARE Training Algorithm (Pseudocode)

```python
def fare_training():
    """
    FARE: Fine-tuning for Adversarially Robust Embeddings
    
    Inputs:
        - original_clip: Pre-trained CLIP model (frozen)
        - trainable_clip: CLIP model to fine-tune (initialized from original)
        - dataloader: ImageNet training dataloader
        - epsilon: Perturbation radius (2/255 or 4/255)
        - num_epochs: Training epochs (2)
        - lr: Learning rate (1e-5)
        - weight_decay: Weight decay (1e-4)
        - pgd_steps: Number of PGD steps (10)
        - step_size: PGD step size (1/255)
    
    Output:
        - fine_tuned_clip: Robust CLIP vision encoder
    """
    
    # Initialize optimizer
    optimizer = AdamW(
        trainable_clip.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.95)
    )
    
    # Learning rate scheduler with warmup
    total_steps = len(dataloader) * num_epochs
    warmup_steps = int(0.07 * total_steps)
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=total_steps - warmup_steps,
        T_mult=0
    )
    
    for epoch in range(num_epochs):
        for batch_idx, (images, _) in enumerate(dataloader):
            
            # Step 1: Generate adversarial perturbation using PGD
            perturbed_images = pgd_attack(
                images=images,
                original_clip=original_clip,
                trainable_clip=trainable_clip,
                epsilon=epsilon,
                step_size=step_size,
                num_steps=pgd_steps
            )
            
            # Step 2: Get embeddings from original (frozen) model
            with torch.no_grad():
                original_embeddings = original_clip.encode_image(images)
            
            # Step 3: Get embeddings from trainable model on adversarial inputs
            perturbed_embeddings = trainable_clip.encode_image(perturbed_images)
            
            # Step 4: Compute FARE loss (squared L2 distance)
            loss = torch.sum((perturbed_embeddings - original_embeddings) ** 2)
            
            # Step 5: Backpropagation
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_clip.parameters(), 1.0)
            optimizer.step()
            
            # Step 6: Update learning rate
            scheduler.step()


def pgd_attack(images, original_clip, trainable_clip, epsilon, step_size, num_steps):
    """
    Projected Gradient Descent (PGD) Attack
    
    Finds adversarial perturbation that maximizes FARE loss:
    max_{||z - x||_∞ ≤ ε} ||ϕFT(z) - ϕOrg(x)||²₂
    """
    
    # Initialize with random perturbation within epsilon ball
    delta = torch.zeros_like(images).uniform_(-epsilon, epsilon)
    delta = torch.clamp(images + delta, 0, 1) - images
    
    adversarial_images = images.clone().detach()
    
    for step in range(num_steps):
        # Enable gradients for attack
        adv_input = (images + delta).requires_grad_(True)
        
        # Get embeddings
        with torch.no_grad():
            original_emb = original_clip.encode_image(images)
        perturbed_emb = trainable_clip.encode_image(adv_input)
        
        # Compute loss (maximize this)
        loss = -torch.sum((perturbed_emb - original_emb) ** 2)
        loss.backward()
        
        # Update perturbation (gradient ascent)
        with torch.no_grad():
            delta = delta + step_size * adv_input.grad.sign()
            delta = torch.clamp(delta, -epsilon, epsilon)
            delta = torch.clamp(images + delta, 0, 1) - images
        
        adversarial_images = images + delta
    
    return adversarial_images.detach()
```

### 5.2 CLIP Zero-Shot Classification

```python
def zero_shot_classification(image, class_names, clip_model, templates):
    """
    Zero-shot classification using CLIP
    
    Equation from Section 3.1:
    arg max_k cos(ϕ(x), ψ(tk))
    
    where:
        - ϕ: Image encoder
        - ψ: Text encoder
        - tk: "A photo of <class_k>" for each class
    """
    
    # Encode text prompts for each class
    text_embeddings = []
    for class_name in class_names:
        texts = [template.format(class_name) for template in templates]
        text_embedding = clip_model.encode_text(texts)
        # Average embeddings per class
        text_embedding = text_embedding.mean(dim=0)
        text_embedding = text_embedding / text_embedding.norm(dim=-1, keepdim=True)
        text_embeddings.append(text_embedding)
    
    # Stack text embeddings: [num_classes, embedding_dim]
    text_embeddings = torch.stack(text_embeddings)
    
    # Encode image
    image_embedding = clip_model.encode_image(image)
    image_embedding = image_embedding / image_embedding.norm(dim=-1, keepdim=True)
    
    # Compute cosine similarities
    similarities = (image_embedding @ text_embeddings.T).squeeze()
    
    # Return predicted class
    predicted_class = similarities.argmax().item()
    
    return predicted_class, similarities
```

---

## 6. Dataset Specifications

### 6.1 Training Dataset

| Property | Value |
|----------|-------|
| **Dataset** | ImageNet |
| **Resolution** | 224×224 |
| **Training Samples** | ~1.28M images |
| **Labels Used** | NO (unsupervised) |

### 6.2 Evaluation Datasets

| Dataset | Type | Samples | Resolution |
|---------|------|---------|------------|
| **ImageNet** | Training/In-domain | 50,000 val | 224×224 |
| **CIFAR10** | Zero-shot | 10,000 | 32×32 |
| **CIFAR100** | Zero-shot | 10,000 | 32×32 |
| **STL-10** | Zero-shot | 8,000 | 96×96 |
| **CalTech101** | Zero-shot | 6,084 | 224×224 |
| **OxfordPets** | Zero-shot | 3,669 | 224×224 |
| **Flowers102** | Zero-shot | 6,149 | 224×224 |
| **StanfordCars** | Zero-shot | 8,041 | 224×224 |
| **FGVCAircraft** | Zero-shot | 3,333 | 224×224 |
| **DTD** | Zero-shot | 5,648 | 224×224 |
| **EuroSAT** | Zero-shot | 5,400 | 224×224 |
| **PCAM** | Zero-shot | 8,000 | 224×224 |
| **ImageNet-R** | Zero-shot | 3,000 | 224×224 |
| **ImageNet-Sketch** | Zero-shot | 5,000 | 224×224 |

### 6.3 LVLM Evaluation Datasets

| Dataset | Task | Metric |
|---------|------|--------|
| **COCO Captions** | Image Captioning | CIDEr |
| **Flickr30k** | Image Captioning | CIDEr |
| **VQAv2** | Visual Question Answering | Accuracy |
| **TextVQA** | Visual Question Answering | Accuracy |

---

## 7. Evaluation Metrics

### 7.1 Classification Metrics

- **Clean Accuracy**: Top-1 accuracy on clean images
- **Robust Accuracy**: Top-1 accuracy after ℓ∞ adversarial attack

### 7.2 Captioning Metrics (COCO, Flickr30k)

- **CIDEr**: Consensus-based image description evaluation

### 7.3 VQA Metrics

- **VQA Accuracy**: Standard VQA accuracy metric

### 7.4 Attack Success Metrics

- **Attack Success Rate**: Percentage of adversarial examples that successfully fool the model
- **Transfer Rate**: Success of adversarial examples generated for one model on another model

---

## 8. Attack Specifications

### 8.1 AutoAttack (For Classification)

| Component | Settings |
|-----------|----------|
| **APGD-CE** | 100 iterations, cross-entropy loss |
| **APGD-DLR** | 100 iterations, DLR loss (targeted) |
| **Radii** | 2/255, 4/255 |

### 8.2 LVLM Attack Pipeline (Section 4.1)

```
Attack Pipeline:
1. APGD at half precision (100 iterations)
2. Filter samples with score below threshold
3. APGD at single precision (final attack)
4. For VQA: Additional targeted attacks with "Maybe" and "Word"
```

### 8.3 Stealthy Targeted Attack (Section 4.2)

| Parameter | Value |
|-----------|-------|
| **Attack Method** | APGD |
| **Iterations** | 10,000 |
| **Success Criteria** | Target string exactly in output |
| **Threat Model** | ℓ∞ with ε=2/255, 4/255 |

### 8.4 Jailbreaking Attack (Qi et al. 2023)

| Parameter | Values |
|-----------|--------|
| **Perturbation Radii** | any, 16/255, 32/255, 64/255 |
| **Prompts** | 40 harmful prompts across categories |

---

## 9. Complete File Structure

```
fare_reproduction/
├── README.md
├── requirements.txt
├── setup.py
├── configs/
│   ├── fare_vitl14_epsilon2.yaml      # FARE2 config
│   ├── fare_vitl14_epsilon4.yaml      # FARE4 config
│   ├── teCoA_vitl14_epsilon2.yaml    # TeCoA2 config
│   └── teCoA_vitl14_epsilon4.yaml    # TeCoA4 config
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── clip_model.py              # CLIP wrapper
│   │   └── fare_vision_encoder.py    # FARE vision encoder
│   ├── training/
│   │   ├── __init__.py
│   │   ├── fare_trainer.py            # FARE training loop
│   │   ├── tecoa_trainer.py           # TeCoA training loop
│   │   ├── adversarial_attack.py      # PGD attack implementation
│   │   └── lr_scheduler.py            # Cosine LR with warmup
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── zero_shot_classifier.py    # Zero-shot classification
│   │   ├── lvlm_evaluator.py          # LVLM evaluation
│   │   ├── attack_evaluator.py        # Adversarial evaluation
│   │   └── hallucination_evaluator.py # POPE benchmark
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── imageNet_dataset.py        # ImageNet dataloader
│   └── utils/
│       ├── __init__.py
│       ├── metrics.py                  # Evaluation metrics
│       └── checkpoint.py               # Model saving/loading
├── scripts/
│   ├── train_fare.py                   # Training script
│   ├── evaluate_clip.py               # Zero-shot evaluation
│   ├── evaluate_lvlm.py                # LVLM evaluation
│   └── attack_evaluation.py            # Attack evaluation
├── notebooks/
│   ├── 01_training_demo.ipynb
│   ├── 02_zero_shot_eval.ipynb
│   └── 03_attack_demo.ipynb
└── results/
    ├── checkpoints/
    ├── logs/
    └── figures/
```

---

## 10. Detailed Implementation Roadmap

### Phase 1: Core Infrastructure (Week 1)

**Day 1-2: Project Setup**
- Create directory structure
- Set up virtual environment
- Install dependencies (PyTorch, CLIP, timm, transformers)

**Day 3-4: CLIP Model Wrapper**
- Implement `CLIPModel` class
- Load pre-trained ViT-L/14 from OpenAI
- Implement image and text encoding methods
- Add support for gradient computation

**Day 5-7: PGD Attack Implementation**
- Implement `PGDAttack` class
- Support both targeted and untargeted attacks
- Add support for FARE loss computation
- Optimize with CUDA if available

### Phase 2: Training System (Week 2)

**Day 8-10: FARE Training**
- Implement `FARETrainer` class
- Set up AdamW optimizer with cosine schedule
- Implement gradient clipping
- Add mixed precision training support

**Day 11-12: TeCoA Training (Baseline)**
- Implement `TeCoATrainer` class
- Cross-entropy loss on ImageNet labels
- Adversarial training loop

**Day 13-14: Checkpointing & Logging**
- Model saving/loading utilities
- Training progress logging
- TensorBoard integration

### Phase 3: Evaluation System (Week 3)

**Day 15-17: Zero-Shot Classification**
- Implement prompt templates
- Load and evaluate on all 14 datasets
- Compute clean and robust accuracy

**Day 18-19: Adversarial Evaluation**
- Integrate AutoAttack
- Evaluate on all perturbation radii
- Generate robustness curves

**Day 20-21: LVLM Integration**
- Set up OpenFlamingo evaluation
- Set up LLaVA evaluation
- Implement CIDEr and VQA accuracy computation

### Phase 4: Advanced Attacks & Analysis (Week 4)

**Day 22-24: LVLM Attack Pipeline**
- Implement ensemble attack from Section 4.1
- Implement targeted stealthy attacks
- Evaluate transferability

**Day 25-26: Jailbreaking & Hallucination**
- Implement Qi et al. jailbreaking attack
- Run POPE hallucination evaluation
- SQA-I chain-of-thought evaluation

**Day 27-28: Paper Comparison**
- Reproduce all tables from paper
- Verify Theorem 3.1 empirically
- Compute embedding loss metrics

---

## 11. Code Implementation Details

### 11.1 requirements.txt

```
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
transformers>=4.30.0
clip @ git+https://github.com/openai/CLIP.git
open_clip_torch>=2.0.0
pillow>=9.0.0
numpy>=1.24.0
scipy>=1.10.0
scikit-learn>=1.2.0
tensorboard>=2.13.0
tqdm>=4.65.0
pyyaml>=6.0
```

### 11.2 Configuration File Example (fare_vitl14_epsilon2.yaml)

```yaml
model:
  architecture: "ViT-L/14"
  pretrained: "openai"
  embedding_dim: 768

training:
  method: "FARE"
  epochs: 2
  batch_size: 128
  epsilon: 0.00784313725490196  # 2/255
  pgd_steps: 10
  pgd_step_size: 0.00392156862745098  # 1/255
  
optimizer:
  type: "AdamW"
  lr: 1e-5
  weight_decay: 1e-4
  betas: [0.9, 0.95]
  
scheduler:
  type: "CosineAnnealingWarmup"
  warmup_ratio: 0.07
  
dataset:
  name: "ImageNet"
  root: "./data/imagenet"
  resolution: 224
  use_labels: false  # FARE is unsupervised

evaluation:
  attack: "AutoAttack"
  radii: [0.00784313725490196, 0.01568627450980392]  # 2/255, 4/255
```

### 11.3 Main Training Script

```python
# scripts/train_fare.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.models.clip_model import CLIPModel
from src.models.fare_vision_encoder import FAREVisionEncoder
from src.training.fare_trainer import FARETrainer
from src.datasets.imagenet_dataset import ImageNetDataset
import yaml

def main(config_path):
    # Load configuration
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load original CLIP (frozen)
    original_clip = CLIPModel.from_pretrained("openai/ViT-L-14")
    original_clip.eval()
    for param in original_clip.parameters():
        param.requires_grad = False
    
    # Initialize FARE model (trainable)
    fare_model = FAREVisionEncoder(
        original_model=original_clip,
        config=config
    )
    fare_model.train()
    
    # Load dataset
    train_dataset = ImageNetDataset(
        root=config['dataset']['root'],
        split='train',
        transform=transforms
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    # Initialize trainer
    trainer = FARETrainer(
        model=fare_model,
        original_clip=original_clip,
        config=config,
        device=device
    )
    
    # Train
    trainer.train(train_loader)
    
    # Save checkpoint
    trainer.save_checkpoint("fare_vitl14_epsilon2.pt")

if __name__ == "__main__":
    import sys
    main(sys.argv[1])
```

---

## 12. Expected Results

### 12.1 Training Time Estimates

| Model | Hardware | Estimated Time |
|-------|----------|----------------|
| FARE2 (ViT-L/14) | 8x A100 | ~2 hours |
| FARE4 (ViT-L/14) | 8x A100 | ~2 hours |
| TeCoA2 (ViT-L/14) | 8x A100 | ~2 hours |
| TeCoA4 (ViT-L/14) | 8x A100 | ~2 hours |

### 12.2 Expected Zero-Shot Classification Performance

Based on Table 4 (averaged across 13 datasets):

| Model | Clean | ℓ∞=2/255 | ℓ∞=4/255 |
|-------|-------|----------|----------|
| CLIP | ~73.1% | 0.0% | 0.0% |
| TeCoA2 | ~60.0% | ~43.6% | ~27.0% |
| **FARE2** | **~67.0%** | ~43.1% | ~20.5% |
| TeCoA4 | ~54.2% | ~42.3% | ~31.9% |
| **FARE4** | **~61.1%** | **~45.9%** | **~32.4%** |

### 12.3 Expected LVLM Performance (LLaVA-1.5)

Based on Table 1:

| Vision Encoder | COCO Clean | COCO ℓ∞=4/255 |
|----------------|------------|---------------|
| CLIP | 115.5 | 3.1 |
| TeCoA4 | 88.3 | 35.3 |
| **FARE4** | **102.4** | **40.9** |

---

## 13. Key Implementation Notes from Paper

### 13.1 Important Insights

1. **Class Token Only**: Early experiments showed using only the class token in the FARE loss is sufficient (Appendix B.1)

2. **Weight Decay Invariance**: Weight decay has no impact on performance (Table 8, Appendix B.3)

3. **LR Choice**: Smaller LR (1e-5) generalizes better to downstream tasks despite lower ImageNet robustness (Appendix B.3)

4. **ℓ1 vs ℓ2 Loss**: Both produce similar results; ℓ2 chosen for connection to cosine similarity (Appendix B.4)

5. **Theorem 3.1 Justification**: Proves that preserving ℓ2 distance preserves zero-shot classification

### 13.2 Common Pitfalls to Avoid

1. **Don't use labels for FARE**: FARE is unsupervised; using labels degrades performance
2. **Don't skip gradient clipping**: Important for stable training
3. **Don't use too few PGD steps**: Need 10 steps for short fine-tuning (vs 2-3 for 300 epochs)
4. **Don't forget warmup**: 7% warmup is critical for stability

### 13.3 Verification Checklist

- [ ] FARE loss decreases during training
- [ ] Clean embeddings converge to original CLIP: ||ϕFT(x) - ϕOrg(x)||₂ → 0
- [ ] Adversarial embeddings remain close: ||ϕFT(z) - ϕOrg(x)||₂ bounded
- [ ] Zero-shot accuracy on ImageNet close to CLIP (within ~15%)
- [ ] Robust accuracy > 0 at ε=2/255
- [ ] LVLM outputs with FARE are high quality (not degraded like TeCoA)

---

## 14. Comparison with Original Paper Results

### 14.1 Table 1 Verification

Reproduce Table 1 for OpenFlamingo and LLaVA on:
- COCO (CIDEr)
- Flickr30k (CIDEr)
- VQAv2 (Accuracy)
- TextVQA (Accuracy)

### 14.2 Table 2 Verification

Test transfer attacks at ε=4/255:
- OF-CLIP attacks → LLaVA models
- LLaVA-CLIP attacks → OF models

### 14.3 Table 3 Verification

Stealthy targeted attacks with 10,000 iterations:
- 6 target strings
- 25 images each
- Report success rate per target and average

### 14.4 Table 4 Verification

Zero-shot classification on 14 datasets:
- Report clean accuracy
- Report robust accuracy at ε=2/255 and ε=4/255

---

## 15. Additional Experiments from Paper

### 15.1 Embedding Analysis (Table 14)

Compute:
- Lclean(x) = ||ϕFT(x) - ϕOrg(x)||²₂
- Ladv(x) = max_{||z-x||_∞ ≤ ε} ||ϕFT(z) - ϕOrg(x)||²₂

### 15.2 Hallucination (POPE Benchmark)

- Random, Popular, Adversarial settings
- F1-score metric
- Compare to CLIP and TeCoA

### 15.3 Chain-of-Thought (SQA-I)

- Science Question Answering
- Accuracy metric
- Compare reasoning capabilities

### 15.4 Jailbreaking Robustness

- Test at ε = any, 16/255, 32/255, 64/255
- 40 harmful prompts
- Report success rates

---

## 16. Reproducibility Checklist

### Pre-training
- [ ] Use exact same architecture (ViT-L/14)
- [ ] Use ImageNet for training
- [ ] Use same hyperparameters (Table 8, Appendix B.3)
- [ ] Use 2 epochs, batch size 128, LR 1e-5

### Evaluation
- [ ] Use same attack methods (AutoAttack)
- [ ] Use same perturbation radii (2/255, 4/255)
- [ ] Use same datasets and splits
- [ ] Use same number of samples (Table 4 uses 1000 for robust eval)

### LVLM Integration
- [ ] Use OpenFlamingo 9B and LLaVA-1.5 7B
- [ ] Use default prompts
- [ ] Use CIDEr for captions, accuracy for VQA

---

## 17. References

- **CLIP**: Radford et al., 2021
- **TeCoA**: Mao et al., 2023
- **AutoAttack**: Croce & Hein, 2020
- **OpenFlamingo**: Awadalla et al., 2023
- **LLaVA**: Liu et al., 2023b
- **Jailbreaking Attack**: Qi et al., 2023
- **POPE Benchmark**: Li et al., 2023b
- **SQA**: Lu et al., 2022

---

*Document generated for FARE paper reproduction.*
*Last updated: 2024*
