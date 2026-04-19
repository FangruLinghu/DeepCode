# APT: Adaptive Pruning and Tuning - Comprehensive Reproduction Plan

## Table of Contents
1. [Paper Overview](#1-paper-overview)
2. [System Architecture](#2-system-architecture)
3. [Mathematical Formulations](#3-mathematical-formulations)
4. [Core Algorithms](#4-core-algorithms)
5. [Component Specifications](#5-component-specifications)
6. [Training Procedure](#6-training-procedure)
7. [Hyperparameters](#7-hyperparameters)
8. [File Structure](#8-file-structure)
9. [Implementation Roadmap](#9-implementation-roadmap)
10. [Verification Checklist](#10-verification-checklist)

---

## 1. Paper Overview

### 1.1 Paper Citation
- **Title**: APT: Adaptive Pruning and Tuning Pretrained Language Models for Efficient Training and Inference
- **Authors**: Bowen Zhao, Hannaneh Hajishirzi, Qingqing Cao
- **Conference**: ICML 2024
- **GitHub**: https://github.com/ROIM1998/APT

### 1.2 Core Contribution
APT combines Parameter-Efficient Fine-Tuning (PEFT) and structured pruning to simultaneously improve:
- **Training efficiency**: 8× speedup, 70% memory reduction
- **Inference efficiency**: 2.4× speedup, 78.1% memory usage

### 1.3 Key Innovation
- **Adaptive Pruning (AP)**: Dynamically removes task-irrelevant parameters during early fine-tuning
- **Adaptive Tuning (AT)**: Adds tuning parameters to salient layers for performance recovery
- **Self-Distillation**: Shared teacher-student parameters to avoid extra training costs

---

## 2. System Architecture

### 2.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      APT System Overview                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │   Frozen     │    │   APT        │    │   Self-      │      │
│  │   LM         │───▶│   Adapter    │◀──▶│   Distillation│      │
│  │   Parameters │    │              │    │   Teacher    │      │
│  └──────────────┘    └──────────────┘    └──────────────┘      │
│         │                   │                    │              │
│         ▼                   ▼                    ▼              │
│  ┌──────────────────────────────────────────────────────┐       │
│  │           Dynamic Parameter Adjustment                │       │
│  │  ┌────────────────┐  ┌────────────────┐              │       │
│  │  │ Pruning Masks  │  │ Tuning Ranks   │              │       │
│  │  │ (mi, mo)       │  │ (r_apt)        │              │       │
│  │  └────────────────┘  └────────────────┘              │       │
│  └──────────────────────────────────────────────────────┘       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Component Overview

| Component | Purpose | Input | Output |
|-----------|---------|-------|--------|
| **Frozen LM** | Pretrained language model backbone | Input tokens | Hidden states |
| **APT Adapter** | Learnable pruning masks + dynamic ranks | Hidden states | Transformed features |
| **Salience Scorer** | Calculates parameter importance | Gradients, activations | Salience scores |
| **Binary Search** | Determines pruning targets | Salience, constraints | Block selection |
| **Self-Distillation** | Knowledge transfer | Teacher/Student outputs | Distillation loss |

---

## 3. Mathematical Formulations

### 3.1 Problem Formulation (Equation 1)

```yaml
objective: "minimize task loss while achieving target sparsity"
formula: |
  argmin_{Θ_T, M_T} 1/|D| Σ_{x,y∈D} L(x, y | Θ_T, M_T)
  
  s.t. 1 - C(Θ_t, M_t) / C(Θ_0, M_0) ≥ γ_t     (sparsity constraint)
       δ(Θ_t, M_t, R_t) ≤ Δ_t                   (tuning budget constraint)
       
  for all t ∈ {0, 1, ..., T}

where:
  Θ_t: "Model parameters at step t"
  M_t: "Pruning masks at step t"
  R_t: "Tuning ranks at step t"
  C(·): "Total parameter count function"
  δ(·): "Tuning parameter count function"
  γ_t: "Target sparsity at step t"
  Δ_t: "Tuning parameter budget at step t"
```

### 3.2 APT Adapter Formula (Equation 2)

```yaml
component: "APT Adapter"
formula: "H_apt(X) = m_o ◦ (W + s·W_B W_A) X ◦ m_i"

where:
  X: "Input tensor, shape (batch, seq_len, d_i)"
  m_i: "Input binary pruning mask, shape (d_i,)"
  m_o: "Output binary pruning mask, shape (d_o,)"
  W_A: "Low-rank matrix A, shape (r_apt × d_i)"
  W_B: "Low-rank matrix B, shape (d_o × r_apt)"
  W: "Frozen original weight matrix, shape (d_o × d_i)"
  s: "Scaling factor (constant)"
  r_apt: "Dynamic rank parameter"
  ◦: "Hadamard (element-wise) product"

notes:
  - "Parameter block pruned when corresponding mask = 0"
  - "Parameter block retained when corresponding mask = 1"
  - "During fine-tuning, r_apt is dynamically increased"
```

### 3.3 Salience Scoring Functions

#### 3.3.1 Basic Salience (Equation 3)
```yaml
formula: "S(W_{i,j}) = |W_{i,j} · ∂L/∂W_{i,j}|"

where:
  S(W_{i,j}): "Salience of parameter at position (i,j)"
  W_{i,j}: "Parameter weight value"
  ∂L/∂W_{i,j}: "Gradient of loss w.r.t. parameter"
```

#### 3.3.2 Compressed Activation-based Salience (Equation 4)
```yaml
formula: |
  eS_t(W_{:,j}) = Σ_{(x,y)∈D_t} Σ_i |∂L(x,y|Θ_t,M_t)/∂H_{j,i}| · 
                  Σ_{(x,y)∈D_t} Σ_i |H_{j,i}|

where:
  D_t: "Supervised fine-tuning dataset at step t"
  H: "Hidden activations in the LM"
  eS_t: "Compressed salience score at step t"
  
notes:
  - "Activations and gradients summed along batch dimension"
  - "Reduces training memory consumption"
```

#### 3.3.3 Outlier-Aware Salience (Equation 5)
```yaml
formula: |
  Ŝ(W_{:,j}) = eS(W_{:,j}) + (Kurt(O_{:,j}))^{1/2}

where:
  eS(W_{:,j}): "Compressed salience from Equation 4"
  Kurt(·): "Kurtosis function (measures density of outliers)"
  O_{:,j} = W_{:,j} ◦ X^T_{j,:}: "Activation before nonlinearity"

notes:
  - "Kurtosis represents density of outlier parameters"
  - "More outliers → higher kurtosis → higher score"
  - "Prevents averaging out outlier effects at block level"
```

#### 3.3.4 Block-wise Salience for APT Adapter (Equation 9)
```yaml
# For LoRA layer salience across three dimensions

# Output dimension salience:
S(H, i) = Σ_l (∂L/∂H(X)_{i,l} · H(X)_{i,l})
        = Σ_p (∂L/∂W_{i,p} · W_{i,p}) + s · Σ_q (∂L/∂W_B{i,q} · W_B{i,q})

# Input dimension salience:
S(H, j) = Σ_l (∂L/∂X_{j,l} · X_{j,l})
        = Σ_p (∂L/∂W_{p,j} · W_{p,j}) + s · Σ_q (∂L/∂W_A{q,j} · W_A{q,j})

# Tuning rank dimension salience:
S(H, k) = s · Σ_l (∂L/∂W_A{k,l} · W_A{k,l})
        = s · Σ_l (∂L/∂W_B{l,k} · W_B{l,k})
```

### 3.4 Parameter Count Approximation (Equation 6)

```yaml
formula: |
  C(Θ_t; M_t) ≈ d_m · Σ_{i=1}^{n_L} (4 · n_i^h · d_h + 2 · n_i^f)

where:
  d_m: "Hidden dimension size"
  n_L: "Number of transformer layers"
  n_i^h: "Number of MHA heads in layer i"
  n_i^f: "Number of FFN neurons in layer i"
  d_h: "Dimension per MHA head"

notes:
  - "Ignores layer norm and bias terms (< 1% of parameters)"
  - "Tuning parameters not counted (can be merged after training)"
```

### 3.5 Distillation Loss (Equation 7)

```yaml
formula: |
  L = μ · L_distill + (1 - μ) · L_ft
  
  L_layer = Σ_{i=1}^{T} MSE(Tr(H_φ(i)^s), H_i^t)

where:
  L_ft: "Supervised fine-tuning cross-entropy loss"
  L_distill: "Layer-wise distillation loss from CoFi"
  μ: "Moving term, linearly scales from 0 to 1"
  T: "Number of block-wise randomly sampled teacher layers"
  φ(·): "Teacher-student layer mapping function"
  Tr: "Tunable LoRA layer for transformation (initialized as identity I)"
  H_φ(i)^s: "Transformed hidden state from student"
  H_i^t: "Teacher hidden state"
```

### 3.6 Pruning Schedule (Cubic Scheduling)

```yaml
formula: "γ_t = γ_T + (1 - γ_T) · (1 - t/T)^3"

where:
  γ_t: "Sparsity at step t"
  γ_T: "Final target sparsity"
  t: "Current training step"
  T: "Total training steps"
  
notes:
  - "Gradual increase in sparsity during training"
  - "Conservative early pruning, aggressive later"
```

### 3.7 Adaptive Tuning Rank Adjustment

```yaml
formula: "r'_apt = ⌊ r_apt · Δ_t' / Δ_t ⌋"

where:
  r_apt: "Original rank"
  r'_apt: "New rank after increase"
  Δ_t: "Original tuning budget"
  Δ_t': "New tuning budget"
  ⌊·⌋: "Floor operation"

notes:
  - "Top-half salient layers get rank increase"
  - "Random Gaussian initialization for new params in W_A"
  - "Zero initialization for new params in W_B"
  - "Ensures output unchanged before/after parameter addition"
```

---

## 4. Core Algorithms

### 4.1 Main Adaptive Pruning and Tuning Algorithm

```yaml
algorithm_name: "Adaptive Pruning and Tuning (APT)"
section: "Algorithm 1, Page 15"
input:
  - "Model f"
  - "Training dataset D"
  - "Total training steps T"
  - "Adjustment step set T"
  - "Training target L"
  - "Initial parameters and masks Θ_0, M_0"
  - "Training memory budget Δ"
  - "Parameter number constraint γ"
  - "Hyperparameters α, β"

pseudocode: |
  1:  for t = 1, ..., T do
  2:      # Forward pass
  3:      L ← L(f(Θ_t, D_t))
  4:      
  5:      # Cache batch-sequence summed hidden states
  6:      eH ← Σ_{i,j} |H|_{ij}
  7:      
  8:      # Backward pass
  9:      ∇Θ_t L ← ∂L(f(Θ_t, D_t)) / ∂Θ_t
  10:     
  11:     # Calculate approximated salience
  12:     eS(m_i) ← eH · Σ_{i,j} |∇_H L|_{ij}
  13:     
  14:     # Update global scores with exponential moving average
  15:     S^{(t)}(m) ← β · S^{(t-1)}(m) + (1 - β) · eS(m)
  16:     
  17:     # Select blocks using binary search against constraint
  18:     M_1, M_0 ← BinarySearch(S^{(t)}(m), constraint from Eq 6)
  19:     
  20:     # Update masks gradually (not instant)
  21:     M_1^{(t)} ← min(1, M_1^{(t-1)} + α)
  22:     M_0^{(t)} ← max(0, M_0^{(t-1)} - α)
  23:     
  24:     # Update parameters
  25:     Θ_{t+1} ← Θ_t - α · ∇Θ_t L
  26: end for
  27: 
  28: Output: Parameters and masks Θ^{(T)}, M^{(T)}

hyperparameters_in_algorithm:
  α: "Mask update rate (0.01)"
  β: "EMA coefficient for salience smoothing"
```

### 4.2 Binary Search for Block Selection

```yaml
algorithm_name: "Binary Search for Pruning Blocks"
section: "Appendix C, Page 15-16"

purpose: "Identify top-salient blocks to retain given sparsity constraint"

pseudocode: |
  Input: Sorted block list B = {b_1, b_2, ..., b_N}, target constraint
  Output: Set of blocks to retain
  
  1:  # Block categories via function f(b_i)
  2:  # f(b_i) = 0: head, 1: neuron, 2: dimension
  
  3:  # Binary search for threshold index
  4:  low ← 0, high ← N
  5:  while low < high do
  6:      mid ← (low + high) // 2
  7:      C_top_mid ← CalculateParamCount(top-mid-blocks)
  8:      
  9:      if C_top_mid satisfies constraint then
  10:         high ← mid
  11:     else
  12:         low ← mid + 1
  13: end while
  
  14: Return blocks {b_1, ..., b_low} as retained blocks

parameter_count_calculation:
  formula: |
    C_top_i = (4 · d'_h · n'_h + 2 · n'_f) · d'_m
    
    where:
      n'_h = Σ_{j=0}^{i-1} δ(0, f(b_j))   # Count of heads
      n'_f = Σ_{j=0}^{i-1} δ(1, f(b_j))   # Count of neurons  
      d'_m = Σ_{j=0}^{i-1} δ(2, f(b_j))   # Hidden dimension
```

### 4.3 Adaptive Tuning Procedure

```yaml
algorithm_name: "Adaptive Tuning Layer Selection"
section: "Section 4.3, Page 5"

purpose: "Selectively add tuning parameters to salient layers"

pseudocode: |
  Input: APT adapter importance scores I(H_apt) for all layers
  Output: Updated ranks for selected layers
  
  1:  # Calculate importance for each APT adapter
  2:  for each APT adapter layer L_i do
  3:      I(H_apt)^i = Σ_{j,k} S(W_B^{i,j,k})
  4:  end for
  
  5:  # Sort layers by importance
  6:  sorted_layers ← Sort(I(H_apt), descending)
  
  7:  # Select top-half salient layers
  8:  top_half ← sorted_layers[:len(sorted_layers)//2]
  
  9:  # Increase ranks for selected layers
  10: for layer in top_half do
  11:     r'_apt = ⌊ r_apt · Δ'_t / Δ_t ⌋
  12:     # Initialize new parameters
  13:     Add N(0, σ²) to W_A
  14:     Add zeros to W_B
  15: end for
  
  16: Reset optimizer state after parameter addition
```

---

## 5. Component Specifications

### 5.1 APT Adapter Module

```yaml
component_name: "APTAdapter"
purpose: "Dynamic pruning masks and rank adjustment for LoRA-style adaptation"

architecture:
  input: "Hidden states X ∈ R^{batch × seq × d_i}"
  
  layers:
    - name: "input_mask"
      type: "Binary mask tensor"
      shape: "(d_i,)"
      values: "{0, 1}"
      
    - name: "W_A"
      type: "Linear (low-rank down projection)"
      shape: "(d_i, r_apt)"
      init: "Gaussian N(0, σ²)"
      trainable: true
      
    - name: "W_B"
      type: "Linear (low-rank up projection)"
      shape: "(r_apt, d_o)"
      init: "Zeros"
      trainable: true
      
    - name: "output_mask"
      type: "Binary mask tensor"
      shape: "(d_o,)"
      values: "{0, 1}"
      
    - name: "scaling"
      type: "Scalar constant"
      value: "2.0 (static)"
      
  output: "H_apt(X) ∈ R^{batch × seq × d_o}"
  
  equation: "H_apt(X) = m_o ◦ (W + s·W_B W_A) X ◦ m_i"

placement:
  small_models:
    - "Query projections in MHA"
    - "Value projections in MHA"
    - "FFN layers (for RoBERTa, T5)"
    
  large_models:
    - "Query projections in MHA"
    - "Value projections in MHA"
    - "No FFN (to save memory for LLaMA)"

special_features:
  - "Masks can be dynamically set to 0 for pruning"
  - "Ranks can be increased during training"
  - "Parameters can be merged after training for inference"
```

### 5.2 Salience Scorer

```yaml
component_name: "OutlierAwareSalienceScorer"
purpose: "Calculate importance scores for pruning decisions"

inputs:
  - "Hidden activations H ∈ R^{batch × seq × d}"
  - "Gradients ∂L/∂H ∈ R^{batch × seq × d}"
  - "Model parameters W"

computation:
  step_1:
    name: "Activation compression"
    formula: "eH = Σ_{i,j} |H|_{ij}  (sum along batch and sequence)"
    
  step_2:
    name: "Gradient compression"
    formula: "eG = Σ_{i,j} |∂L/∂H|_{ij}"
    
  step_3:
    name: "Base salience"
    formula: "eS = eH · eG"
    
  step_4:
    name: "Kurtosis calculation"
    formula: |
      O = W ◦ X^T  (activation before nonlinearity)
      Kurt(O) = E[(O - μ)⁴] / σ⁴  (4th moment / variance squared)
      
  step_5:
    name: "Outlier-aware salience"
    formula: "Ŝ = eS + √Kurt(O)"

outputs:
  - "Salience scores for each parameter block"
  - "Higher score = more important = don't prune"

memory_optimization:
  - "Batch-sum activations before computing gradients"
  - "Reduces memory from O(batch) to O(1) per block"
```

### 5.3 Self-Distillation Module

```yaml
component_name: "SelfDistillation"
purpose: "Knowledge transfer without extra teacher model overhead"

architecture:
  teacher:
    type: "Duplicated student layers"
    parameters: "Shared with student"
    selection: "Random layer sampling"
    
  student:
    type: "Pruned model with APT adapters"
    pruning: "Active during training"
    
  layer_mapping:
    function: "φ(·)"
    description: "Maps teacher layer to closest non-pruned student layer"
    initial: "Identity matrix I"

loss_components:
  distillation_loss:
    formula: "L_layer = Σ_{i=1}^{T} MSE(Tr(H_φ(i)^s), H_i^t)"
    T: "Randomly sampled teacher layers"
    
  fine_tuning_loss:
    formula: "L_ft = CrossEntropy(logits, labels)"
    
  combined:
    formula: "L = μ · L_distill + (1 - μ) · L_ft"
    μ_schedule: "Linear increase from 0 to 1 during distillation"

efficiency_features:
  - "Teacher shares parameters with student (no extra memory)"
  - "Frozen parameters shared between teacher and student"
  - "Only LoRA transformation layer is tunable"
```

### 5.4 Block Selector

```yaml
component_name: "PruningBlockSelector"
purpose: "Determine which blocks to prune based on salience and constraints"

block_types:
  head:
    description: "Multi-head attention head"
    parameter_formula: "C_head = 4 · d_m · d_h"
    count_per_layer: "n_h (initially 12 for base models)"
    
  neuron:
    description: "FFN neuron"
    parameter_formula: "C_neuron = 2 · d_m"
    count_per_layer: "n_f (initially 3072 for base models)"
    
  dimension:
    description: "Hidden dimension"
    parameter_formula: "C_dim = n_L · (4·d_m + 2·n_f)"
    count: "Variable (d_m can be reduced)"

selection_algorithm:
  step_1: "Calculate salience density: score / parameter_count"
  step_2: "Sort blocks by salience density (descending)"
  step_3: "Binary search for retention count based on target sparsity"
  step_4: "Prune bottom (1 - target_sparsity) blocks"

RoBERTa-base_parameters:
  d_m: 768
  n_L: 12
  n_h: 12
  d_h: 64
  n_f: 3072
  C_head: 196608
  C_neuron: 1536
  C_dimension: 110592

mask_update:
  gradual: true
  alpha: 0.01
  formula: |
    m_new = m_old + α  (for retention mask)
    m_new = m_old - α  (for pruning mask)
```

---

## 6. Training Procedure

### 6.1 Complete Training Pipeline

```yaml
training_phases:
  phase_1:
    name: "Pre-tuning Pruning"
    epochs: "20 (GLUE tasks) / varies for others"
    objectives:
      - "Self-distillation loss"
      - "Supervised fine-tuning loss"
    pruning:
      schedule: "Cubic: γ_t = γ_T + (1-γ_T)(1-t/T)³"
      gradual: true
      mask_update_rate: 0.01
    tuning:
      initial_rank: 8
      adaptive: true
      top_half_selection: true
      
  phase_2:
    name: "Post-pruning Fine-tuning"
    epochs: "20 (GLUE) / 15 (Alpaca)"
    objectives:
      - "Supervised fine-tuning only"
    pruning: "Fixed at target sparsity"
    tuning:
      final_rank_increase: true

optimization:
  optimizer: "AdamW"
  learning_rate_schedule: "Linear warmup + cosine decay"
  gradient_clipping: "1.0"
  weight_decay: "0.01"
  
  task_specific:
    GLUE_small:
      lr: 2e-4
      batch_size: 32
      epochs: 40
      
    GLUE_big:
      lr: 2e-4
      batch_size: 32
      epochs: 40
      
    SQuAD:
      lr: 2e-4
      batch_size: 32
      epochs: 40
      
    CNN/DM:
      lr: 1e-4
      batch_size: 16
      epochs: 16
      
    Alpaca:
      lr: 1e-4
      batch_size: 32
      epochs: 15
```

### 6.2 Per-Step Training Loop

```yaml
step_procedure:
  1_sample_batch:
    description: "Sample batch from training data"
    output: "input_ids, attention_mask, labels"
    
  2_forward_pass:
    description: "Forward pass through model with APT adapters"
    operations:
      - "Compute hidden states through frozen LM"
      - "Apply APT adapter transformations"
      - "Use pruning masks to zero out pruned parameters"
      - "Calculate loss"
      
  3_cache_activations:
    description: "Cache activations for salience calculation"
    formula: "eH ← Σ |H|_{ij} (batch-summed)"
    
  4_backward_pass:
    description: "Standard backward pass"
    output: "Gradients for all parameters"
    
  5_calculate_salience:
    description: "Compute outlier-aware salience scores"
    operations:
      - "Calculate eS from activations and gradients"
      - "Add kurtosis term for outlier awareness"
      - "Update EMA of salience scores"
      
  6_update_masks:
    description: "Update pruning masks if in pruning phase"
    conditions:
      - "t < pruning_steps"
      - "target_sparsity not yet reached"
    operations:
      - "Binary search for blocks to prune"
      - "Gradually update masks (not instant)"
      
  7_add_tuning_params:
    description: "Increase ranks for salient layers if in AT phase"
    conditions:
      - "Need to recover performance"
      - "Within tuning budget Δ_t"
    operations:
      - "Select top-half salient layers"
      - "Initialize new parameters (Gaussian for W_A, zeros for W_B)"
      - "Reset optimizer state"
      
  8_optimizer_step:
    description: "Standard optimizer update"
    operations:
      - "Gradient clipping if needed"
      - "Parameter update"
      
  9_distillation:
    description: "Self-distillation (only in pruning phase)"
    conditions:
      - "Pruning phase active"
      - "μ > 0"
    operations:
      - "Sample teacher layers"
      - "Map to corresponding student layers"
      - "Compute distillation loss"
      - "Combined loss with μ weighting"
```

### 6.3 Self-Distillation Implementation

```yaml
distillation_details:
  teacher_selection:
    method: "Random layer sampling"
    reference: "Haidar et al., 2022 (RAIL-KD)"
    
  layer_mapping:
    function: "φ(i) = argmin_j ||H_i^t - H_j^s||"
    implementation: "Learned transformation Tr (LoRA)"
    initial: "Identity matrix"
    
  moving_weight_μ:
    schedule: "Linear from 0 to 1 during distillation epochs"
    purpose: "First fit to data, then distill knowledge"
    
loss_formula:
  layer_distill: |
    L_distill = Σ_{i=1}^{T} ||Tr(H_φ(i)^s) - H_i^t||²
  
  total: |
    L_total = μ · L_distill + (1-μ) · L_ft
```

---

## 7. Hyperparameters

### 7.1 Training Hyperparameters (Table 6)

```yaml
hyperparameters:

  # GLUE Small Tasks (MRPC, CoLA, RTE, STSB)
  GLUE_small:
    learning_rate: 2e-4
    batch_size: 32
    epochs: 40
    distill_epochs: 20
    warmup_steps: 100
    weight_decay: 0.01

  # GLUE Big Tasks (MNLI, SST2, QNLI, QQP)
  GLUE_big:
    learning_rate: 2e-4
    batch_size: 32
    epochs: 40
    distill_epochs: 20
    warmup_steps: 100
    weight_decay: 0.01

  # SQuAD
  SQuAD:
    learning_rate: 2e-4
    batch_size: 32
    epochs: 40
    distill_epochs: 20
    warmup_steps: 100
    weight_decay: 0.01

  # CNN/DM Summarization
  CNN_DM:
    learning_rate: 1e-4
    batch_size: 16
    epochs: 16
    distill_epochs: 6
    warmup_steps: 100
    weight_decay: 0.01

  # Alpaca Instruction Tuning (LLaMA)
  Alpaca:
    learning_rate: 1e-4
    batch_size: 32
    epochs: 15
    distill_epochs: 0  # No distillation for large models
    warmup_steps: 100
    weight_decay: 0.01
```

### 7.2 APT-Specific Hyperparameters

```yaml
APT_config:

  # APT Adapter Settings
  adapter:
    initial_rank: 8
    scaling_factor: 2.0
    max_rank: 256
    placement:
      small_models: ["q_proj", "v_proj", "ffn"]
      large_models: ["q_proj", "v_proj"]
      
  # Pruning Settings  
  pruning:
    target_sparsity:
      small_models: 0.6  # 60% sparsity
      large_models: 0.3  # 30% sparsity (70% remaining)
    schedule: "cubic"  # γ_t = γ_T + (1-γ_T)(1-t/T)³
    mask_update_rate: 0.01
    gradual_pruning: true
    
  # Salience Calculation
  salience:
    use_kurtosis: true
    ema_coefficient: 0.9  # β in Algorithm 1
    
  # Adaptive Tuning
  tuning:
    add_top_fraction: 0.5  # Top half of salient layers
    reset_optimizer: true  # Reset after parameter addition
    
  # Distillation
  distillation:
    moving_weight_schedule: "linear_0_to_1"
    layer_sample_count: "varies"
    teacher_mapping: "learned"
    transformation_init: "identity"
```

### 7.3 Model-Specific Configurations

```yaml
RoBERTa_base:
  hidden_dim: 768
  layers: 12
  attention_heads: 12
  head_dim: 64
  ffn_dim: 3072
  total_params: "~125M"
  
  APT_config:
    initial_rank: 8
    target_sparsity: 0.6
    ffn_adapter: true
    
T5_base:
  hidden_dim: 768
  encoder_layers: 12
  decoder_layers: 12
  attention_heads: 12
  head_dim: 64
  ffn_dim: 3072
  total_params: "~220M"
  
  APT_config:
    initial_rank: 8
    target_sparsity: 0.6
    ffn_adapter: true
    cross_attention_adapter: true
    
LLaMA2_7B:
  hidden_dim: 4096
  layers: 32
  attention_heads: 32
  head_dim: 128
  ffn_dim: 11008
  total_params: "~7B"
  
  APT_config:
    initial_rank: 8
    target_sparsity: 0.3
    ffn_adapter: false  # Memory constraint
    
LLaMA2_13B:
  hidden_dim: 5120
  layers: 40
  attention_heads: 40
  head_dim: 128
  ffn_dim: 13824
  total_params: "~13B"
  
  APT_config:
    initial_rank: 8
    target_sparsity: 0.3
    ffn_adapter: false
```

---

## 8. File Structure

### 8.1 Project Directory Structure

```
APT/
├── README.md
├── requirements.txt
├── setup.py
├── LICENSE
│
├── apt/                          # Main package
│   ├── __init__.py
│   │
│   ├── core/                     # Core components
│   │   ├── __init__.py
│   │   ├── apt_adapter.py        # APT adapter implementation
│   │   ├── salience.py           # Outlier-aware salience scoring
│   │   ├── block_selector.py     # Binary search block selection
│   │   └── self_distillation.py  # Self-distillation module
│   │
│   ├── models/                   # Model integrations
│   │   ├── __init__.py
│   │   ├── roberta_apt.py        # RoBERTa with APT
│   │   ├── t5_apt.py             # T5 with APT
│   │   └── llama_apt.py           # LLaMA with APT
│   │
│   ├── training/                  # Training utilities
│   │   ├── __init__.py
│   │   ├── trainer.py            # Main trainer
│   │   ├── pruning_scheduler.py  # Cubic pruning schedule
│   │   └── tuning_scheduler.py   # Adaptive tuning scheduler
│   │
│   └── utils/                    # Utilities
│       ├── __init__.py
│       ├── memory.py             # Memory tracking
│       └── metrics.py             # Evaluation metrics
│
├── examples/                     # Example scripts
│   ├── train_roberta_glue.py
│   ├── train_t5_summarization.py
│   └── train_llama_alpaca.py
│
├── configs/                      # Configuration files
│   ├── roberta_base.yaml
│   ├── t5_base.yaml
│   └── llama_7b.yaml
│
├── tests/                        # Unit tests
│   ├── test_adapter.py
│   ├── test_salience.py
│   └── test_training.py
│
└── scripts/                      # Utility scripts
    ├── evaluate.py
    └── export_model.py
```

### 8.2 Detailed File Specifications

#### 8.2.1 apt/core/apt_adapter.py

```python
# APT Adapter Module
# ===================

class APTAdapter(nn.Module):
    """
    APT Adapter based on LoRA with dynamic pruning masks and ranks.
    
    H_apt(X) = m_o ◦ (W + s·W_B W_A) X ◦ m_i
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        scaling: float = 2.0,
        target_sparsity: float = 0.0,
    ):
        # Initialize masks (1 = retained, 0 = pruned)
        self.input_mask = nn.Parameter(
            torch.ones(in_features), requires_grad=False
        )
        self.output_mask = nn.Parameter(
            torch.ones(out_features), requires_grad=False
        )
        
        # LoRA low-rank matrices
        self.W_A = nn.Parameter(torch.randn(rank, in_features))
        self.W_B = nn.Parameter(torch.zeros(out_features, rank))
        
        # Frozen original weight
        self.frozen_weight = None
        
        self.scaling = scaling
        self.rank = rank
        
    def set_frozen_weight(self, weight: nn.Parameter):
        """Set the frozen weight from the original layer."""
        self.frozen_weight = weight.data.clone()
        
    def apply_masks(self, x: torch.Tensor) -> torch.Tensor:
        """Apply input and output masks."""
        if self.input_mask is not None:
            x = x * self.input_mask.unsqueeze(0)
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with APT adaptation.
        
        Args:
            x: Input tensor [batch, seq, in_features]
            
        Returns:
            Adapted output [batch, seq, out_features]
        """
        # Apply input mask
        x = x * self.input_mask.unsqueeze(0)
        
        # Compute LoRA contribution
        lora_output = torch.matmul(
            x, 
            (self.W_B @ self.W_A).transpose(0, 1)
        )
        
        # Add frozen weight contribution
        frozen_output = torch.matmul(x, self.frozen_weight.t())
        
        # Combine and scale
        output = frozen_output + self.scaling * lora_output
        
        # Apply output mask
        output = output * self.output_mask.unsqueeze(0)
        
        return output
    
    def increase_rank(self, new_rank: int):
        """Dynamically increase the rank of the adapter."""
        if new_rank <= self.rank:
            return
            
        # Initialize new parameters
        new_W_A = nn.Parameter(
            torch.randn(new_rank, self.W_A.shape[1])
        )
        new_W_B = nn.Parameter(
            torch.zeros(self.W_B.shape[0], new_rank)
        )
        
        # Copy old parameters
        new_W_A.data[:self.rank] = self.W_A.data
        new_W_B.data[:, :self.rank] = self.W_B.data
        
        # Initialize new params
        nn.init.normal_(new_W_A.data[self.rank:], 0, 0.01)
        # W_B new params stay zeros (LoRA initialization)
        
        self.W_A = new_W_A
        self.W_B = new_W_B
        self.rank = new_rank
        
    def merge_parameters(self):
        """Merge LoRA into frozen weight for inference."""
        if self.frozen_weight is None:
            return
        # Merge and return new combined weight
        merged = self.frozen_weight + self.scaling * (self.W_B @ self.W_A)
        return merged * self.output_mask.unsqueeze(1)
    
    def get_parameter_count(self) -> dict:
        """Count parameters in adapter."""
        tuning_params = self.W_A.numel() + self.W_B.numel()
        return {
            "tuning": tuning_params,
            "pruned_in": (self.input_mask == 0).sum().item(),
            "pruned_out": (self.output_mask == 0).sum().item(),
        }
```

#### 8.2.2 apt/core/salience.py

```python
# Outlier-Aware Salience Scorer
# =============================

class OutlierAwareSalienceScorer:
    """
    Calculate salience scores considering both gradient-magnitude
    and kurtosis (outlier density) of activations.
    """
    
    def __init__(self, use_kurtosis: bool = True, ema_coef: float = 0.9):
        self.use_kurtosis = use_kurtosis
        self.ema_coef = ema_coef
        self.ema_salience = {}  # Exponential moving average
        
    def calculate_kurtosis(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calculate kurtosis of tensor.
        
        Kurtosis = E[(X - μ)⁴] / σ⁴
        """
        mean = x.mean()
        std = x.std() + 1e-8
        fourth_moment = ((x - mean) ** 4).mean()
        kurtosis = fourth_moment / (std ** 4)
        return kurtosis
        
    def calculate_activation_salience(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate compressed activation-based salience.
        
        eS = Σ|∂L/∂H| · Σ|H|
        """
        # Sum along batch and sequence dimensions
        grad_sum = gradients.abs().sum(dim=(0, 1))  # [d]
        act_sum = activations.abs().sum(dim=(0, 1))  # [d]
        
        return grad_sum * act_sum
        
    def calculate_outlier_aware_salience(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
        weight: torch.Tensor,
        layer_name: str,
    ) -> torch.Tensor:
        """
        Calculate final outlier-aware salience score.
        
        Ŝ = eS + √Kurt(O)
        """
        # Base salience
        eS = self.calculate_activation_salience(activations, gradients)
        
        if self.use_kurtosis:
            # Calculate kurtosis
            # O = W ◦ X^T (approximation)
            kurtosis = self.calculate_kurtosis(activations)
            outlier_term = kurtosis.sqrt()
            
            salience = eS + outlier_term
        else:
            salience = eS
            
        # Update EMA
        if layer_name in self.ema_salience:
            salience = (
                self.ema_coef * self.ema_salience[layer_name] +
                (1 - self.ema_coef) * salience
            )
        self.ema_salience[layer_name] = salience.detach()
        
        return salience
        
    def calculate_adapter_importance(
        self,
        adapter: APTAdapter,
        gradients_WB: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate importance score for APT adapter.
        
        I(H_apt) = Σ S(W_B)
        """
        return (adapter.W_B * gradients_WB).abs().sum()
```

#### 8.2.3 apt/core/block_selector.py

```python
# Pruning Block Selector
# ======================

class PruningBlockSelector:
    """
    Select blocks to prune using binary search on salience density.
    """
    
    def __init__(
        self,
        block_types: List[str] = ["head", "neuron", "dimension"],
        hidden_dim: int = 768,
    ):
        self.block_types = block_types
        self.hidden_dim = hidden_dim
        
    def calculate_block_density(
        self,
        block_type: str,
        block_size: int,
    ) -> int:
        """
        Calculate parameter count for a block type.
        
        - head: 4 * d_m * d_h
        - neuron: 2 * d_m
        - dimension: varies
        """
        if block_type == "head":
            return 4 * self.hidden_dim * (self.hidden_dim // 12)  # d_h = d_m / n_h
        elif block_type == "neuron":
            return 2 * self.hidden_dim
        elif block_type == "dimension":
            return block_size
        return block_size
        
    def calculate_salience_density(
        self,
        salience_scores: torch.Tensor,
        block_sizes: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate salience per parameter."""
        return salience_scores / (block_sizes + 1e-8)
        
    def binary_search_threshold(
        self,
        sorted_indices: torch.Tensor,
        densities: torch.Tensor,
        target_sparsity: float,
        total_params: int,
    ) -> int:
        """
        Binary search for number of blocks to retain.
        """
        n_blocks = len(sorted_indices)
        target_keep = int(n_blocks * (1 - target_sparsity))
        
        low, high = 0, n_blocks
        
        while low < high:
            mid = (low + high) // 2
            # Calculate params kept with top-mid blocks
            params_kept = densities[sorted_indices[:mid]].sum()
            
            if params_kept >= total_params * (1 - target_sparsity):
                high = mid
            else:
                low = mid + 1
                
        return low
        
    def select_blocks(
        self,
        salience_scores: Dict[str, torch.Tensor],
        target_sparsity: float,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Select blocks to prune and retain.
        
        Returns:
            retain_masks: Masks for blocks to retain
            prune_masks: Masks for blocks to prune
        """
        all_blocks = []
        all_saliences = []
        all_sizes = []
        all_types = []
        
        for layer_name, scores in salience_scores.items():
            for block_idx, score in enumerate(scores):
                all_blocks.append((layer_name, block_idx))
                all_saliences.append(score)
                all_types.append(self._get_block_type(layer_name))
                all_sizes.append(self._get_block_size(layer_name, block_idx))
                
        # Convert to tensors
        saliences = torch.stack(all_saliences)
        sizes = torch.tensor(all_sizes)
        
        # Calculate densities
        densities = saliences / (sizes.float() + 1e-8)
        
        # Sort by density
        sorted_indices = torch.argsort(densities, descending=True)
        
        # Binary search for threshold
        threshold_idx = self.binary_search_threshold(
            sorted_indices, densities, target_sparsity, sizes.sum()
        )
        
        # Create masks
        retain_masks = {}
        prune_masks = {}
        
        for layer_name in salience_scores:
            n_blocks = len(salience_scores[layer_name])
            retain_masks[layer_name] = torch.ones(n_blocks)
            prune_masks[layer_name] = torch.zeros(n_blocks)
            
        for idx in sorted_indices[:threshold_idx]:
            layer_name, block_idx = all_blocks[idx]
            retain_masks[layer_name][block_idx] = 0
            prune_masks[layer_name][block_idx] = 1
            
        return retain_masks, prune_masks
```

#### 8.2.4 apt/training/trainer.py

```python
# APT Trainer
# ===========

class APTTrainer:
    """
    Main trainer for APT fine-tuning.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: APTConfig,
        train_loader: DataLoader,
        eval_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
    ):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        
        # Initialize APT components
        self.salience_scorer = OutlierAwareSalienceScorer(
            use_kurtosis=config.use_kurtosis,
            ema_coef=config.ema_coefficient,
        )
        self.block_selector = PruningBlockSelector(
            hidden_dim=config.hidden_dim,
        )
        
        # Training state
        self.current_step = 0
        self.current_sparsity = 0.0
        self.current_tuning_budget = config.initial_tuning_budget
        
        # Distillation
        if config.use_distillation:
            self.distillation = SelfDistillation(config)
            
    def calculate_cubic_schedule(self, step: int, total: int) -> float:
        """
        Calculate target sparsity at current step.
        
        γ_t = γ_T + (1 - γ_T)(1 - t/T)³
        """
        t_ratio = step / total
        return (
            self.config.target_sparsity +
            (1 - self.config.target_sparsity) * (1 - t_ratio) ** 3
        )
        
    def training_step(self, batch: dict) -> dict:
        """Single training step."""
        inputs = batch["input_ids"]
        labels = batch["labels"]
        attention_mask = batch["attention_mask"]
        
        # Forward pass
        outputs = self.model(
            inputs,
            attention_mask=attention_mask,
            use_apt=True,
        )
        
        # Calculate losses
        task_loss = self.criterion(outputs.logits, labels)
        
        losses = {"task": task_loss}
        total_loss = task_loss
        
        # Self-distillation (pruning phase only)
        if self.config.use_distillation and self.current_step < self.config.distill_steps:
            distill_loss = self.distillation.compute_loss(
                student_outputs=outputs,
                step=self.current_step,
            )
            losses["distill"] = distill_loss
            mu = self.distillation.get_mu(self.current_step)
            total_loss = mu * distill_loss + (1 - mu) * task_loss
            
        # Backward pass
        total_loss.backward()
        
        # Calculate salience (for pruning decisions)
        salience = self.salience_scorer.calculate_model_salience(
            self.model, inputs, attention_mask, labels
        )
        
        # Update pruning masks (if in pruning phase)
        if self.current_step < self.config.pruning_steps:
            target_sparsity = self.calculate_cubic_schedule(
                self.current_step, self.config.pruning_steps
            )
            self.update_pruning_masks(salience, target_sparsity)
            
        # Adaptive tuning (add parameters to salient layers)
        if self.current_step in self.config.tuning_adjustment_steps:
            self.adaptive_tuning(salience)
            
        # Optimizer step
        self.optimizer.step()
        self.optimizer.zero_grad()
        
        self.current_step += 1
        
        return losses
        
    def update_pruning_masks(
        self,
        salience: Dict[str, torch.Tensor],
        target_sparsity: float,
    ):
        """Update pruning masks based on salience."""
        retain_masks, prune_masks = self.block_selector.select_blocks(
            salience, target_sparsity
        )
        
        for layer_name, mask in retain_masks.items():
            adapter = self.model.get_apt_adapter(layer_name)
            
            if "input" in mask.keys():
                # Gradual update
                adapter.input_mask.data = torch.clamp(
                    adapter.input_mask.data + self.config.mask_update_rate,
                    0, 1
                )
            if "output" in mask.keys():
                adapter.output_mask.data = torch.clamp(
                    adapter.output_mask.data - self.config.mask_update_rate,
                    0, 1
                )
                
    def adaptive_tuning(self, salience: Dict[str, torch.Tensor]):
        """Add tuning parameters to salient layers."""
        # Calculate adapter importances
        importances = {}
        for layer_name, score in salience.items():
            if "apt_adapter" in layer_name:
                importances[layer_name] = self.salience_scorer.calculate_adapter_importance(
                    self.model.get_apt_adapter(layer_name),
                    score,
                )
                
        # Sort and select top half
        sorted_layers = sorted(importances.items(), key=lambda x: x[1], reverse=True)
        top_half = sorted_layers[:len(sorted_layers)//2]
        
        # Calculate new rank
        current_rank = self.config.initial_rank
        new_rank = int(current_rank * self.current_tuning_budget / self.config.initial_tuning_budget)
        
        # Increase rank for selected layers
        for layer_name, _ in top_half:
            adapter = self.model.get_apt_adapter(layer_name)
            if new_rank > adapter.rank:
                adapter.increase_rank(new_rank)
                
        # Update tuning budget
        self.current_tuning_budget *= self.config.tuning_growth_rate
        
        # Reset optimizer
        self.optimizer = self._create_optimizer()
        
    def train(self):
        """Main training loop."""
        for epoch in range(self.config.num_epochs):
            self.model.train()
            
            for batch in self.train_loader:
                losses = self.training_step(batch)
                
                if self.current_step % self.config.log_interval == 0:
                    self.log_metrics(losses)
                    
                if self.current_step % self.config.eval_interval == 0:
                    self.evaluate()
```

---

## 9. Implementation Roadmap

### 9.1 Phase 1: Core Components (Week 1-2)

```yaml
week_1:
  tasks:
    - name: "Setup project structure"
      files: ["setup.py", "apt/__init__.py", "requirements.txt"]
      deliverables: "Project scaffold with dependencies"
      
    - name: "Implement APT Adapter"
      files: ["apt/core/apt_adapter.py"]
      details:
        - "Binary pruning masks (input/output)"
        - "LoRA low-rank matrices (W_A, W_B)"
        - "Dynamic rank increase method"
        - "Parameter merge for inference"
        
    - name: "Implement forward/backward"
      files: ["tests/test_adapter.py"]
      verification:
        - "Output matches LoRA when masks=1"
        - "Pruning masks zero out correct dimensions"
        - "Rank increase preserves output"

week_2:
  tasks:
    - name: "Implement Salience Scorer"
      files: ["apt/core/salience.py"]
      details:
        - "Activation compression (batch-sum)"
        - "Gradient computation"
        - "Kurtosis calculation"
        - "EMA smoothing"
        
    - name: "Implement Block Selector"
      files: ["apt/core/block_selector.py"]
      details:
        - "Block type classification"
        - "Salience density calculation"
        - "Binary search algorithm"
        - "Mask update logic"
        
    - name: "Unit tests"
      files: ["tests/test_salience.py", "tests/test_block_selector.py"]
      verification:
        - "Salience scores are valid tensors"
        - "Binary search finds correct threshold"
        - "Masks update correctly"
```

### 9.2 Phase 2: Model Integration (Week 3-4)

```yaml
week_3:
  tasks:
    - name: "RoBERTa + APT"
      files: ["apt/models/roberta_apt.py"]
      details:
        - "Insert APT adapters in Q, V, FFN"
        - "Hook salience computation"
        - "Handle mask propagation"
        
    - name: "T5 + APT"
      files: ["apt/models/t5_apt.py"]
      details:
        - "Insert adapters in encoder/decoder"
        - "Cross-attention adapter support"
        - "Gated FFN handling"
        
    - name: "Integration tests"
      files: ["tests/test_model_integration.py"]
      verification:
        - "Models forward without errors"
        - "Pruning masks affect computation"
        - "Rank increase works"

week_4:
  tasks:
    - name: "LLaMA + APT"
      files: ["apt/models/llama_apt.py"]
      details:
        - "Insert Q, V adapters only (memory)"
        - "RMSNorm handling"
        - "No FFN adapters for large models"
        
    - name: "Self-Distillation Module"
      files: ["apt/core/self_distillation.py"]
      details:
        - "Teacher-student architecture"
        - "Layer mapping function"
        - "μ scheduling"
        
    - name: "Memory tracking"
      files: ["apt/utils/memory.py"]
      verification:
        - "Matches expected memory footprints"
```

### 9.3 Phase 3: Training Pipeline (Week 5-6)

```yaml
week_5:
  tasks:
    - name: "APT Trainer"
      files: ["apt/training/trainer.py"]
      details:
        - "Main training loop"
        - "Cubic pruning schedule"
        - "Adaptive tuning scheduler"
        - "Distillation integration"
        
    - name: "Checkpoint management"
      files: ["apt/training/checkpoint.py"]
      details:
        - "Save/load APT adapters"
        - "Save/load masks"
        - "Optimizer state handling"
        
    - name: "Training script examples"
      files: ["examples/train_roberta_glue.py"]
      verification:
        - "Train on SST-2"
        - "Achieve >94% accuracy"
        - "Pruning 60% works"

week_6:
  tasks:
    - name: "T5 summarization training"
      files: ["examples/train_t5_summarization.py"]
      verification:
        - "Train on CNN/DM"
        - "Achieve reasonable ROUGE scores"
        
    - name: "LLaMA instruction tuning"
      files: ["examples/train_llama_alpaca.py"]
      verification:
        - "Train on Alpaca dataset"
        - "Fit in 24GB GPU memory"
        - "70% parameters remaining"
        
    - name: "Full benchmark evaluation"
      files: ["scripts/evaluate.py"]
      details:
        - "GLUE benchmark"
        - "Open LLM Leaderboard"
        - "Efficiency metrics"
```

### 9.4 Phase 4: Verification & Optimization (Week 7-8)

```yaml
week_7:
  tasks:
    - name: "Reproduce paper results"
      targets:
        - "RoBERTa 60% sparsity: 98% performance"
        - "T5 60% sparsity: 98% performance"
        - "LLaMA 30% sparsity: 86.4% performance"
        
    - name: "Verify efficiency metrics"
      targets:
        - "8× training speedup (RoBERTa)"
        - "70% training memory (LLaMA)"
        - "78.1% inference memory (RoBERTa)"
        
    - name: "Debug any discrepancies"
      files: ["debug_logs/"]
      action: "Compare intermediate results"

week_8:
  tasks:
    - name: "Performance optimization"
      if_needed:
        - "Memory profiling"
        - "CUDA kernels"
        - "Batch size tuning"
        
    - name: "Documentation"
      files: ["README.md", "docs/"]
      details:
        - "API documentation"
        - "Usage examples"
        - "Configuration guide"
        
    - name: "Final testing"
      verification:
        - "All tests pass"
        - "Reproduce paper results"
        - "Clean code"
```

---

## 10. Verification Checklist

### 10.1 Component Verification

```yaml
✓ APT Adapter:
  □ Forward pass matches LoRA when masks=1
  □ Input mask zeros correct dimensions
  □ Output mask zeros correct dimensions
  □ Rank increase preserves layer output
  □ Merge produces valid weight matrix
  
✓ Salience Scorer:
  □ Kurtosis calculation correct
  □ EMA smoothing works
  □ Activation compression reduces memory
  □ Block-level scores aggregate correctly
  
✓ Block Selector:
  □ Binary search finds correct threshold
  □ Salience density sorting works
  □ Mask updates are gradual (not instant)
  □ Constraint satisfaction verified
  
✓ Self-Distillation:
  □ Teacher shares parameters
  □ Layer mapping works
  □ μ schedule linear 0→1
  □ Loss combination correct
```

### 10.2 Training Verification

```yaml
✓ Pruning:
  □ Cubic schedule correct
  □ Final sparsity matches target
  □ Gradual mask updates
  □ No training instability
  
✓ Adaptive Tuning:
  □ Top-half layer selection
  □ Rank increase formula correct
  □ New parameters initialized correctly
  □ Optimizer reset works
  
✓ Distillation:
  □ No extra teacher memory
  □ Knowledge transfer effective
  □ Performance recovery
```

### 10.3 Final Results Verification

```yaml
RoBERTa-base (60% sparsity):
  □ SST-2 accuracy ≥ 94.5%
  □ MNLI accuracy ≥ 86.4%
  □ Training time ≤ 8× baseline
  □ Inference memory ≤ 78.1%
  
T5-base (60% sparsity):
  □ SST-2 accuracy ≥ 95.0%
  □ ROUGE scores competitive
  □ Training time ≤ 8× baseline
  
LLaMA2-7B (30% sparsity):
  □ Average Open LLM ≥ 50.0%
  □ Training memory ≤ 75.8% of LoRA
  □ Inference memory ≤ 67.2% of LoRA
```

---

## Appendix A: Key Implementation Notes

### A.1 Mask Gradual Update

```python
# DO NOT set masks to 0/1 instantly
# Use gradual update for training stability

# For retention mask:
m_new = min(1.0, m_old + alpha)

# For pruning mask:
m_new = max(0.0, m_old - alpha)
```

### A.2 Kurtosis Calculation

```python
def kurtosis(x):
    """Kurtosis measures the density of outliers."""
    mean = x.mean()
    std = x.std() + 1e-8
    fourth_moment = ((x - mean) ** 4).mean()
    return fourth_moment / (std ** 4)
```

### A.3 LoRA Initialization After Rank Increase

```python
def increase_rank(adapter, new_rank):
    # Copy old parameters
    old_W_A, old_W_B = adapter.W_A, adapter.W_B
    
    # Create new parameters
    new_W_A = nn.Parameter(torch.randn(new_rank, adapter.W_A.shape[1]))
    new_W_B = nn.Parameter(torch.zeros(adapter.W_B.shape[0], new_rank))
    
    # Copy and initialize
    new_W_A.data[:adapter.rank] = old_W_A.data
    new_W_B.data[:, :adapter.rank] = old_W_B.data
    
    nn.init.normal_(new_W_A.data[adapter.rank:], 0, 0.01)  # Gaussian
    # W_B new part stays zeros (LoRA convention)
```

### A.4 T5 FFN Gating

```python
# T5 FFN has gate, up, down projections
# Count layers as 3 instead of 2
FFN_layers = ["gate_proj", "up_proj", "down_proj"]
```

---

## Appendix B: Expected Memory Footprints

```yaml
RoBERTa-base:
  Full Fine-tune: ~2.7 GB
  LoRA: ~1.6 GB
  APT (60% sparse): ~1.9 GB
  
T5-base:
  Full Fine-tune: ~7.2 GB
  LoRA: ~4.5 GB
  APT (60% sparse): ~5.3 GB
  
LLaMA2-7B:
  LoRA: ~32.2 GB
  APT (30% sparse): ~24.4 GB
  LLMPruner: ~23.4 GB
```

---

## Appendix C: Alternative Configurations

### C.1 Lower Memory Configuration

```yaml
low_memory_config:
  batch_size: 16
  gradient_accumulation: 4
  no_distillation: true
  ffn_adapter: false
  initial_rank: 4
```

### C.2 Higher Performance Configuration

```yaml
high_performance_config:
  batch_size: 64
  initial_rank: 16
  distillation: true
  distill_epochs: 30
  ffn_adapter: true
```

---

*Document Version: 1.0*
*Paper Reference: Zhao et al., "APT: Adaptive Pruning and Tuning Pretrained Language Models for Efficient Training and Inference", ICML 2024*
