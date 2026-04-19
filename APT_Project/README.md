# APT: Adaptive Pruning and Tuning
# Efficient Training and Inference for Pretrained Language Models

```
apt/
├── core/                  # Core components
│   ├── apt_adapter.py     # APT adapter with dynamic masks and ranks
│   ├── salience.py        # Outlier-aware salience scoring
│   ├── block_selector.py  # Binary search block selection
│   └── self_distillation.py # Self-distillation module
│
├── models/                # Model integrations
│   ├── roberta_apt.py     # RoBERTa with APT
│   ├── t5_apt.py          # T5 with APT
│   └── llama_apt.py       # LLaMA with APT
│
├── training/              # Training utilities
│   ├── trainer.py         # Main trainer
│   └── schedulers.py      # Pruning and tuning schedulers
│
└── utils/                # Utilities
    ├── memory.py          # Memory tracking
    └── metrics.py         # Evaluation metrics
```

## Quick Start

```python
from apt.models.roberta_apt import RobertaAPTModel
from apt.training.trainer import APTTrainer
from apt.core import APTConfig

config = APTConfig(
    model_name="roberta-base",
    target_sparsity=0.6,
    initial_rank=8,
)

model = RobertaAPTModel.from_pretrained("roberta-base", config)
trainer = APTTrainer(model, config)

trainer.train()
```

## Features

- **Adaptive Pruning**: Dynamically removes task-irrelevant parameters
- **Adaptive Tuning**: Adds tuning parameters to salient layers
- **Self-Distillation**: Knowledge transfer without extra teacher overhead
- **Memory Efficient**: Up to 70% memory reduction for large models
