"""
Learning Rate Schedulers for FARE Training

Implements cosine annealing with linear warmup as specified in the paper.

Reference: "Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings 
           for Robust Large Vision-Language Models" - ICML 2024
"""

import math
import torch
from torch.optim.lr_scheduler import _LRScheduler
from typing import Optional


class CosineAnnealingWarmupLR(_LRScheduler):
    """
    Cosine Annealing Learning Rate Schedule with Linear Warmup.
    
    Schedule:
    - 0 to warmup_steps: Linear increase from 0 to base LR
    - warmup_steps to total_steps: Cosine decay from base LR to min_lr
    
    Key parameters from the paper:
    - warmup_ratio: 0.07 (7% of total steps)
    - final_lr_ratio: 0 (decays to 0)
    
    Args:
        optimizer: PyTorch optimizer
        warmup_steps: Number of warmup steps
        total_steps: Total number of training steps
        warmup_ratio: Alternative to warmup_steps (fraction of total_steps)
        min_lr: Minimum learning rate after decay
        last_epoch: Last epoch index
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: Optional[int] = None,
        total_steps: Optional[int] = None,
        warmup_ratio: float = 0.07,
        min_lr: float = 0.0,
        last_epoch: int = -1
    ):
        # Validate inputs
        if warmup_steps is None and total_steps is None:
            raise ValueError("Either warmup_steps or total_steps must be provided")
        
        self.total_steps = total_steps if total_steps is not None else warmup_steps // warmup_ratio
        self.warmup_steps = warmup_steps if warmup_steps is not None else int(self.total_steps * warmup_ratio)
        self.min_lr = min_lr
        self.warmup_ratio = warmup_ratio
        
        # Store base learning rates
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        """Calculate learning rate for current step."""
        if self.last_epoch < self.warmup_steps:
            # Linear warmup phase
            if self.warmup_steps == 0:
                return self.base_lrs
            progress = self.last_epoch / self.warmup_steps
            return [base_lr * progress for base_lr in self.base_lrs]
        else:
            # Cosine decay phase
            if self.last_epoch >= self.total_steps:
                return [self.min_lr for _ in self.base_lrs]
            
            progress = (self.last_epoch - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            # Cosine decay: 0.5 * (1 + cos(π * progress))
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return [
                self.min_lr + (base_lr - self.min_lr) * cosine_decay
                for base_lr in self.base_lrs
            ]
    
    def state_dict(self):
        """Return state dictionary for checkpointing."""
        state = super().state_dict()
        state.update({
            'total_steps': self.total_steps,
            'warmup_steps': self.warmup_steps,
            'min_lr': self.min_lr,
            'warmup_ratio': self.warmup_ratio
        })
        return state
    
    def load_state_dict(self, state_dict):
        """Load state dictionary from checkpoint."""
        self.total_steps = state_dict.pop('total_steps', self.total_steps)
        self.warmup_steps = state_dict.pop('warmup_steps', self.warmup_steps)
        self.min_lr = state_dict.pop('min_lr', self.min_lr)
        self.warmup_ratio = state_dict.pop('warmup_ratio', self.warmup_ratio)
        super().load_state_dict(state_dict)


class WarmupLinearSchedule:
    """
    Alternative: Linear warmup followed by linear decay.
    
    This can be used as a simpler alternative to cosine annealing.
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 0.0
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.current_step = 0
    
    def step(self):
        """Update learning rate."""
        if self.current_step < self.warmup_steps:
            # Linear warmup
            scale = self.current_step / self.warmup_steps
        elif self.current_step >= self.total_steps:
            # Past end of schedule
            scale = 0
        else:
            # Linear decay
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            scale = 1 - progress
        
        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            param_group['lr'] = max(self.min_lr, base_lr * scale)
        
        self.current_step += 1
    
    def get_last_lr(self):
        """Return current learning rate."""
        return [group['lr'] for group in self.optimizer.param_groups]


class ExponentialWarmupDecay:
    """
    Exponential decay schedule with warmup.
    
    lr = base_lr * decay_rate ^ (current_step - warmup_steps)
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        decay_rate: float = 0.95,
        min_lr: float = 1e-7
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.decay_rate = decay_rate
        self.min_lr = min_lr
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.current_step = 0
    
    def step(self):
        """Update learning rate."""
        if self.current_step < self.warmup_steps:
            # Linear warmup
            scale = self.current_step / self.warmup_steps
        else:
            # Exponential decay
            scale = self.decay_rate ** (self.current_step - self.warmup_steps)
        
        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            param_group['lr'] = max(self.min_lr, base_lr * scale)
        
        self.current_step += 1
    
    def get_last_lr(self):
        """Return current learning rate."""
        return [group['lr'] for group in self.optimizer.param_groups]


def get_scheduler(
    scheduler_type: str,
    optimizer: torch.optim.Optimizer,
    total_steps: Optional[int] = None,
    warmup_steps: Optional[int] = None,
    warmup_ratio: float = 0.07,
    **kwargs
) -> _LRScheduler:
    """
    Factory function to create schedulers.
    
    Args:
        scheduler_type: Type of scheduler ('cosine_warmup', 'linear_warmup', 'exponential')
        optimizer: PyTorch optimizer
        total_steps: Total number of training steps
        warmup_steps: Number of warmup steps
        warmup_ratio: Fraction of total steps for warmup
        **kwargs: Additional arguments
        
    Returns:
        Scheduler instance
    """
    if scheduler_type.lower() == 'cosine_warmup' or scheduler_type.lower() == 'cosine':
        if warmup_steps is None:
            warmup_steps = int(total_steps * warmup_ratio)
        return CosineAnnealingWarmupLR(
            optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            **kwargs
        )
    elif scheduler_type.lower() == 'linear_warmup':
        return WarmupLinearSchedule(
            optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            **kwargs
        )
    elif scheduler_type.lower() == 'exponential':
        return ExponentialWarmupDecay(
            optimizer,
            warmup_steps=warmup_steps,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")


def compute_warmup_steps(total_steps: int, warmup_ratio: float = 0.07) -> int:
    """
    Compute number of warmup steps from ratio.
    
    Args:
        total_steps: Total number of training steps
        warmup_ratio: Fraction of total steps for warmup (default: 0.07)
        
    Returns:
        Number of warmup steps
    """
    return int(total_steps * warmup_ratio)
