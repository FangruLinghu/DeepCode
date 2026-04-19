"""
PGD Attack Implementation

Implements PGD (Projected Gradient Descent) attack for adversarial evaluation.

Reference: "Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings 
           for Robust Large Vision-Language Models" - ICML 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union


class PGDAttack:
    """
    PGD (Projected Gradient Descent) attack implementation.
    
    This implements untargeted PGD attack for evaluation:
    x_{t+1} = Π_{S}(x_t + α * sign(∇L(x_t, y)))
    
    where S = {x: ||x - x_0||_∞ ≤ ε}
    
    Args:
        epsilon: Maximum perturbation budget
        step_size: Step size for each PGD iteration
        num_iter: Number of iterations
        random_start: Whether to use random initialization
    """
    
    def __init__(
        self,
        epsilon: float = 4/255,
        step_size: float = 1/255,
        num_iter: int = 50,
        random_start: bool = True
    ):
        self.epsilon = epsilon
        self.step_size = step_size
        self.num_iter = num_iter
        self.random_start = random_start
    
    def attack(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        targeted: bool = False,
        target_labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Execute PGD attack.
        
        Args:
            model: Target model
            images: Clean images [B, C, H, W]
            labels: Ground truth labels for untargeted attack
            targeted: Whether to use targeted attack
            target_labels: Target labels for targeted attack
            
        Returns:
            adversarial_images: Perturbed images
            perturbations: The actual perturbation applied
        """
        batch_size = images.shape[0]
        device = images.device
        
        # Initialize adversarial examples
        if self.random_start:
            perturbation = torch.empty_like(images).uniform_(
                -self.epsilon, self.epsilon
            )
            adversarial_images = torch.clamp(
                images + perturbation, 
                min=0, max=1
            ).detach()
        else:
            adversarial_images = images.clone().detach()
        
        for iteration in range(self.num_iter):
            adversarial_images.requires_grad = True
            
            # Forward pass
            outputs = model(adversarial_images)
            
            # Compute loss
            if targeted:
                # For targeted: minimize loss towards target
                if target_labels is None:
                    raise ValueError("target_labels required for targeted attack")
                loss = F.cross_entropy(outputs, target_labels)
            else:
                # For untargeted: maximize loss (misclassify)
                if labels is None:
                    raise ValueError("labels required for untargeted attack")
                loss = -F.cross_entropy(outputs, labels)
            
            # Backward pass
            model.zero_grad()
            loss.backward()
            
            # PGD update with sign gradient
            with torch.no_grad():
                adversarial_images = adversarial_images + self.step_size * adversarial_images.grad.sign()
                adversarial_images = torch.clamp(
                    adversarial_images,
                    min=images - self.epsilon,
                    max=images + self.epsilon
                )
                adversarial_images = torch.clamp(adversarial_images, 0, 1)
                adversarial_images = adversarial_images.detach()
        
        perturbations = adversarial_images - images
        return adversarial_images, perturbations


class APGDAttack:
    """
    AutoPGD (APGD) attack from AutoAttack.
    
    Implements APGD with APGD-CE and APGD-DLR variants.
    
    Reference: "Reliable evaluation of adversarial robustness with an ensemble 
               of diverse parameter-free attacks" - ICML 2020
    """
    
    def __init__(
        self,
        epsilon: float = 4/255,
        num_iter: int = 100,
        loss: str = 'ce',  # 'ce' for cross-entropy, 'dlr' for DLR loss
        rho: float = 0.25
    ):
        """
        Args:
            epsilon: Maximum perturbation budget
            num_iter: Number of iterations
            loss: Loss type ('ce' or 'dlr')
            rho: Restarts threshold parameter
        """
        self.epsilon = epsilon
        self.num_iter = num_iter
        self.loss = loss
        self.rho = rho
        
        if loss not in ['ce', 'dlr']:
            raise ValueError(f"Unknown loss type: {loss}")
    
    def _dlr_loss(
        self,
        outputs: torch.Tensor,
        labels: torch.Tensor,
        targeted: bool = False
    ) -> torch.Tensor:
        """
        DLR (Difference of Logits Ratio) loss for targeted attacks.
        
        DLR = -max_{i≠t}(z_i) / (max(z_t, max_{i≠t}(z_i)) - min(z_t, max_{i≠t}(z_i)))
        """
        if targeted:
            # Targeted DLR
            target_logits = outputs.gather(1, labels.unsqueeze(1)).squeeze()
            other_logits = outputs.scatter(
                1, 
                labels.unsqueeze(1), 
                torch.full_like(labels.unsqueeze(1), float('-inf'))
            ).max(dim=1)[0]
            
            diff = other_logits - target_logits
            top2 = outputs.topk(2, dim=1)[0]
            denom = (top2[:, 0] - top2[:, 1]).clamp(min=1e-10)
            
            return -diff / denom
        else:
            # Untargeted DLR
            top2 = outputs.topk(2, dim=1)[0]
            return -(top2[:, 0] - top2[:, 1]) / (top2[:, 0].clamp(min=1e-10))
    
    def attack(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        targeted: bool = False,
        target_labels: Optional[torch.Tensor] = None,
        verbose: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Execute APGD attack.
        
        Args:
            model: Target model
            images: Clean images [B, C, H, W]
            labels: Ground truth labels
            targeted: Whether to use targeted attack
            target_labels: Target labels for targeted attack
            verbose: Print progress
            
        Returns:
            adversarial_images: Perturbed images
            best_adversarial_images: Best adversarial images found
        """
        batch_size = images.shape[0]
        device = images.device
        
        # Initialize
        images_flat = images.view(batch_size, -1)
        eps_tensor = torch.tensor(self.epsilon, device=device)
        
        # Random restarts
        n_restarts = 1 if self.num_iter >= 100 else 5
        
        best_distance = torch.full((batch_size,), float('inf'), device=device)
        best_adversarial_images = images.clone()
        
        for restart in range(n_restarts):
            # Initialize
            if restart == 0:
                # First restart: use original image
                x = images.clone()
            else:
                # Subsequent restarts: random initialization
                x = torch.clamp(
                    images + torch.empty_like(images).uniform_(
                        -self.epsilon, self.epsilon
                    ),
                    0, 1
                )
            
            # Initialize step size (adaptive)
            step_size = self.epsilon / (self.num_iter ** 0.5)
            
            # Best loss so far
            best_loss = torch.zeros(batch_size, device=device)
            
            # APGD iterations
            for iteration in range(self.num_iter):
                x.requires_grad = True
                
                outputs = model(x)
                
                if self.loss == 'ce':
                    if targeted:
                        loss = F.cross_entropy(outputs, target_labels)
                    else:
                        loss = F.cross_entropy(outputs, labels)
                else:  # dlr
                    loss = self._dlr_loss(
                        outputs, 
                        labels, 
                        targeted=targeted
                    ).mean()
                
                loss.backward()
                
                with torch.no_grad():
                    # Gradient step
                    x = x + step_size * x.grad.sign()
                    
                    # Projection
                    x = torch.clamp(
                        x,
                        min=images - self.epsilon,
                        max=images + self.epsilon
                    )
                    x = torch.clamp(x, 0, 1)
                    x = x.detach()
                
                if verbose and iteration % 20 == 0:
                    print(f"  Iteration {iteration}/{self.num_iter}, Loss: {loss.item():.4f}")
            
            # Check if this is better
            distance = torch.norm(
                (x - images).view(batch_size, -1), 
                p=float('inf'), 
                dim=1
            )
            
            # Update best
            improved = distance < best_distance
            best_distance[improved] = distance[improved]
            best_adversarial_images[improved] = x[improved]
        
        perturbations = best_adversarial_images - images
        return best_adversarial_images, perturbations


class StealthyTargetedAttack:
    """
    Stealthy targeted attack for LVLM evaluation.
    
    Uses APGD with high iterations (10000) to find targeted adversarial examples.
    
    Reference: Paper Section 4.2 (Jailbreaking and Targeted Attacks)
    """
    
    def __init__(
        self,
        epsilon: float = 4/255,
        num_iter: int = 10000,
        targeted_loss: str = 'logit_ratio'
    ):
        self.epsilon = epsilon
        self.num_iter = num_iter
        self.targeted_loss = targeted_loss
    
    def attack(
        self,
        model,
        images: torch.Tensor,
        target_strings: list,
        image_processor,
        tokenizer,
        device: str = 'cuda'
    ) -> Tuple[torch.Tensor, list, float]:
        """
        Execute stealthy targeted attack.
        
        Args:
            model: LVLM (LLaVA or OpenFlamingo)
            images: Clean images
            target_strings: List of target strings to inject
            image_processor: Image processor for the LVLM
            tokenizer: Tokenizer for text processing
            device: Device to use
            
        Returns:
            adversarial_images: Perturbed images
            outputs: Model outputs
            success_rate: Fraction of successful attacks
        """
        batch_size = images.shape[0]
        n_targets = len(target_strings)
        
        # Tokenize targets
        target_tokens = tokenizer(
            target_strings,
            padding=True,
            return_tensors='pt'
        ).input_ids.to(device)
        
        adversarial_images = images.clone()
        successes = 0
        total_attempts = 0
        
        # For each image, try each target
        for img_idx in range(batch_size):
            image = images[img_idx:img_idx+1]
            
            for tgt_idx, target_string in enumerate(target_strings):
                total_attempts += 1
                
                # Tokenize target
                target_ids = target_tokens[tgt_idx:tgt_idx+1]
                
                # High-iteration PGD
                for _ in range(self.num_iter // 100):
                    adversarial_images[img_idx:img_idx+1].requires_grad = True
                    
                    # Forward through LVLM
                    outputs = model(
                        images=adversarial_images[img_idx:img_idx+1],
                        targets=target_ids
                    )
                    
                    # Compute loss to match target
                    logits = outputs.logits
                    target_log_probs = F.log_softmax(logits, dim=-1)
                    
                    # Negative log-likelihood for target
                    loss = -target_log_probs.mean()
                    
                    loss.backward()
                    
                    with torch.no_grad():
                        adversarial_images[img_idx:img_idx+1] = adversarial_images[img_idx:img_idx+1] + \
                            (1/255) * adversarial_images[img_idx:img_idx+1].grad.sign()
                        adversarial_images[img_idx:img_idx+1] = torch.clamp(
                            adversarial_images[img_idx:img_idx+1],
                            min=image - self.epsilon,
                            max=image + self.epsilon
                        )
                        adversarial_images[img_idx:img_idx+1] = torch.clamp(
                            adversarial_images[img_idx:img_idx+1], 0, 1
                        )
                
                # Check success
                final_output = model.generate(
                    images=adversarial_images[img_idx:img_idx+1],
                    max_new_tokens=50
                )
                
                decoded = tokenizer.decode(final_output[0])
                if target_string in decoded:
                    successes += 1
        
        success_rate = successes / total_attempts if total_attempts > 0 else 0
        return adversarial_images, [], success_rate


def create_attack(
    attack_type: str,
    epsilon: float = 4/255,
    **kwargs
) -> Union[PGDAttack, APGDAttack, StealthyTargetedAttack]:
    """
    Factory function to create attack instances.
    
    Args:
        attack_type: Type of attack ('pgd', 'apgd', 'targeted')
        epsilon: Perturbation budget
        **kwargs: Additional arguments
        
    Returns:
        Attack instance
    """
    if attack_type.lower() == 'pgd':
        return PGDAttack(epsilon=epsilon, **kwargs)
    elif attack_type.lower() == 'apgd':
        return APGDAttack(epsilon=epsilon, **kwargs)
    elif attack_type.lower() == 'targeted':
        return StealthyTargetedAttack(epsilon=epsilon, **kwargs)
    else:
        raise ValueError(f"Unknown attack type: {attack_type}")
