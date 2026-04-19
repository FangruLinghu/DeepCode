"""
FARE Loss Implementation

L_FARE(ϕ, x) = max_{||z-x||_∞ ≤ ε} ||ϕ(z) - ϕ_Org(x)||²_2

This loss enforces that the fine-tuned encoder produces embeddings that are
close to the original encoder's embeddings even under adversarial perturbations.

Reference: "Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings 
           for Robust Large Vision-Language Models" - ICML 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class FARELoss(nn.Module):
    """
    FARE Loss: Enforce that perturbed embeddings stay close to original embeddings.
    
    The key insight is that by minimizing this loss, the fine-tuned encoder learns
    to produce embeddings that are robust to adversarial perturbations while
    preserving the original embedding space.
    
    Args:
        original_encoder: Frozen original CLIP encoder
        epsilon: Maximum perturbation radius (2/255 or 4/255)
        use_class_token_only: Use only [CLS] token for loss (recommended)
        reduction: Loss reduction method ('mean', 'sum', 'none')
    """
    
    def __init__(
        self,
        original_encoder: nn.Module,
        epsilon: float = 2/255,
        use_class_token_only: bool = True,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.original_encoder = original_encoder
        self.epsilon = epsilon
        self.use_class_token_only = use_class_token_only
        self.reduction = reduction
        
        # Freeze original encoder
        for param in self.original_encoder.parameters():
            param.requires_grad = False
    
    def _get_embeddings(self, encoder: nn.Module, images: torch.Tensor) -> torch.Tensor:
        """
        Extract embeddings from encoder.
        
        Args:
            encoder: CLIP encoder
            images: Input images [B, C, H, W]
            
        Returns:
            embeddings: [B, D] or [B, N, D] depending on use_class_token_only
        """
        embeddings = encoder(images)
        
        if self.use_class_token_only and len(embeddings.shape) == 3:
            # ViT outputs [B, N, D], take [CLS] token
            embeddings = embeddings[:, 0]
        
        return embeddings
    
    def forward_clean(
        self,
        trainable_encoder: nn.Module,
        images: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute FARE loss on clean images.
        
        Args:
            trainable_encoder: The encoder being fine-tuned
            images: Clean images [B, C, H, W]
            
        Returns:
            loss: Scalar loss value
        """
        # Get reference embeddings from frozen encoder
        with torch.no_grad():
            ref_embeddings = self._get_embeddings(self.original_encoder, images)
        
        # Get embeddings from trainable encoder
        train_embeddings = self._get_embeddings(trainable_encoder, images)
        
        # Squared ℓ2 distance: ||ϕ(z) - ϕ_Org(x)||²_2
        squared_dist = torch.sum((train_embeddings - ref_embeddings) ** 2, dim=-1)
        
        if self.reduction == 'mean':
            return squared_dist.mean()
        elif self.reduction == 'sum':
            return squared_dist.sum()
        else:
            return squared_dist
    
    def forward_adversarial(
        self,
        trainable_encoder: nn.Module,
        images: torch.Tensor,
        pgd_steps: int = 10,
        step_size: float = 1/255,
        random_init: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute FARE loss with adversarial training using PGD.
        
        This implements the inner maximization:
        max_{||z-x||_∞ ≤ ε} ||ϕ(z) - ϕ_Org(x)||²_2
        
        Args:
            trainable_encoder: The encoder being fine-tuned
            images: Clean images [B, C, H, W]
            pgd_steps: Number of PGD iterations (default: 10)
            step_size: Step size for PGD (default: 1/255)
            random_init: Whether to use random initialization for perturbation
            
        Returns:
            loss: Adversarial FARE loss
            adversarial_images: The adversarial images (for debugging)
        """
        batch_size = images.shape[0]
        device = images.device
        
        # Initialize adversarial examples
        if random_init:
            # Random initialization within ε ball
            perturbation = torch.empty_like(images).uniform_(-self.epsilon, self.epsilon)
            adversarial_images = torch.clamp(images + perturbation, 0, 1).detach()
        else:
            adversarial_images = images.clone().detach()
        
        # Get reference embeddings (frozen)
        with torch.no_grad():
            ref_embeddings = self._get_embeddings(self.original_encoder, images)
        
        # PGD attack - inner maximization
        for step in range(pgd_steps):
            adversarial_images.requires_grad = True
            
            # Forward pass through trainable encoder
            adv_embeddings = self._get_embeddings(trainable_encoder, adversarial_images)
            
            # Compute squared ℓ2 distance
            loss = torch.sum((adv_embeddings - ref_embeddings) ** 2, dim=-1).mean()
            
            # Backward pass to get gradient w.r.t. adversarial images
            grad = torch.autograd.grad(
                loss, 
                adversarial_images, 
                retain_graph=False
            )[0]
            
            # PGD update: x_{t+1} = x_t + α * sign(∇L)
            # Using sign gradient for ℓ∞ norm
            adversarial_images = adversarial_images.detach()
            adversarial_images = adversarial_images + step_size * torch.sign(grad)
            
            # Projection onto ℓ∞ ball: z ∈ [x - ε, x + ε]
            adversarial_images = torch.clamp(
                adversarial_images,
                min=images - self.epsilon,
                max=images + self.epsilon
            )
            
            # Ensure valid pixel range
            adversarial_images = torch.clamp(adversarial_images, 0, 1)
        
        # Final forward pass with adversarial images
        adv_embeddings = self._get_embeddings(trainable_encoder, adversarial_images)
        
        # Compute adversarial loss
        squared_dist = torch.sum((adv_embeddings - ref_embeddings) ** 2, dim=-1)
        
        if self.reduction == 'mean':
            loss = squared_dist.mean()
        elif self.reduction == 'sum':
            loss = squared_dist.sum()
        else:
            loss = squared_dist
        
        return loss, adversarial_images.detach()
    
    def forward(
        self,
        trainable_encoder: nn.Module,
        images: torch.Tensor,
        pgd_steps: int = 10,
        step_size: float = 1/255
    ) -> torch.Tensor:
        """
        Main forward method - uses adversarial training by default.
        
        Args:
            trainable_encoder: The encoder being fine-tuned
            images: Clean images [B, C, H, W]
            pgd_steps: Number of PGD iterations
            step_size: Step size for PGD
            
        Returns:
            loss: Adversarial FARE loss
        """
        loss, _ = self.forward_adversarial(
            trainable_encoder, 
            images, 
            pgd_steps=pgd_steps, 
            step_size=step_size
        )
        return loss


class FAREWithCombinedLoss(nn.Module):
    """
    Combined FARE loss with optional additional regularization.
    
    This variant can optionally add L2 regularization on clean images
    to ensure the fine-tuned model doesn't drift too far from original.
    """
    
    def __init__(
        self,
        original_encoder: nn.Module,
        epsilon: float = 2/255,
        use_class_token_only: bool = True,
        clean_weight: float = 0.0
    ):
        super().__init__()
        self.fare_loss = FARELoss(
            original_encoder=original_encoder,
            epsilon=epsilon,
            use_class_token_only=use_class_token_only
        )
        self.clean_weight = clean_weight
    
    def forward(
        self,
        trainable_encoder: nn.Module,
        images: torch.Tensor,
        pgd_steps: int = 10,
        step_size: float = 1/255
    ) -> torch.Tensor:
        """
        Compute combined FARE loss.
        
        Args:
            trainable_encoder: The encoder being fine-tuned
            images: Clean images
            pgd_steps: Number of PGD iterations
            step_size: Step size for PGD
            
        Returns:
            total_loss: Combined loss
        """
        # Adversarial loss (main component)
        loss_adv, _ = self.fare_loss.forward_adversarial(
            trainable_encoder,
            images,
            pgd_steps=pgd_steps,
            step_size=step_size
        )
        
        if self.clean_weight > 0:
            # Optional: add clean image loss for additional regularization
            loss_clean = self.fare_loss.forward_clean(trainable_encoder, images)
            return loss_adv + self.clean_weight * loss_clean
        
        return loss_adv


def compute_embedding_distance(
    encoder1: nn.Module,
    encoder2: nn.Module,
    images: torch.Tensor,
    class_token_only: bool = True
) -> dict:
    """
    Compute various distance metrics between two encoders.
    
    Args:
        encoder1: First encoder
        encoder2: Second encoder
        images: Input images
        class_token_only: Use only [CLS] token
        
    Returns:
        Dictionary with distance metrics
    """
    with torch.no_grad():
        emb1 = encoder1(images)
        emb2 = encoder2(images)
        
        if class_token_only and len(emb1.shape) == 3:
            emb1 = emb1[:, 0]
            emb2 = emb2[:, 0]
    
    # L2 distance
    l2_dist = torch.norm(emb1 - emb2, p=2, dim=-1).mean()
    
    # Squared L2 distance
    squared_l2_dist = torch.sum((emb1 - emb2) ** 2, dim=-1).mean()
    
    # Cosine similarity
    cos_sim = F.cosine_similarity(emb1, emb2, dim=-1).mean()
    
    # Correlation
    correlation = torch.corrcoef(
        torch.stack([emb1.flatten(), emb2.flatten()])
    )[0, 1]
    
    return {
        'l2_distance': l2_dist.item(),
        'squared_l2_distance': squared_l2_dist.item(),
        'cosine_similarity': cos_sim.item(),
        'correlation': correlation.item()
    }
