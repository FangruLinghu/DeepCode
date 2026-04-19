"""
Diffusion Probabilistic Model Implementation

Based on: Ho et al. (2020) - Denoising Diffusion Probabilistic Models
Modified for: DPMs-ANT transfer learning
"""

import torch
import torch.nn as nn
import math
from typing import Optional, Tuple, List
from functools import partial


class DDPMConfig:
    """Configuration for DDPM model."""
    
    def __init__(
        self,
        T: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = 'linear',
        image_size: int = 256,
        channels: int = 3,
        base_channels: int = 64,
        channel_multipliers: List[int] = None,
    ):
        self.T = T
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_schedule = beta_schedule
        self.image_size = image_size
        self.channels = channels
        self.base_channels = base_channels
        self.channel_multipliers = channel_multipliers or [1, 2, 4, 8]
        
    def get_beta_schedule(self) -> torch.Tensor:
        """Generate beta schedule for noise levels."""
        if self.beta_schedule == 'linear':
            betas = torch.linspace(self.beta_start, self.beta_end, self.T)
        elif self.beta_schedule == 'cosine':
            # Cosine schedule from Nichol & Dhariwal 2021
            steps = self.T + 1
            x = torch.linspace(0, self.T, steps)
            alphas_cumprod = torch.cos(((x / self.T) + 0.008) / 1.008 * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clamp(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown beta schedule: {self.beta_schedule}")
        return betas


class DiffusionModel(nn.Module):
    """
    DDPM for image generation with noise schedule.
    
    The model learns the reverse process of diffusion to generate images.
    Used as the pre-trained backbone for DPMs-ANT.
    """
    
    def __init__(self, config: DDPMConfig, unet: nn.Module):
        super().__init__()
        self.config = config
        self.unet = unet
        
        # Compute noise schedule
        betas = config.get_beta_schedule()
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        
        # Register buffers for noise schedule (not trainable)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        
        # Derived quantities for sampling
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / alphas))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod - 1))
        
        # Posterior variance (for DDPM sampling)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        
        # σ̂_t scaling factor for similarity guidance (Eq. 5)
        # σ̂_t = (1 - ᾱ_{t-1}) * sqrt(α_t / (1 - ᾱ_t))
        sqrt_alpha_prod = torch.sqrt(alphas)
        sqrt_one_minus_alpha_prod = torch.sqrt(1.0 - alphas_cumprod)
        sqrt_prev_alpha_prod = torch.sqrt(alphas_cumprod_prev)
        sigma_guide_scale = (1.0 - alphas_cumprod_prev) * sqrt_alpha_prod / sqrt_one_minus_alpha_prod
        self.register_buffer('sigma_guide_scale', sigma_guide_scale)
        
        # Log variance for clipping
        self.register_buffer('log_variance_clipped', torch.log(torch.clamp(posterior_variance, 1e-20)))
        
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion process: add noise to image.
        
        Args:
            x0: Original clean image [B, C, H, W]
            t: Timestep [B] (values in [0, T-1])
            noise: Optional noise to use [B, C, H, W]
            
        Returns:
            xt: Noised image
            noise: Applied noise
        """
        if noise is None:
            noise = torch.randn_like(x0)
            
        # Extract values at timestep t with proper broadcasting
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        
        # x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * ε
        xt = sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise
        
        return xt, noise
    
    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: Tuple) -> torch.Tensor:
        """Extract values at timestep t and reshape for broadcasting."""
        batch_size = t.shape[0]
        out = a.gather(-1, t.cpu())
        return out.reshape(batch_size, *([1] * (len(x_shape) - 1))).to(t.device)
    
    def forward(self, x0: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Training forward pass.
        
        Args:
            x0: Original image [B, C, H, W]
            t: Timestep [B]
            
        Returns:
            predicted_noise, true_noise, xt
        """
        noise = torch.randn_like(x0)
        xt, _ = self.q_sample(x0, t, noise)
        predicted_noise = self.unet(xt, t)
        
        return predicted_noise, noise, xt
    
    @torch.no_grad()
    def p_sample(self, xt: torch.Tensor, t: int) -> torch.Tensor:
        """
        Single reverse diffusion step (DDPM sampling).
        
        Args:
            xt: Current noised image
            t: Current timestep
            
        Returns:
            x_{t-1}: Denoised image
        """
        batch_size = xt.shape[0]
        
        # Extract parameters at timestep t
        betas_t = self._extract(self.betas, t, xt.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, xt.shape)
        sqrt_recip_alphas_t = self._extract(self.sqrt_recip_alphas, t, xt.shape)
        
        # Predict noise
        predicted_noise = self.unet(xt, t)
        
        # Compute mean
        model_mean = sqrt_recip_alphas_t * (
            xt - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )
        
        # Sample from posterior at t=0, else return mean
        if t == 0:
            return model_mean
        else:
            posterior_variance_t = self._extract(self.posterior_variance, t, xt.shape)
            noise = torch.randn_like(xt)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    @torch.no_grad()
    def p_sample_loop(self, shape: Tuple, return_intermediates: bool = False) -> torch.Tensor:
        """
        Full DDPM sampling loop.
        
        Args:
            shape: Output shape [B, C, H, W]
            return_intermediates: Whether to return all intermediate steps
            
        Returns:
            Generated image(s)
        """
        batch_size = shape[0]
        xt = torch.randn(shape, device=self.betas.device)
        
        intermediates = [xt] if return_intermediates else None
        
        for t in reversed(range(self.T)):
            t_tensor = torch.full((batch_size,), t, device=xt.device, dtype=torch.long)
            xt = self.p_sample(xt, t)
            
            if return_intermediates and t % 100 == 0:
                intermediates.append(xt)
                
        return xt, intermediates
    
    @torch.no_grad()
    def ddim_sample(self, xt: torch.Tensor, t: int, eta: float = 0.0) -> torch.Tensor:
        """
        DDIM sampling step (faster, can be deterministic).
        
        Args:
            xt: Current image
            t: Current timestep
            eta: DDIM parameter (0 = deterministic)
            
        Returns:
            Previous sample
        """
        batch_size = xt.shape[0]
        
        # Get parameters
        alphas_t = self._extract(self.alphas, t, xt.shape)
        alphas_cumprod_t = self._extract(self.alphas_cumprod, t, xt.shape)
        alphas_cumprod_prev_t = self._extract(self.alphas_cumprod_prev, t, xt.shape)
        
        # Predict noise
        predicted_noise = self.unet(xt, t)
        
        # Predicted original image
        pred_x0 = (xt - torch.sqrt(1 - alphas_cumprod_t) * predicted_noise) / torch.sqrt(alphas_cumprod_t)
        
        # Direction pointing to xt
        sigma_t = eta * torch.sqrt((1 - alphas_cumprod_prev_t) / (1 - alphas_cumprod_t)) * \
                  torch.sqrt(1 - alphas_cumprod_t / alphas_cumprod_prev_t)
        
        # Previous sample
        pred_noise = predicted_noise
        x_prev = torch.sqrt(alphas_cumprod_prev_t) * pred_x0 + \
                 torch.sqrt(1 - alphas_cumprod_prev_t - sigma_t**2) * pred_noise + \
                 sigma_t * torch.randn_like(xt)
        
        return x_prev
    
    def training_loss(self, x0: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Compute training loss.
        
        Standard MSE loss between predicted and true noise.
        
        Args:
            x0: Original image
            t: Timestep
            
        Returns:
            loss, loss_dict
        """
        noise = torch.randn_like(x0)
        xt, _ = self.q_sample(x0, t, noise)
        predicted_noise = self.unet(xt, t)
        
        loss = torch.nn.functional.mse_loss(predicted_noise, noise)
        
        return loss, {'mse_loss': loss.item()}
