"""
U-Net Architecture for Diffusion Models

Based on: Ronneberger et al. (2015) - U-Net: Convolutional Networks for Biomedical Image Segmentation
Modified for: Conditional image generation with timestep embedding
"""

import torch
import torch.nn as nn
import math
from typing import Optional, List, Tuple


class TimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding."""
    
    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Create sinusoidal embedding.
        
        Args:
            t: Timestep tensor [B]
            
        Returns:
            Embedding [B, dim]
        """
        half_dim = self.dim // 2
        emb = math.log(self.max_period) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        
        # Handle odd dimensions
        if self.dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
            
        return emb


class ResBlock(nn.Module):
    """Residual block with GroupNorm and timestep conditioning."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_channels: int,
        dropout: float = 0.1,
        use_conv_shortcut: bool = False,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # First conv block
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        
        # Timestep projection
        self.time_emb = nn.Linear(time_channels, out_channels)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        
        # Shortcut connection
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()
            
        self.use_conv_shortcut = use_conv_shortcut
        
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C, H, W]
            t_emb: Timestep embedding [B, time_channels]
            
        Returns:
            Output tensor [B, out_channels, H, W]
        """
        h = x
        
        # First block with normalization
        h = self.norm1(h)
        h = nn.functional.silu(h)
        h = self.conv1(h)
        
        # Add timestep embedding
        t_emb = self.time_emb(t_emb)
        if len(t_emb.shape) == 2:
            t_emb = t_emb[:, :, None, None]
        h = h + t_emb
        
        # Second block
        h = self.norm2(h)
        h = nn.functional.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        
        # Shortcut
        x = self.shortcut(x)
        
        return x + h


class AttentionBlock(nn.Module):
    """Self-attention block with GroupNorm."""
    
    def __init__(self, channels: int, num_heads: int = 1):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj = nn.Conv1d(channels, channels, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input [B, C, H, W]
            
        Returns:
            Output [B, C, H, W]
        """
        B, C, H, W = x.shape
        
        # Normalize
        h = self.norm(x)
        
        # Reshape for attention
        h = h.reshape(B, C, H * W)
        
        # QKV attention
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        
        q = q.reshape(B, self.num_heads, self.head_dim, H * W)
        k = k.reshape(B, self.num_heads, self.head_dim, H * W)
        v = v.reshape(B, self.num_heads, self.head_dim, H * W)
        
        # Attention scores
        scale = self.head_dim ** -0.5
        attn = torch.einsum('bhdn,bhdm->bhnm', q, k) * scale
        attn = torch.softmax(attn, dim=-1)
        
        # Apply attention to values
        out = torch.einsum('bhnm,bhdm->bhdn', attn, v)
        out = out.reshape(B, C, H * W)
        
        # Project and add to input
        out = self.proj(out)
        out = out.reshape(B, C, H, W)
        
        return x + out


class Downsample(nn.Module):
    """Spatial downsampling."""
    
    def __init__(self, channels: int, use_conv: bool = True):
        super().__init__()
        if use_conv:
            self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        else:
            self.conv = nn.Sequential(
                nn.functional.avg_pool2d(2, 2),
                nn.Conv2d(channels, channels, 1)
            )
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Spatial upsampling."""
    
    def __init__(self, channels: int, use_conv: bool = True):
        super().__init__()
        if use_conv:
            self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        else:
            self.conv = nn.Identity()
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class UNetConfig:
    """Configuration for U-Net model."""
    
    def __init__(
        self,
        base_channels: int = 64,
        channel_multipliers: List[int] = None,
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = None,
        image_size: int = 256,
        in_channels: int = 3,
        out_channels: int = 3,
    ):
        self.base_channels = base_channels
        self.channel_multipliers = channel_multipliers or [1, 2, 4, 8]
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions or [16]
        self.image_size = image_size
        self.in_channels = in_channels
        self.out_channels = out_channels


class UNet(nn.Module):
    """
    U-Net for noise prediction in diffusion models.
    
    Takes noised image x_t and timestep t, predicts the noise ε.
    """
    
    def __init__(self, config: UNetConfig):
        super().__init__()
        self.config = config
        
        # Timestep embedding
        time_dim = config.base_channels * 4
        self.time_embedding = TimestepEmbedding(time_dim)
        
        # Initial convolution
        self.conv_in = nn.Conv2d(config.in_channels, config.base_channels, 3, padding=1)
        
        # Downsampling path
        self.down_blocks = nn.ModuleList()
        ch = config.base_channels
        in_ch = config.base_channels
        
        for level, mult in enumerate(config.channel_multipliers):
            out_ch = config.base_channels * mult
            
            for _ in range(config.num_res_blocks):
                self.down_blocks.append(
                    ResBlock(in_ch, out_ch, time_dim)
                )
                in_ch = out_ch
                
                # Attention at certain resolutions
                resolution = config.image_size // (2 ** level)
                if resolution in config.attention_resolutions:
                    self.down_blocks.append(AttentionBlock(out_ch))
                    
            if level != len(config.channel_multipliers) - 1:
                self.down_blocks.append(Downsample(out_ch))
                
        # Middle
        self.middle = nn.ModuleList([
            ResBlock(ch, ch, time_dim),
            AttentionBlock(ch),
            ResBlock(ch, ch, time_dim),
        ])
        
        # Upsampling path
        self.up_blocks = nn.ModuleList()
        
        for level, mult in reversed(list(enumerate(config.channel_multipliers))):
            out_ch = config.base_channels * mult
            
            for _ in range(config.num_res_blocks + 1):
                self.up_blocks.append(
                    ResBlock(in_ch + out_ch, out_ch, time_dim)
                )
                in_ch = out_ch
                
                resolution = config.image_size // (2 ** level)
                if resolution in config.attention_resolutions:
                    self.up_blocks.append(AttentionBlock(out_ch))
                    
            if level != 0:
                self.up_blocks.append(Upsample(in_ch))
                
        # Output
        self.norm_out = nn.GroupNorm(32, config.base_channels)
        self.conv_out = nn.Conv2d(config.base_channels, config.out_channels, 3, padding=1)
        
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Noised image [B, C, H, W]
            t: Timestep [B]
            
        Returns:
            Predicted noise [B, C, H, W]
        """
        # Timestep embedding
        t_emb = self.time_embedding(t)
        
        # Initial conv
        h = self.conv_in(x)
        
        # Downsampling
        hs = []
        for block in self.down_blocks:
            if isinstance(block, ResBlock):
                h = block(h, t_emb)
            elif isinstance(block, AttentionBlock):
                h = block(h)
            else:  # Downsample
                hs.append(h)
                h = block(h)
                
        # Middle
        for block in self.middle:
            if isinstance(block, ResBlock):
                h = block(h, t_emb)
            else:
                h = block(h)
                
        # Upsampling
        for block in self.up_blocks:
            if isinstance(block, ResBlock):
                h = block(torch.cat([h, hs.pop()], dim=1), t_emb)
            elif isinstance(block, AttentionBlock):
                h = block(h)
            else:  # Upsample
                h = block(h)
                
        # Output
        h = self.norm_out(h)
        h = nn.functional.silu(h)
        h = self.conv_out(h)
        
        return h
