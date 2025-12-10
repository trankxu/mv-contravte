"""Model architecture for VTE detection.

Adapted from CineMA's multi-view convolution-transformer masked autoencoder
for 2D+T (temporal) cardiac MRI sequences.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from timm.layers import DropPath, Mlp
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from functools import partial

checkpoint = partial(torch_checkpoint, use_reentrant=False)


# ============================================================================
# Basic Building Blocks
# ============================================================================

def init_weights(m: nn.Module) -> None:
    """Initialize weights for nn.Linear and nn.LayerNorm."""
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
        if m.weight is not None:
            nn.init.constant_(m.weight, 1.0)


class Conv3d(nn.Conv3d):
    """Conv3d with gradient checkpointing support."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.grad_ckpt and self.training:
            return checkpoint(super().forward, x)
        return super().forward(x)


class Linear(nn.Linear):
    """Linear with gradient checkpointing support."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.grad_ckpt and self.training:
            return checkpoint(super().forward, x)
        return super().forward(x)


class ConvLayerNorm3d(nn.LayerNorm):
    """3D Convolutional layer normalization."""
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, C, H, W, T) -> (batch, H, W, T, C)
        x = x.permute(0, 2, 3, 4, 1)
        x = super().forward(x)
        # (batch, H, W, T, C) -> (batch, C, H, W, T)
        x = x.permute(0, 4, 1, 2, 3)
        return x.contiguous()


class ConvNormActBlock3d(nn.Module):
    """3D Conv-Norm-Activation block."""
    
    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        kernel_size: tuple[int, int, int],
        stride: tuple[int, int, int],
        padding: str = "valid",
    ):
        super().__init__()
        self.conv = Conv3d(in_chans, out_chans, kernel_size=kernel_size, 
                          stride=stride, padding=padding)
        self.norm = ConvLayerNorm3d(out_chans)
        self.act = nn.GELU()
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        self.conv.set_grad_ckpt(enable)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class ConvMlp3d(nn.Module):
    """3D Convolutional MLP."""
    
    def __init__(self, in_chans: int, hidden_chans: int, out_chans: int):
        super().__init__()
        self.fc1 = Conv3d(in_chans, hidden_chans, kernel_size=1)
        self.act = nn.GELU()
        self.fc2 = Conv3d(hidden_chans, out_chans, kernel_size=1)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        self.fc1.set_grad_ckpt(enable)
        self.fc2.set_grad_ckpt(enable)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class MaskedConvBlock3d(nn.Module):
    """Masked 3D Convolutional Block from ConvMAE."""
    
    def __init__(
        self,
        in_chans: int,
        mlp_ratio: int = 4,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = ConvLayerNorm3d(in_chans)
        self.norm2 = ConvLayerNorm3d(in_chans)
        self.conv1 = Conv3d(in_chans, in_chans, kernel_size=1)
        self.conv2 = Conv3d(in_chans, in_chans, kernel_size=1)
        self.dw_conv = Conv3d(in_chans, in_chans, kernel_size=5, padding=2, groups=in_chans)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.mlp = ConvMlp3d(in_chans, in_chans * mlp_ratio, in_chans)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        self.conv1.set_grad_ckpt(enable)
        self.conv2.set_grad_ckpt(enable)
        self.dw_conv.set_grad_ckpt(enable)
        self.mlp.set_grad_ckpt(enable)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is not None:
            h = self.conv1(self.norm1(x))
            h = h * mask.unsqueeze(1).to(h.dtype)
            h = self.dw_conv(h)
            h = self.conv2(h)
            x = x + self.drop_path(h)
        else:
            x = x + self.drop_path(self.conv2(self.dw_conv(self.conv1(self.norm1(x)))))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# ============================================================================
# Patch Embedding and Position Encoding
# ============================================================================

def get_3d_sincos_pos_embed(embed_dim: int, grid_size: tuple[int, int, int]) -> torch.Tensor:
    """Get 3D sinusoidal positional embeddings."""
    h, w, t = grid_size
    grid_h = torch.arange(h, dtype=torch.float32)
    grid_w = torch.arange(w, dtype=torch.float32)
    grid_t = torch.arange(t, dtype=torch.float32)
    
    grid = torch.stack(torch.meshgrid(grid_h, grid_w, grid_t, indexing='ij'), dim=0)  # (3, h, w, t)
    grid = grid.reshape(3, -1).T  # (h*w*t, 3)
    
    # Compute embeddings for each dimension
    dim_per_axis = embed_dim // 3
    dim_per_axis = dim_per_axis - (dim_per_axis % 2)  # Make even
    
    omega = torch.arange(dim_per_axis // 2, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / (dim_per_axis // 2)))
    
    embeds = []
    for i in range(3):
        pos = grid[:, i:i+1]  # (N, 1)
        out = pos * omega  # (N, dim//6)
        emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)  # (N, dim//3)
        embeds.append(emb)
    
    pos_embed = torch.cat(embeds, dim=1)  # (N, dim)
    
    # Pad if necessary
    if pos_embed.shape[1] < embed_dim:
        pad = torch.zeros(pos_embed.shape[0], embed_dim - pos_embed.shape[1])
        pos_embed = torch.cat([pos_embed, pad], dim=1)
    
    return pos_embed.unsqueeze(0)  # (1, N, embed_dim)


class PatchEmbed3d(nn.Module):
    """3D Patch Embedding."""
    
    def __init__(
        self,
        image_size: tuple[int, int, int],
        patch_size: tuple[int, int, int],
        in_chans: int,
        embed_dim: int,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = tuple(s // p for s, p in zip(image_size, patch_size))
        self.n_patches = math.prod(self.grid_size)
        
        self.proj = Linear(in_chans * math.prod(patch_size), embed_dim)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        self.proj.set_grad_ckpt(enable)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, C, H, W, T)
        Returns:
            (batch, n_patches, embed_dim)
        """
        batch, c, h, w, t = x.shape
        ph, pw, pt = self.patch_size
        gh, gw, gt = h // ph, w // pw, t // pt
        
        # Reshape to patches
        x = x.reshape(batch, c, gh, ph, gw, pw, gt, pt)
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()  # (batch, gh, gw, gt, ph, pw, pt, c)
        x = x.reshape(batch, gh * gw * gt, ph * pw * pt * c)  # (batch, n_patches, patch_dim)
        
        x = self.proj(x)
        return x


# ============================================================================
# Transformer Blocks
# ============================================================================

class Attention(nn.Module):
    """Multi-head self-attention."""
    
    def __init__(
        self,
        dim: int,
        n_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, n, c = x.shape
        qkv = self.qkv(x).reshape(batch, n, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, n, head_dim)
        q, k, v = qkv.unbind(0)
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(batch, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(nn.Module):
    """Multi-head cross-attention for decoder."""
    
    def __init__(
        self,
        dim: int,
        n_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, q: torch.Tensor, kv: Optional[torch.Tensor] = None) -> torch.Tensor:
        if kv is None:
            kv = q
        
        batch, n_q, c = q.shape
        _, n_kv, _ = kv.shape
        
        q = self.q(q).reshape(batch, n_q, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv(kv).reshape(batch, n_kv, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(batch, n_q, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer block with self-attention."""
    
    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_ratio: int = 4,
        qkv_bias: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, n_heads, qkv_bias)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=dim * mlp_ratio, act_layer=nn.GELU)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.grad_ckpt and self.training:
            x = x + self.drop_path1(checkpoint(self.attn, self.norm1(x)))
            x = x + self.drop_path2(checkpoint(self.mlp, self.norm2(x)))
        else:
            x = x + self.drop_path1(self.attn(self.norm1(x)))
            x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class DecoderBlock(nn.Module):
    """Decoder block with optional cross-attention."""
    
    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_ratio: int = 4,
        qkv_bias: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CrossAttention(dim, n_heads, qkv_bias)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=dim * mlp_ratio, act_layer=nn.GELU)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
    
    def forward(self, q: torch.Tensor, kv: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.grad_ckpt and self.training:
            q = q + self.drop_path1(checkpoint(self.attn, self.norm1(q), kv))
            q = q + self.drop_path2(checkpoint(self.mlp, self.norm2(q)))
        else:
            q = q + self.drop_path1(self.attn(self.norm1(q), kv))
            q = q + self.drop_path2(self.mlp(self.norm2(q)))
        return q


# ============================================================================
# Encoder Components
# ============================================================================

class DownsampleEncoder(nn.Module):
    """CNN encoder with downsampling for 3D input."""
    
    def __init__(
        self,
        image_size: tuple[int, int, int],
        in_chans: int,
        patch_size: tuple[int, int, int],
        scale_factor: tuple[int, int, int],
        conv_chans: list[int],
        conv_n_blocks: int,
        embed_dim: int,
    ):
        super().__init__()
        self.grad_ckpt = False
        
        # Build conv blocks
        self.conv_blocks = nn.ModuleList()
        current_size = image_size
        current_chans = in_chans
        
        patch_sizes = [patch_size] + [scale_factor] * len(conv_chans)
        
        for i, (ps, chans) in enumerate(zip(patch_sizes[:-1], conv_chans)):
            block = nn.Module()
            block.patch_embed = ConvNormActBlock3d(
                in_chans=current_chans,
                out_chans=chans,
                kernel_size=ps,
                stride=ps,
            )
            current_size = tuple(s // p for s, p in zip(current_size, ps))
            current_chans = chans
            
            block.conv = nn.ModuleList([
                MaskedConvBlock3d(chans) for _ in range(conv_n_blocks)
            ])
            self.conv_blocks.append(block)
        
        # Final patch embedding
        self.eff_patch_size = tuple(
            ps * math.prod(sf for sf in [patch_size[i]] + [scale_factor[i]] * len(conv_chans))
            for i, ps in enumerate([1, 1, 1])
        )
        
        final_ps = patch_sizes[-1]
        self.patch_embed = PatchEmbed3d(
            image_size=current_size,
            patch_size=final_ps,
            in_chans=current_chans,
            embed_dim=embed_dim,
        )
        
        self.linear = Linear(embed_dim, embed_dim)
        
        # Position embedding
        grid_size = tuple(s // p for s, p in zip(current_size, final_ps))
        pos_embed = get_3d_sincos_pos_embed(embed_dim, grid_size)
        self.register_buffer('pos_embed', pos_embed)
        
        self.apply(init_weights)
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        for block in self.conv_blocks:
            block.patch_embed.set_grad_ckpt(enable)
            for conv in block.conv:
                conv.set_grad_ckpt(enable)
        self.patch_embed.set_grad_ckpt(enable)
        self.linear.set_grad_ckpt(enable)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """
        Args:
            x: (batch, in_chans, H, W, T)
            mask: (batch, n_patches), 0=keep, 1=remove
        
        Returns:
            skips: List of intermediate features
            x: (batch, n_patches, embed_dim)
        """
        skips = []
        
        for block in self.conv_blocks:
            x = block.patch_embed(x)
            for conv in block.conv:
                x = conv(x, None)  # No mask for conv blocks in this simplified version
            skips.append(x)
        
        # Patch embedding
        x = self.patch_embed(x)
        x = self.linear(x) + self.pos_embed
        
        return skips, x


class MultiScaleFusion(nn.Module):
    """Fuse multi-scale features from CNN encoder."""
    
    def __init__(
        self,
        image_size: tuple[int, int, int],
        patch_size: tuple[int, int, int],
        scale_factor: tuple[int, int, int],
        conv_chans: list[int],
        embed_dim: int,
    ):
        super().__init__()
        
        # Calculate grid size at ViT level
        patch_sizes = [patch_size] + [scale_factor] * len(conv_chans)
        grid_size = image_size
        for ps in patch_sizes:
            grid_size = tuple(s // p for s, p in zip(grid_size, ps))
        
        # Downsample convolutions
        self.down_convs = nn.ModuleList()
        current_size = image_size
        
        for i, (ps, chans) in enumerate(zip(patch_sizes[:-1], conv_chans)):
            current_size = tuple(s // p for s, p in zip(current_size, ps))
            kernel_size = tuple(s // g for s, g in zip(current_size, grid_size))
            
            conv = Conv3d(chans, embed_dim, kernel_size=kernel_size, stride=kernel_size)
            self.down_convs.append(conv)
        
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(init_weights)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        for conv in self.down_convs:
            conv.set_grad_ckpt(enable)
    
    def forward(
        self,
        skips: list[torch.Tensor],
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            skips: List of (batch, chans, H, W, T)
            x: (batch, n_patches, embed_dim)
            mask: (batch, n_patches), 0=keep, 1=remove
        
        Returns:
            x: (batch, n_patches, embed_dim)
        """
        for skip, conv in zip(skips, self.down_convs):
            down = conv(skip)
            down = down.flatten(2).transpose(1, 2)  # (batch, n_patches, embed_dim)
            if mask is not None:
                batch = x.shape[0]
                n_keep = x.shape[1]
                down = down[~mask].reshape(batch, n_keep, -1)
            x = x + down
        
        x = self.norm(x)
        return x


# ============================================================================
# Vision Transformer Encoder/Decoder
# ============================================================================

class ViTEncoder(nn.Module):
    """Vision Transformer Encoder."""
    
    def __init__(
        self,
        embed_dim: int,
        depth: int,
        n_heads: int,
        mlp_ratio: int = 4,
        qkv_bias: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()
        
        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        
        # Transformer blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, mlp_ratio, qkv_bias, dpr[i])
            for i in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(init_weights)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        for block in self.blocks:
            block.set_grad_ckpt(enable)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, n_patches, embed_dim)
        
        Returns:
            x: (batch, 1 + n_patches, embed_dim)
        """
        # Prepend CLS token
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        return x


class ViTDecoder(nn.Module):
    """Vision Transformer Decoder for MAE."""
    
    def __init__(
        self,
        embed_dim: int,
        depth: int,
        n_heads: int,
        mlp_ratio: int = 4,
        qkv_bias: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()
        
        self.blocks = nn.ModuleList([
            DecoderBlock(embed_dim, n_heads, mlp_ratio, qkv_bias, drop_path)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(init_weights)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        for block in self.blocks:
            block.set_grad_ckpt(enable)
    
    def forward(
        self,
        x_q: torch.Tensor,
        x_kv: Optional[torch.Tensor],
        n_masked: int,
    ) -> torch.Tensor:
        """
        Args:
            x_q: Query tokens (batch, n_q, embed_dim)
            x_kv: Key/Value tokens (batch, n_kv, embed_dim), None for self-attention
            n_masked: Number of masked tokens to return
        
        Returns:
            x: (batch, n_masked, embed_dim)
        """
        for block in self.blocks:
            x_q = block(x_q, x_kv)
        
        # Return only masked tokens
        x_q = x_q[:, -n_masked:, :]
        x_q = self.norm(x_q)
        return x_q


# ============================================================================
# Main Models
# ============================================================================

def get_random_mask(
    batch_size: int,
    n_patches: int,
    mask_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    """Generate random mask for MAE.
    
    Returns:
        mask: (batch, n_patches), True=remove, False=keep
    """
    n_keep = int(n_patches * (1 - mask_ratio))
    
    noise = torch.rand(batch_size, n_patches, device=device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    
    mask = torch.ones(batch_size, n_patches, device=device, dtype=torch.bool)
    mask[:, :n_keep] = False
    mask = torch.gather(mask, dim=1, index=ids_restore)
    
    return mask


class VTE_MAE(nn.Module):
    """Masked Autoencoder for VTE pretraining."""
    
    def __init__(
        self,
        image_size: tuple[int, int, int] = (224, 224, 20),
        in_chans: int = 1,
        patch_size: tuple[int, int, int] = (4, 4, 2),
        scale_factor: tuple[int, int, int] = (2, 2, 2),
        conv_chans: list[int] = [64, 128],
        conv_n_blocks: int = 2,
        enc_embed_dim: int = 384,
        enc_depth: int = 6,
        enc_n_heads: int = 6,
        dec_embed_dim: int = 256,
        dec_depth: int = 4,
        dec_n_heads: int = 8,
        mlp_ratio: int = 4,
        norm_target: bool = False,
        cross_attn: bool = True,
    ):
        super().__init__()
        
        self.image_size = image_size
        self.in_chans = in_chans
        self.norm_target = norm_target
        self.cross_attn = cross_attn
        
        # Encoder
        self.encoder_down = DownsampleEncoder(
            image_size=image_size,
            in_chans=in_chans,
            patch_size=patch_size,
            scale_factor=scale_factor,
            conv_chans=conv_chans,
            conv_n_blocks=conv_n_blocks,
            embed_dim=enc_embed_dim,
        )
        
        self.encoder_fusion = MultiScaleFusion(
            image_size=image_size,
            patch_size=patch_size,
            scale_factor=scale_factor,
            conv_chans=conv_chans,
            embed_dim=enc_embed_dim,
        )
        
        self.encoder = ViTEncoder(
            embed_dim=enc_embed_dim,
            depth=enc_depth,
            n_heads=enc_n_heads,
            mlp_ratio=mlp_ratio,
        )
        
        # Decoder
        self.dec_linear = Linear(enc_embed_dim, dec_embed_dim)
        
        # Decoder position embedding
        n_patches = self.encoder_down.patch_embed.n_patches
        grid_size = self.encoder_down.patch_embed.grid_size
        dec_pos_embed = get_3d_sincos_pos_embed(dec_embed_dim, grid_size)
        self.register_buffer('dec_pos_embed', dec_pos_embed)
        
        # Mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        
        self.decoder = ViTDecoder(
            embed_dim=dec_embed_dim,
            depth=dec_depth,
            n_heads=dec_n_heads,
            mlp_ratio=mlp_ratio,
        )
        
        # Prediction head
        # Effective patch size for reconstruction
        self.dec_patch_size = tuple(
            patch_size[i] * scale_factor[i] ** len(conv_chans)
            for i in range(3)
        )
        out_dim = math.prod(self.dec_patch_size) * in_chans
        self.pred_head = Linear(dec_embed_dim, out_dim)
        
        self.apply(init_weights)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        self.encoder_down.set_grad_ckpt(enable)
        self.encoder_fusion.set_grad_ckpt(enable)
        self.encoder.set_grad_ckpt(enable)
        self.dec_linear.set_grad_ckpt(enable)
        self.decoder.set_grad_ckpt(enable)
        self.pred_head.set_grad_ckpt(enable)
    
    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Convert image to patches for loss computation."""
        batch, c, h, w, t = x.shape
        ph, pw, pt = self.dec_patch_size
        gh, gw, gt = h // ph, w // pw, t // pt
        
        x = x.reshape(batch, c, gh, ph, gw, pw, gt, pt)
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()
        x = x.reshape(batch, gh * gw * gt, ph * pw * pt * c)
        return x
    
    def forward(
        self,
        x: torch.Tensor,
        mask_ratio: float = 0.75,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """
        Args:
            x: (batch, in_chans, H, W, T)
            mask_ratio: Ratio of patches to mask
        
        Returns:
            loss: Reconstruction loss
            pred: Predicted patches
            mask: Binary mask
            metrics: Additional metrics
        """
        batch = x.shape[0]
        device = x.device
        
        # Encode
        skips, tokens = self.encoder_down(x)
        n_patches = tokens.shape[1]
        
        # Generate mask
        mask = get_random_mask(batch, n_patches, mask_ratio, device)
        n_keep = int(n_patches * (1 - mask_ratio))
        n_masked = n_patches - n_keep
        
        # Apply mask to tokens
        tokens_vis = tokens[~mask].reshape(batch, n_keep, -1)
        
        # Encoder forward
        tokens_enc = self.encoder(tokens_vis)
        
        # Skip first token (CLS)
        tokens_enc_patches = tokens_enc[:, 1:, :]
        
        # Fuse with skip connections
        tokens_fused = self.encoder_fusion(skips, tokens_enc_patches, mask)
        
        # Project to decoder space
        tokens_dec = self.dec_linear(tokens_fused)
        
        # Add position embeddings and mask tokens
        vis_pos = self.dec_pos_embed.expand(batch, -1, -1)[~mask].reshape(batch, n_keep, -1)
        mask_pos = self.dec_pos_embed.expand(batch, -1, -1)[mask].reshape(batch, n_masked, -1)
        
        tokens_vis_dec = tokens_dec + vis_pos
        tokens_mask_dec = self.mask_token + mask_pos
        
        # Decoder
        if self.cross_attn:
            # Query = [CLS, mask tokens], KV = visible tokens
            cls_token = tokens_enc[:, :1, :]
            cls_dec = self.dec_linear(cls_token)
            x_q = torch.cat([cls_dec, tokens_mask_dec], dim=1)
            pred = self.decoder(x_q, tokens_vis_dec, n_masked)
        else:
            x_q = torch.cat([tokens_enc[:, :1, :], tokens_vis_dec, tokens_mask_dec], dim=1)
            x_q = self.dec_linear(x_q) if x_q.shape[-1] != self.dec_linear.out_features else x_q
            pred = self.decoder(x_q, None, n_masked)
        
        # Prediction head
        pred = self.pred_head(pred)
        
        # Compute loss
        target = self.patchify(x)
        target_masked = target[mask].reshape(batch, n_masked, -1)
        
        if self.norm_target:
            mean = target_masked.mean(dim=-1, keepdim=True)
            std = target_masked.std(dim=-1, keepdim=True)
            target_masked = (target_masked - mean) / (std + 1e-6)
        
        loss = F.mse_loss(pred, target_masked)
        
        metrics = {
            'mse_loss': loss.item(),
            'n_masked': n_masked,
            'n_keep': n_keep,
        }
        
        return loss, pred, mask, metrics


class VTE_Classifier(nn.Module):
    """Classifier for VTE detection, fine-tuned from pretrained MAE."""
    
    def __init__(
        self,
        image_size: tuple[int, int, int] = (224, 224, 20),
        in_chans: int = 1,
        patch_size: tuple[int, int, int] = (4, 4, 2),
        scale_factor: tuple[int, int, int] = (2, 2, 2),
        conv_chans: list[int] = [64, 128],
        conv_n_blocks: int = 2,
        enc_embed_dim: int = 384,
        enc_depth: int = 6,
        enc_n_heads: int = 6,
        mlp_ratio: int = 4,
        num_classes: int = 2,
        drop_path: float = 0.1,
    ):
        super().__init__()
        
        self.image_size = image_size
        self.in_chans = in_chans
        self.num_classes = num_classes
        
        # Encoder (same as MAE)
        self.encoder_down = DownsampleEncoder(
            image_size=image_size,
            in_chans=in_chans,
            patch_size=patch_size,
            scale_factor=scale_factor,
            conv_chans=conv_chans,
            conv_n_blocks=conv_n_blocks,
            embed_dim=enc_embed_dim,
        )
        
        self.encoder_fusion = MultiScaleFusion(
            image_size=image_size,
            patch_size=patch_size,
            scale_factor=scale_factor,
            conv_chans=conv_chans,
            embed_dim=enc_embed_dim,
        )
        
        self.encoder = ViTEncoder(
            embed_dim=enc_embed_dim,
            depth=enc_depth,
            n_heads=enc_n_heads,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
        )
        
        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(enc_embed_dim),
            nn.Linear(enc_embed_dim, num_classes),
        )
        
        self.apply(init_weights)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        self.encoder_down.set_grad_ckpt(enable)
        self.encoder_fusion.set_grad_ckpt(enable)
        self.encoder.set_grad_ckpt(enable)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, in_chans, H, W, T)
        
        Returns:
            logits: (batch, num_classes)
        """
        # Encode
        skips, tokens = self.encoder_down(x)
        
        # ViT encoder
        tokens_enc = self.encoder(tokens)
        
        # Fuse skip connections (no masking)
        tokens_fused = self.encoder_fusion(skips, tokens_enc[:, 1:, :], None)
        
        # Use CLS token for classification
        cls_token = tokens_enc[:, 0, :]
        
        # Also add mean of patch tokens for more robust classification
        patch_mean = tokens_fused.mean(dim=1)
        features = cls_token + patch_mean
        
        # Classification
        logits = self.head(features)
        return logits
    
    def load_pretrained(self, ckpt_path: str, strict: bool = False):
        """Load pretrained weights from MAE checkpoint."""
        state_dict = torch.load(ckpt_path, map_location='cpu')
        if 'model' in state_dict:
            state_dict = state_dict['model']
        
        # Filter out decoder weights
        encoder_dict = {}
        for k, v in state_dict.items():
            if k.startswith('encoder_down.') or k.startswith('encoder_fusion.') or k.startswith('encoder.'):
                encoder_dict[k] = v
        
        missing, unexpected = self.load_state_dict(encoder_dict, strict=False)
        print(f"Loaded pretrained weights. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
        return self


# ============================================================================
# Model Factory
# ============================================================================

def get_model_config(size: str) -> dict:
    """Get model configuration by size."""
    configs = {
        
        'tiny': {
            'enc_embed_dim': 192,
            'enc_depth': 4,
            'enc_n_heads': 4,
            'dec_embed_dim': 128,
            'dec_depth': 2,
            'dec_n_heads': 4,
        },
        'small': {
            'enc_embed_dim': 384,
            'enc_depth': 6,
            'enc_n_heads': 6,
            'dec_embed_dim': 256,
            'dec_depth': 4,
            'dec_n_heads': 8,
        },
        'base': {
            'enc_embed_dim': 768,
            'enc_depth': 12,
            'enc_n_heads': 12,
            'dec_embed_dim': 512,
            'dec_depth': 8,
            'dec_n_heads': 16,
        },
    }
    return configs[size]


def build_mae_model(config: DictConfig) -> VTE_MAE:
    """Build MAE model from config."""
    model_cfg = get_model_config(config.model.size)
    
    model = VTE_MAE(
        image_size=tuple(config.model.image_size),
        in_chans=config.model.in_chans,
        patch_size=tuple(config.model.patch_size),
        scale_factor=tuple(config.model.scale_factor),
        conv_chans=list(config.model.enc_conv_chans),
        conv_n_blocks=config.model.enc_conv_n_blocks,
        enc_embed_dim=model_cfg['enc_embed_dim'],
        enc_depth=model_cfg['enc_depth'],
        enc_n_heads=model_cfg['enc_n_heads'],
        dec_embed_dim=model_cfg['dec_embed_dim'],
        dec_depth=model_cfg['dec_depth'],
        dec_n_heads=model_cfg['dec_n_heads'],
        norm_target=config.model.get('norm_target', False),
        cross_attn=config.model.get('cross_attn', True),
    )
    
    if config.get('grad_ckpt', False):
        model.set_grad_ckpt(True)
    
    return model


def build_classifier_model(config: DictConfig) -> VTE_Classifier:
    """Build classifier model from config."""
    model_cfg = get_model_config(config.model.size)
    
    model = VTE_Classifier(
        image_size=tuple(config.model.image_size),
        in_chans=config.model.in_chans,
        patch_size=tuple(config.model.patch_size),
        scale_factor=tuple(config.model.scale_factor),
        conv_chans=list(config.model.enc_conv_chans),
        conv_n_blocks=config.model.enc_conv_n_blocks,
        enc_embed_dim=model_cfg['enc_embed_dim'],
        enc_depth=model_cfg['enc_depth'],
        enc_n_heads=model_cfg['enc_n_heads'],
        num_classes=config.model.get('num_classes', 2),
        drop_path=config.model.get('drop_path', 0.1),
    )
    
    if config.get('grad_ckpt', False):
        model.set_grad_ckpt(True)
    
    return model
