"""Multi-view model for VTE detection - FIXED VERSION.

Key fixes from original:
1. Uses DownsampleEncoder structure (same as single-view) with correct downsample count
2. Adds MultiScaleFusion for skip connections (was missing!)
3. Uses cross-attention decoder (ViTDecoder with DecoderBlock)
4. Proper effective patch size calculation

Architecture:
- Separate CNN encoder per view (2ch, 3ch, 4ch) using DownsampleEncoder
- Separate MultiScaleFusion per view
- Shared ViT encoder for all views
- Cross-attention decoder (shared)
- View-aware attention fusion for classification
"""

from __future__ import annotations

import math
from typing import Optional, Dict, List, Tuple
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from omegaconf import DictConfig

try:
    from timm.layers import DropPath, Mlp
except ImportError:
    from timm.models.layers import DropPath, Mlp

checkpoint = partial(torch_checkpoint, use_reentrant=False)


# View configuration
VIEWS = ['2ch','3ch','4ch']
VIEW_TO_IDX = {v: i for i, v in enumerate(VIEWS)}
N_VIEWS = len(VIEWS)


# ============================================================================
# Building Blocks (matching single-view model.py exactly)
# ============================================================================

def init_weights(m: nn.Module) -> None:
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
        x = x.permute(0, 2, 3, 4, 1)
        x = super().forward(x)
        x = x.permute(0, 4, 1, 2, 3)
        return x.contiguous()


class ConvNormActBlock3d(nn.Module):
    """3D Conv-Norm-Activation block."""
    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        kernel_size: tuple,
        stride: tuple,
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
        return self.act(self.norm(self.conv(x)))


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
        return self.fc2(self.act(self.fc1(x)))


class MaskedConvBlock3d(nn.Module):
    """Masked 3D Convolutional Block from ConvMAE."""
    def __init__(self, in_chans: int, mlp_ratio: int = 4, drop_path: float = 0.0):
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
# Position Encoding
# ============================================================================

def get_3d_sincos_pos_embed(embed_dim: int, grid_size: tuple) -> torch.Tensor:
    """Get 3D sinusoidal positional embeddings."""
    h, w, t = grid_size
    grid_h = torch.arange(h, dtype=torch.float32)
    grid_w = torch.arange(w, dtype=torch.float32)
    grid_t = torch.arange(t, dtype=torch.float32)
    
    grid = torch.stack(torch.meshgrid(grid_h, grid_w, grid_t, indexing='ij'), dim=0)
    grid = grid.reshape(3, -1).T
    
    dim_per_axis = embed_dim // 3
    dim_per_axis = dim_per_axis - (dim_per_axis % 2)
    
    omega = torch.arange(dim_per_axis // 2, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / (dim_per_axis // 2)))
    
    embeds = []
    for i in range(3):
        pos = grid[:, i:i+1]
        out = pos * omega
        emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)
        embeds.append(emb)
    
    pos_embed = torch.cat(embeds, dim=1)
    
    if pos_embed.shape[1] < embed_dim:
        pad = torch.zeros(pos_embed.shape[0], embed_dim - pos_embed.shape[1])
        pos_embed = torch.cat([pos_embed, pad], dim=1)
    
    return pos_embed.unsqueeze(0)


class PatchEmbed3d(nn.Module):
    """3D Patch Embedding."""
    def __init__(
        self,
        image_size: tuple,
        patch_size: tuple,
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
        batch, c, h, w, t = x.shape
        ph, pw, pt = self.patch_size
        gh, gw, gt = h // ph, w // pw, t // pt
        
        x = x.reshape(batch, c, gh, ph, gw, pw, gt, pt)
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()
        x = x.reshape(batch, gh * gw * gt, ph * pw * pt * c)
        
        x = self.proj(x)
        return x


# ============================================================================
# Transformer Blocks
# ============================================================================

class Attention(nn.Module):
    """Multi-head self-attention."""
    def __init__(self, dim: int, n_heads: int = 8, qkv_bias: bool = True,
                 attn_drop: float = 0.0, proj_drop: float = 0.0):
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
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(batch, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(nn.Module):
    """Multi-head cross-attention for decoder."""
    def __init__(self, dim: int, n_heads: int = 8, qkv_bias: bool = True,
                 attn_drop: float = 0.0, proj_drop: float = 0.0):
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
    def __init__(self, dim: int, n_heads: int, mlp_ratio: int = 4,
                 qkv_bias: bool = True, drop_path: float = 0.0):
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
    """Decoder block with cross-attention."""
    def __init__(self, dim: int, n_heads: int, mlp_ratio: int = 4,
                 qkv_bias: bool = True, drop_path: float = 0.0):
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
# CNN Encoder with Downsampling (matching single-view DownsampleEncoder)
# ============================================================================

class DownsampleEncoder(nn.Module):
    """CNN encoder with downsampling for 3D input - matches single-view exactly."""
    
    def __init__(
        self,
        image_size: tuple,
        in_chans: int,
        patch_size: tuple,
        scale_factor: tuple,
        conv_chans: list,
        conv_n_blocks: int,
        embed_dim: int,
    ):
        super().__init__()
        self.grad_ckpt = False
        
        # Build conv blocks
        # patch_sizes = [patch_size] + [scale_factor] * len(conv_chans)
        # This gives len(conv_chans) + 1 patch operations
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
        
        # Final patch embedding with scale_factor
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
        
        # Store grid info for later
        self.grid_size = grid_size
        self.n_patches = math.prod(grid_size)
        
        self.apply(init_weights)
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        for block in self.conv_blocks:
            block.patch_embed.set_grad_ckpt(enable)
            for conv in block.conv:
                conv.set_grad_ckpt(enable)
        self.patch_embed.set_grad_ckpt(enable)
        self.linear.set_grad_ckpt(enable)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Args:
            x: (batch, in_chans, H, W, T)
            mask: (batch, n_patches), not used in CNN stages
        
        Returns:
            skips: List of intermediate features
            x: (batch, n_patches, embed_dim)
        """
        skips = []
        
        for block in self.conv_blocks:
            x = block.patch_embed(x)
            for conv in block.conv:
                x = conv(x, None)
            skips.append(x)
        
        # Patch embedding
        x = self.patch_embed(x)
        x = self.linear(x) + self.pos_embed
        
        return skips, x


class MultiScaleFusion(nn.Module):
    """Fuse multi-scale features from CNN encoder - matches single-view exactly."""
    
    def __init__(
        self,
        image_size: tuple,
        patch_size: tuple,
        scale_factor: tuple,
        conv_chans: list,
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
    
    def forward(self, skips: list, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            skips: List of (batch, chans, H, W, T)
            x: (batch, n_patches, embed_dim)
            mask: (batch, n_patches), True=masked
        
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
# ViT Encoder and Decoder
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
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, mlp_ratio, qkv_bias, dpr[i])
            for i in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.embed_dim = embed_dim
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        for block in self.blocks:
            block.set_grad_ckpt(enable)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        return x


class ViTDecoder(nn.Module):
    """Vision Transformer Decoder for MAE with cross-attention."""
    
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
    
    def forward(self, x_q: torch.Tensor, x_kv: Optional[torch.Tensor], n_masked: int) -> torch.Tensor:
        """
        Args:
            x_q: Query tokens (batch, n_q, embed_dim) - mask tokens
            x_kv: Key/Value tokens (batch, n_kv, embed_dim) - visible tokens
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
# Mask Generation
# ============================================================================

def get_random_mask(batch_size: int, n_patches: int, mask_ratio: float, device: torch.device) -> torch.Tensor:
    """Generate random mask for MAE."""
    n_keep = int(n_patches * (1 - mask_ratio))
    
    noise = torch.rand(batch_size, n_patches, device=device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    
    mask = torch.ones(batch_size, n_patches, device=device, dtype=torch.bool)
    mask[:, :n_keep] = False
    mask = torch.gather(mask, dim=1, index=ids_restore)
    
    return mask


# ============================================================================
# Multi-View MAE (FIXED VERSION)
# ============================================================================

class MultiViewMAE(nn.Module):
    """
    Multi-view MAE for pretraining - FIXED VERSION.
    
    Key differences from broken version:
    1. Uses DownsampleEncoder (same as single-view) with correct downsample count
    2. Includes MultiScaleFusion for skip connections
    3. Uses cross-attention decoder (ViTDecoder with DecoderBlock)
    """
    
    def __init__(
        self,
        image_size: Tuple[int, int, int] = (224, 224, 20),
        in_chans: int = 1,
        patch_size: Tuple[int, int, int] = (4, 4, 4),
        scale_factor: Tuple[int, int, int] = (2, 2, 1),
        conv_chans: List[int] = [64, 128],
        conv_n_blocks: int = 2,
        enc_embed_dim: int = 768,
        enc_depth: int = 12,
        enc_n_heads: int = 12,
        dec_embed_dim: int = 512,
        dec_depth: int = 8,
        dec_n_heads: int = 16,
        mlp_ratio: int = 4,
        views: List[str] = VIEWS,
        mask_ratio: float = 0.75,
        norm_target: bool = False,
        cross_attn: bool = True,
    ):
        super().__init__()
        
        self.views = views
        self.mask_ratio = mask_ratio
        self.norm_target = norm_target
        self.cross_attn = cross_attn
        self.in_chans = in_chans
        
        # Calculate effective patch size (matching single-view formula)
        # patch_sizes = [patch_size] + [scale_factor] * len(conv_chans)
        # Total operations = len(conv_chans) + 1
        patch_sizes = [patch_size] + [scale_factor] * len(conv_chans)
        self.dec_patch_size = tuple(
            math.prod(ps[i] for ps in patch_sizes)
            for i in range(3)
        )
        
        # Calculate grid size
        grid_size = image_size
        for ps in patch_sizes:
            grid_size = tuple(s // p for s, p in zip(grid_size, ps))
        self.grid_size = grid_size
        self.n_patches = math.prod(grid_size)
        
        print(f"[MultiViewMAE FIXED] Config:")
        print(f"  image_size={image_size}, patch_size={patch_size}, scale_factor={scale_factor}")
        print(f"  conv_chans={conv_chans} ({len(conv_chans)} stages)")
        print(f"  patch_sizes={patch_sizes}")
        print(f"  dec_patch_size={self.dec_patch_size}")
        print(f"  grid_size={grid_size}, n_patches={self.n_patches}")
        
        # Separate CNN encoder per view (using DownsampleEncoder!)
        self.encoder_down = nn.ModuleDict({
            view: DownsampleEncoder(
                image_size=image_size,
                in_chans=in_chans,
                patch_size=patch_size,
                scale_factor=scale_factor,
                conv_chans=conv_chans,
                conv_n_blocks=conv_n_blocks,
                embed_dim=enc_embed_dim,
            )
            for view in views
        })
        
        # Separate MultiScaleFusion per view (WAS MISSING!)
        self.encoder_fusion = nn.ModuleDict({
            view: MultiScaleFusion(
                image_size=image_size,
                patch_size=patch_size,
                scale_factor=scale_factor,
                conv_chans=conv_chans,
                embed_dim=enc_embed_dim,
            )
            for view in views
        })
        
        # Shared ViT encoder
        self.encoder = ViTEncoder(
            embed_dim=enc_embed_dim,
            depth=enc_depth,
            n_heads=enc_n_heads,
            mlp_ratio=mlp_ratio,
        )
        
        # Decoder (matching single-view)
        self.dec_linear = Linear(enc_embed_dim, dec_embed_dim)
        
        # Decoder position embedding
        dec_pos_embed = get_3d_sincos_pos_embed(dec_embed_dim, grid_size)
        self.register_buffer('dec_pos_embed', dec_pos_embed)
        
        # Mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        
        # Cross-attention decoder (WAS USING SELF-ATTENTION BEFORE!)
        self.decoder = ViTDecoder(
            embed_dim=dec_embed_dim,
            depth=dec_depth,
            n_heads=dec_n_heads,
            mlp_ratio=mlp_ratio,
        )
        
        # Prediction head
        out_dim = math.prod(self.dec_patch_size) * in_chans
        self.pred_head = Linear(dec_embed_dim, out_dim)
        
        self.apply(init_weights)
        self.grad_ckpt = False
    
    def set_grad_ckpt(self, enable: bool = True):
        self.grad_ckpt = enable
        for view in self.views:
            self.encoder_down[view].set_grad_ckpt(enable)
            self.encoder_fusion[view].set_grad_ckpt(enable)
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
    
    def forward_single_view(
        self,
        x: torch.Tensor,
        view: str,
        mask_ratio: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """Forward pass for single view (matching single-view VTE_MAE.forward)."""
        if mask_ratio is None:
            mask_ratio = self.mask_ratio
        
        batch = x.shape[0]
        device = x.device
        
        # Encode with CNN
        skips, tokens = self.encoder_down[view](x)
        n_patches = tokens.shape[1]
        
        # Generate mask
        mask = get_random_mask(batch, n_patches, mask_ratio, device)
        n_keep = int(n_patches * (1 - mask_ratio))
        n_masked = n_patches - n_keep
        
        # Apply mask to tokens
        tokens_vis = tokens[~mask].reshape(batch, n_keep, -1)
        
        # ViT encoder forward
        tokens_enc = self.encoder(tokens_vis)
        
        # Skip CLS token for fusion
        tokens_enc_patches = tokens_enc[:, 1:, :]
        
        # Fuse with skip connections (WAS MISSING!)
        tokens_fused = self.encoder_fusion[view](skips, tokens_enc_patches, mask)
        
        # Project to decoder space
        tokens_dec = self.dec_linear(tokens_fused)
        
        # Add position embeddings and mask tokens
        vis_pos = self.dec_pos_embed.expand(batch, -1, -1)[~mask].reshape(batch, n_keep, -1)
        mask_pos = self.dec_pos_embed.expand(batch, -1, -1)[mask].reshape(batch, n_masked, -1)
        
        tokens_vis_dec = tokens_dec + vis_pos
        tokens_mask_dec = self.mask_token.expand(batch, n_masked, -1) + mask_pos
        
        # Decoder with cross-attention
        if self.cross_attn:
            # Query = [CLS, mask tokens], KV = visible tokens
            cls_token = tokens_enc[:, :1, :]
            cls_dec = self.dec_linear(cls_token)
            x_q = torch.cat([cls_dec, tokens_mask_dec], dim=1)
            pred = self.decoder(x_q, tokens_vis_dec, n_masked)
        else:
            # Self-attention fallback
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
            'mse_loss': loss.detach(),
            'n_masked': torch.tensor(n_masked, device=device),
            'n_keep': torch.tensor(n_keep, device=device),
        }
        
        return loss, pred, mask, metrics
    
    def forward(
        self,
        x: torch.Tensor,
        view: str = None,
        mask_ratio: float = 0.75,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Forward pass (single view)."""
        if view is None:
            view = self.views[0]
        return self.forward_single_view(x, view, mask_ratio)


# ============================================================================
# View Fusion for Classification
# ============================================================================

class ViewFusion(nn.Module):
    """
    Fuse features from multiple views using simple averaging.
    """
    
    def __init__(self, embed_dim: int = 768, n_views: int = N_VIEWS, fusion_type: str = 'mean'):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_views = n_views
        self.fusion_type = fusion_type
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, view_features: Dict[str, torch.Tensor], view_mask: torch.Tensor) -> torch.Tensor:
        B = view_mask.shape[0]
        device = view_mask.device
        
        # Stack features: (B, n_views, embed_dim)
        stacked = torch.zeros(B, self.n_views, self.embed_dim, device=device)
        for i, view in enumerate(VIEWS):
            if view in view_features:
                stacked[:, i, :] = view_features[view]
        
        # Mask for available views
        mask_expanded = view_mask.unsqueeze(-1).float()
        n_available = mask_expanded.sum(dim=1, keepdim=True).clamp(min=1)
        fused = (stacked * mask_expanded).sum(dim=1) / n_available.squeeze(-1)
        
        return self.norm(fused)


# ============================================================================
# Multi-View Classifier with Late Fusion
# ============================================================================

class MultiViewVTEClassifier(nn.Module):
    """
    Multi-view VTE classifier using LATE FUSION.
    
    This approach is more stable for small datasets:
    1. Each view gets its own complete encoder + classifier
    2. Final prediction is the average of per-view predictions
    3. This ensures each view contributes independently
    
    Key insight: Instead of fusing features and then classifying,
    we classify each view separately and fuse the predictions.
    """
    
    def __init__(
        self,
        image_size: Tuple[int, int, int] = (224, 224, 20),
        in_chans: int = 1,
        patch_size: Tuple[int, int, int] = (4, 4, 4),
        scale_factor: Tuple[int, int, int] = (2, 2, 1),
        conv_chans: List[int] = [64, 128],
        conv_n_blocks: int = 2,
        enc_embed_dim: int = 768,
        enc_depth: int = 12,
        enc_n_heads: int = 12,
        mlp_ratio: int = 4,
        num_classes: int = 2,
        drop_path: float = 0.1,
        views: List[str] = VIEWS,
        fusion_type: str = 'mean',  # 'mean' for feature fusion, 'late' for logit fusion
    ):
        super().__init__()
        
        self.views = views
        self.embed_dim = enc_embed_dim
        self.fusion_type = fusion_type
        self.num_classes = num_classes
        
        # Separate CNN encoder per view
        self.encoder_down = nn.ModuleDict({
            view: DownsampleEncoder(
                image_size=image_size,
                in_chans=in_chans,
                patch_size=patch_size,
                scale_factor=scale_factor,
                conv_chans=conv_chans,
                conv_n_blocks=conv_n_blocks,
                embed_dim=enc_embed_dim,
            )
            for view in views
        })
        
        # Separate MultiScaleFusion per view
        self.encoder_fusion = nn.ModuleDict({
            view: MultiScaleFusion(
                image_size=image_size,
                patch_size=patch_size,
                scale_factor=scale_factor,
                conv_chans=conv_chans,
                embed_dim=enc_embed_dim,
            )
            for view in views
        })
        
        # Shared ViT encoder
        self.encoder = ViTEncoder(
            embed_dim=enc_embed_dim,
            depth=enc_depth,
            n_heads=enc_n_heads,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
        )
        
        if fusion_type == 'late':
            # LATE FUSION: Per-view classification heads
            self.view_heads = nn.ModuleDict({
                view: nn.Sequential(
                    nn.LayerNorm(enc_embed_dim),
                    nn.Linear(enc_embed_dim, num_classes),
                )
                for view in views
            })
            self.view_fusion = None
            self.head = None
        else:
            # EARLY FUSION: Single classification head after view fusion
            self.view_fusion = ViewFusion(
                embed_dim=enc_embed_dim,
                n_views=len(views),
                fusion_type='mean',
            )
            self.head = nn.Sequential(
                nn.LayerNorm(enc_embed_dim),
                nn.Linear(enc_embed_dim, num_classes),
            )
            self.view_heads = None
        
        self.apply(init_weights)
    
    def encode_view(self, x: torch.Tensor, view: str) -> torch.Tensor:
        """Encode a single view to features."""
        # CNN encoder
        skips, tokens = self.encoder_down[view](x)
        
        # ViT encoder  
        tokens_enc = self.encoder(tokens)
        
        # MultiScale fusion
        tokens_fused = self.encoder_fusion[view](skips, tokens_enc[:, 1:, :], None)
        
        # Feature extraction
        cls_token = tokens_enc[:, 0, :]
        patch_mean = tokens_fused.mean(dim=1)
        features = cls_token + patch_mean
        
        return features
    
    def forward(self, views_data: Dict[str, torch.Tensor], view_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with late or early fusion.
        """
        B = view_mask.shape[0]
        device = view_mask.device
        
        if self.fusion_type == 'late':
            # LATE FUSION: Get logits per view, then average
            all_logits = torch.zeros(B, len(self.views), self.num_classes, device=device)
            
            for i, view in enumerate(self.views):
                if view not in views_data:
                    continue
                
                view_available = view_mask[:, i]  # (B,) boolean
                
                if not view_available.any():
                    continue
                
                if view_available.all():
                    features = self.encode_view(views_data[view], view)
                    logits = self.view_heads[view](features)
                    all_logits[:, i, :] = logits
                else:
                    # Mixed batch
                    valid_indices = view_available.nonzero(as_tuple=True)[0]
                    valid_data = views_data[view][valid_indices]
                    valid_features = self.encode_view(valid_data, view)
                    valid_logits = self.view_heads[view](valid_features)
                    all_logits[valid_indices, i, :] = valid_logits
            
            # Average logits across available views
            # view_mask: (B, n_views), True = available
            mask_expanded = view_mask.unsqueeze(-1).float()  # (B, n_views, 1)
            n_available = mask_expanded.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1, 1)
            
            # Weighted average of logits
            logits = (all_logits * mask_expanded).sum(dim=1) / n_available.squeeze(-1)
            
            return logits
        
        else:
            # EARLY FUSION: Fuse features, then classify
            view_features = {}
            
            for i, view in enumerate(self.views):
                if view not in views_data:
                    continue
                
                view_available = view_mask[:, i]
                
                if not view_available.any():
                    continue
                
                if view_available.all():
                    view_features[view] = self.encode_view(views_data[view], view)
                else:
                    valid_indices = view_available.nonzero(as_tuple=True)[0]
                    valid_data = views_data[view][valid_indices]
                    valid_features = self.encode_view(valid_data, view)
                    
                    full_features = torch.zeros(B, self.embed_dim, device=device, dtype=valid_features.dtype)
                    full_features[valid_indices] = valid_features
                    view_features[view] = full_features
            
            fused = self.view_fusion(view_features, view_mask)
            logits = self.head(fused)
            
            return logits
    
    def forward_with_diagnostics(self, views_data: Dict[str, torch.Tensor], view_mask: torch.Tensor) -> Dict:
        """
        Forward pass with detailed diagnostics at each stage.
        Use this to debug collapsed outputs.
        """
        B = view_mask.shape[0]
        device = view_mask.device
        diagnostics = {}
        
        for i, view in enumerate(self.views):
            if view not in views_data:
                continue
            
            view_available = view_mask[:, i]
            if not view_available.any():
                continue
            
            x = views_data[view]
            
            # Input stats
            diagnostics[f'{view}_input_mean'] = x.mean().item()
            diagnostics[f'{view}_input_std'] = x.std().item()
            
            # CNN encoder
            skips, tokens = self.encoder_down[view](x)
            diagnostics[f'{view}_tokens_mean'] = tokens.mean().item()
            diagnostics[f'{view}_tokens_std'] = tokens.std().item()
            
            # ViT encoder
            tokens_enc = self.encoder(tokens)
            cls_token = tokens_enc[:, 0, :]
            diagnostics[f'{view}_cls_mean'] = cls_token.mean().item()
            diagnostics[f'{view}_cls_std'] = cls_token.std().item()
            
            # Per-sample CLS variance (critical!)
            diagnostics[f'{view}_cls_sample_std'] = cls_token.std(dim=0).mean().item()
            
            # MultiScale fusion
            tokens_fused = self.encoder_fusion[view](skips, tokens_enc[:, 1:, :], None)
            patch_mean = tokens_fused.mean(dim=1)
            diagnostics[f'{view}_patch_mean_std'] = patch_mean.std(dim=0).mean().item()
            
            # Features
            features = cls_token + patch_mean
            diagnostics[f'{view}_features_mean'] = features.mean().item()
            diagnostics[f'{view}_features_std'] = features.std().item()
            diagnostics[f'{view}_features_sample_std'] = features.std(dim=0).mean().item()
            
            # Logits (if late fusion)
            if self.view_heads is not None:
                logits = self.view_heads[view](features)
                probs = F.softmax(logits, dim=1)[:, 1]
                diagnostics[f'{view}_probs_mean'] = probs.mean().item()
                diagnostics[f'{view}_probs_std'] = probs.std().item()
        
        return diagnostics
    
    def load_pretrained(self, ckpt_path: str, view: str = None, strict: bool = False):
        """Load pretrained weights from MAE checkpoint."""
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if 'model' in state_dict:
            state_dict = state_dict['model']
        
        if view is not None:
            # Load for specific view
            views_to_load = [view]
        else:
            views_to_load = self.views
        
        for v in views_to_load:
            # Load encoder_down
            enc_dict = {}
            fusion_dict = {}
            
            for k, val in state_dict.items():
                if k.startswith(f'encoder_down.{v}.'):
                    new_k = k.replace(f'encoder_down.{v}.', '')
                    enc_dict[new_k] = val
                elif k.startswith(f'encoder_fusion.{v}.'):
                    new_k = k.replace(f'encoder_fusion.{v}.', '')
                    fusion_dict[new_k] = val
            
            if enc_dict:
                missing, unexpected = self.encoder_down[v].load_state_dict(enc_dict, strict=False)
                print(f"Loaded encoder_down for {v}. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
            
            if fusion_dict:
                missing, unexpected = self.encoder_fusion[v].load_state_dict(fusion_dict, strict=False)
                print(f"Loaded encoder_fusion for {v}. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
        
        # Load shared ViT encoder
        vit_dict = {}
        for k, val in state_dict.items():
            if k.startswith('encoder.'):
                new_k = k.replace('encoder.', '')
                vit_dict[new_k] = val
        
        if vit_dict:
            missing, unexpected = self.encoder.load_state_dict(vit_dict, strict=False)
            print(f"Loaded ViT encoder. Missing: {len(missing)}, Unexpected: {len(unexpected)}")


# ============================================================================
# Model Factory
# ============================================================================

def get_model_config(size: str) -> dict:
    configs = {
        'tiny': {
            'enc_embed_dim': 192, 'enc_depth': 4, 'enc_n_heads': 4,
            'dec_embed_dim': 128, 'dec_depth': 2, 'dec_n_heads': 4,
        },
        'small': {
            'enc_embed_dim': 384, 'enc_depth': 6, 'enc_n_heads': 6,
            'dec_embed_dim': 256, 'dec_depth': 4, 'dec_n_heads': 8,
        },
        'base': {
            'enc_embed_dim': 768, 'enc_depth': 12, 'enc_n_heads': 12,
            'dec_embed_dim': 512, 'dec_depth': 8, 'dec_n_heads': 16,
        },
    }
    return configs[size]


def build_multiview_mae(config: DictConfig) -> MultiViewMAE:
    """Build multi-view MAE from config."""
    model_cfg = get_model_config(config.model.size)
    views = config.data.get('views', VIEWS)
    
    return MultiViewMAE(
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
        views=views,
        mask_ratio=config.model.get('mask_ratio', 0.75),
        norm_target=config.model.get('norm_target', False),
        cross_attn=config.model.get('cross_attn', True),
    )


def build_multiview_classifier(config: DictConfig) -> MultiViewVTEClassifier:
    """Build multi-view classifier from config."""
    model_cfg = get_model_config(config.model.size)
    views = config.data.get('views', VIEWS)
    
    # Fusion type: 'mean' (default, stable), 'weighted', 'concat', 'max'
    fusion_type = config.model.get('fusion_type', 'mean')
    
    return MultiViewVTEClassifier(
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
        views=views,
        fusion_type=fusion_type,
    )