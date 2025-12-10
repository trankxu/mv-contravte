"""Memory profiling utility for debugging OOM issues.

Usage:
    python scripts/profile_memory.py --config configs/pretrain_multiview_config.yaml
"""

import argparse
import torch
import torch.nn as nn
from omegaconf import OmegaConf

import sys
sys.path.insert(0, '.')

from src.model_multiview import (
    build_multiview_mae, build_multiview_classifier,
    ViewCNNEncoder, SharedViTEncoder, MultiViewMAE, VIEWS
)


def get_gpu_memory_mb():
    """Get current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0


def get_gpu_memory_reserved_mb():
    """Get reserved GPU memory in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_reserved() / 1024 / 1024
    return 0


def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_size(num_params):
    """Format parameter count."""
    if num_params >= 1e9:
        return f"{num_params/1e9:.2f}B"
    elif num_params >= 1e6:
        return f"{num_params/1e6:.2f}M"
    elif num_params >= 1e3:
        return f"{num_params/1e3:.2f}K"
    return str(num_params)


def profile_model(config):
    """Profile model memory usage."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE ANALYSIS")
    print("="*60)
    
    # Calculate dimensions
    image_size = tuple(config.model.image_size)
    patch_size = tuple(config.model.patch_size)
    scale_factor = tuple(config.model.scale_factor)
    conv_chans = list(config.model.enc_conv_chans)
    n_downsamples = len(conv_chans) - 1
    
    print(f"\nInput: {image_size}")
    print(f"Patch size: {patch_size}")
    print(f"Scale factor: {scale_factor}")
    print(f"Conv channels: {conv_chans} ({len(conv_chans)} stages, {n_downsamples} downsamples)")
    
    # Calculate grid size after all operations
    # After patch_embed: image_size / patch_size
    # After each downsample: / scale_factor
    
    h = image_size[0] // patch_size[0]
    w = image_size[1] // patch_size[1]
    t = image_size[2] // patch_size[2]
    
    print(f"\nAfter patch_embed: {h} × {w} × {t}")
    
    for i in range(n_downsamples):
        h = h // scale_factor[0]
        w = w // scale_factor[1]
        t = t // scale_factor[2]
        print(f"After downsample {i+1}: {h} × {w} × {t}")
    
    n_patches = h * w * t
    print(f"\n>>> Final n_patches = {h} × {w} × {t} = {n_patches}")
    print(f">>> Attention memory ∝ n² = {n_patches}² = {n_patches**2:,}")
    
    # Memory estimate for attention
    # attention = softmax(QK^T / sqrt(d)) @ V
    # QK^T shape: (B, heads, N, N) in float32 = 4 bytes
    batch_size = config.train.batch_size
    n_heads = {'tiny': 4, 'small': 6, 'base': 12}[config.model.size]
    
    attention_memory_mb = batch_size * n_heads * n_patches * n_patches * 4 / 1024 / 1024
    print(f"\nEstimated attention memory (batch={batch_size}, heads={n_heads}):")
    print(f"  Per layer: {attention_memory_mb:.1f} MB")
    print(f"  Total encoder (12 layers): {attention_memory_mb * 12:.1f} MB")
    
    print("\n" + "="*60)
    print("BUILDING MODEL")
    print("="*60)
    
    # Build model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    mem_before = get_gpu_memory_mb()
    
    model = build_multiview_mae(config)
    
    # Profile each component
    print("\nComponent parameter counts:")
    
    # CNN encoders
    total_cnn_params = 0
    for view in model.cnn_encoders:
        params = count_parameters(model.cnn_encoders[view])
        total_cnn_params += params
        print(f"  CNN encoder ({view}): {format_size(params)}")
    print(f"  CNN encoders total: {format_size(total_cnn_params)}")
    
    # ViT encoder
    vit_params = count_parameters(model.vit_encoder)
    print(f"  ViT encoder: {format_size(vit_params)}")
    
    # Decoder
    dec_params = sum(count_parameters(b) for b in model.decoder_blocks)
    dec_params += model.mask_token.numel() + model.dec_pos_embed.numel()
    dec_params += count_parameters(model.dec_proj) + count_parameters(model.dec_norm)
    dec_params += count_parameters(model.pred_head)
    print(f"  Decoder: {format_size(dec_params)}")
    
    total_params = count_parameters(model)
    print(f"\n  TOTAL: {format_size(total_params)}")
    
    # Move to GPU and measure
    model = model.to(device)
    mem_after_model = get_gpu_memory_mb()
    print(f"\nGPU memory after model load: {mem_after_model:.1f} MB")
    
    print("\n" + "="*60)
    print("FORWARD PASS MEMORY TEST")
    print("="*60)
    
    # Create dummy input
    batch_size = config.train.batch_size
    print(f"\nTesting with batch_size={batch_size}")
    
    x = torch.randn(batch_size, 1, *image_size, device=device)
    print(f"Input tensor: {x.shape}, {x.numel() * 4 / 1024 / 1024:.1f} MB")
    
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    
    try:
        model.train()
        
        # Test forward pass for one view
        view = '4ch'
        print(f"\nForward pass for view '{view}'...")
        
        loss, pred, mask, metrics = model.forward_single_view(x, view, mask_ratio=0.75)
        
        mem_after_forward = get_gpu_memory_mb()
        peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0
        
        print(f"  Loss: {loss.item():.4f}")
        print(f"  Pred shape: {pred.shape}")
        print(f"  Mask shape: {mask.shape}")
        print(f"\nGPU memory after forward: {mem_after_forward:.1f} MB")
        print(f"Peak GPU memory: {peak_mem:.1f} MB")
        
        # Test backward
        print("\nBackward pass...")
        loss.backward()
        
        mem_after_backward = get_gpu_memory_mb()
        peak_mem_backward = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0
        
        print(f"GPU memory after backward: {mem_after_backward:.1f} MB")
        print(f"Peak GPU memory: {peak_mem_backward:.1f} MB")
        
        print("\n✅ SUCCESS! Model fits in memory.")
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"\n❌ OUT OF MEMORY!")
            print(f"Error: {e}")
            
            # Suggestions
            print("\nSuggestions:")
            print("1. Reduce batch_size")
            print("2. Use more conv_chans stages (e.g., [64, 128, 256, 512]) to reduce n_patches")
            print("3. Use gradient checkpointing")
            print("4. Use mixed precision (fp16)")
        else:
            raise
    
    print("\n" + "="*60)
    print("COMPARISON: Different conv_chans configurations")
    print("="*60)
    
    configs_to_test = [
        [64, 128],           # 1 downsample
        [64, 128, 256],      # 2 downsamples
        [64, 128, 256, 512], # 3 downsamples
    ]
    
    for conv_chans_test in configs_to_test:
        n_ds = len(conv_chans_test) - 1
        h = image_size[0] // patch_size[0]
        w = image_size[1] // patch_size[1]
        t = image_size[2] // patch_size[2]
        
        for _ in range(n_ds):
            h = h // scale_factor[0]
            w = w // scale_factor[1]
            t = t // scale_factor[2]
        
        n_patches = h * w * t
        attn_mem = batch_size * n_heads * n_patches * n_patches * 4 / 1024 / 1024
        
        print(f"\nconv_chans={conv_chans_test}")
        print(f"  Grid: {h}×{w}×{t} = {n_patches} patches")
        print(f"  Attention memory (per layer): {attn_mem:.1f} MB")
        print(f"  Estimated total forward: ~{attn_mem * 12 * 2:.0f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=None)
    args = parser.parse_args()
    
    config = OmegaConf.load(args.config)
    
    if args.batch_size:
        config.train.batch_size = args.batch_size
    
    profile_model(config)


if __name__ == '__main__':
    main()