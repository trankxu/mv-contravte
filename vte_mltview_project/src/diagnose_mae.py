"""Diagnostic script for MAE pretraining pipeline.

Checks:
1. Data normalization ranges
2. Patchify/unpatchify consistency
3. Model prediction ranges
4. Loss computation correctness
"""

import sys
sys.path.insert(0, '.')

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from omegaconf import OmegaConf

from src.model_multiview import build_multiview_mae, MultiViewMAE
from src.dataset_multiview import SingleViewVTEDataset, MultiViewTemporalTransform


def diagnose_data(config, labels_csv):
    """Check data loading and normalization."""
    print("=" * 60)
    print("DIAGNOSING DATA PIPELINE")
    print("=" * 60)
    
    labels_df = pd.read_csv(labels_csv)
    views = config.data.get('views', ['2ch', '3ch', '4ch'])
    labels_df = labels_df[labels_df['view'].isin(views)]
    
    # Dataset WITHOUT transform
    dataset_raw = SingleViewVTEDataset(
        data_root=config.data.root_dir,
        labels_df=labels_df,
        n_frames=config.data.n_frames,
        image_size=tuple(config.data.image_size),
        transform=None,  # No augmentation
        views=views,
        include_uncertain=True,
    )
    
    # Dataset WITH transform
    transform = MultiViewTemporalTransform(
        random_horizontal_flip=config.transform.get('random_horizontal_flip', 0.5),
        random_rotation=config.transform.get('random_rotation', 15),
        random_scale=tuple(config.transform.get('random_scale', [0.9, 1.1])),
        random_translate=tuple(config.transform.get('random_translate', [0.1, 0.1])),
        random_gamma=tuple(config.transform.get('random_gamma', [0.8, 1.2])),
        random_brightness=config.transform.get('random_brightness', 0.2),
        random_contrast=config.transform.get('random_contrast', 0.2),
    )
    
    dataset_aug = SingleViewVTEDataset(
        data_root=config.data.root_dir,
        labels_df=labels_df,
        n_frames=config.data.n_frames,
        image_size=tuple(config.data.image_size),
        transform=transform,
        views=views,
        include_uncertain=True,
    )
    
    # Check multiple samples
    print("\n--- Raw data (no augmentation) ---")
    for i in range(min(5, len(dataset_raw))):
        sample = dataset_raw[i]
        img = sample['image']
        print(f"Sample {i}: shape={img.shape}, min={img.min():.3f}, max={img.max():.3f}, mean={img.mean():.3f}")
    
    print("\n--- Augmented data ---")
    for i in range(min(5, len(dataset_aug))):
        sample = dataset_aug[i]
        img = sample['image']
        print(f"Sample {i}: shape={img.shape}, min={img.min():.3f}, max={img.max():.3f}, mean={img.mean():.3f}")
    
    # Note: Dataset normalizes with (x - 0.5) / 0.5, so range should be [-1, 1]
    print("\n[NOTE] Dataset applies normalization: (x - 0.5) / 0.5")
    print("[NOTE] Expected range after normalization: [-1, 1]")
    
    return dataset_raw, dataset_aug


def diagnose_patchify(model, sample_image):
    """Check patchify/unpatchify consistency."""
    print("\n" + "=" * 60)
    print("DIAGNOSING PATCHIFY/UNPATCHIFY")
    print("=" * 60)
    
    B, C, H, W, T = sample_image.shape
    print(f"Input shape: {sample_image.shape}")
    print(f"Input range: [{sample_image.min():.3f}, {sample_image.max():.3f}]")
    
    # Patchify
    patches = model.patchify(sample_image)
    print(f"\nPatchified shape: {patches.shape}")
    print(f"Patches range: [{patches.min():.3f}, {patches.max():.3f}]")
    
    # Expected dimensions
    eff_patch = model.effective_patch_size
    ph, pw, pt = eff_patch
    gh, gw, gt = H // ph, W // pw, T // pt
    expected_n_patches = gh * gw * gt
    expected_patch_dim = C * ph * pw * pt
    
    print(f"\nExpected:")
    print(f"  effective_patch_size: {eff_patch}")
    print(f"  grid: {gh}x{gw}x{gt} = {expected_n_patches} patches")
    print(f"  patch_dim: {C}*{ph}*{pw}*{pt} = {expected_patch_dim}")
    print(f"  patches shape: ({B}, {expected_n_patches}, {expected_patch_dim})")
    
    actual_n_patches = patches.shape[1]
    actual_patch_dim = patches.shape[2]
    
    if actual_n_patches != expected_n_patches or actual_patch_dim != expected_patch_dim:
        print(f"\n[ERROR] Shape mismatch!")
        print(f"  Actual: ({B}, {actual_n_patches}, {actual_patch_dim})")
    else:
        print(f"\n[OK] Patchify dimensions correct")
    
    # Try to unpatchify
    try:
        unpatch = patches.reshape(B, gh, gw, gt, C, ph, pw, pt)
        unpatch = unpatch.permute(0, 4, 1, 5, 2, 6, 3, 7)
        unpatch = unpatch.reshape(B, C, gh*ph, gw*pw, gt*pt)
        
        # Check reconstruction
        diff = (sample_image - unpatch).abs().max()
        print(f"\nUnpatchify reconstruction error: {diff:.6f}")
        if diff < 1e-5:
            print("[OK] Patchify/Unpatchify is perfectly reversible")
        else:
            print("[WARNING] Patchify/Unpatchify has error")
    except Exception as e:
        print(f"\n[ERROR] Unpatchify failed: {e}")


def diagnose_forward_pass(model, sample_image, view='4ch'):
    """Check forward pass and predictions."""
    print("\n" + "=" * 60)
    print("DIAGNOSING FORWARD PASS")
    print("=" * 60)
    
    model.eval()
    device = next(model.parameters()).device
    sample_image = sample_image.to(device)
    
    print(f"Input shape: {sample_image.shape}")
    print(f"Input range: [{sample_image.min():.3f}, {sample_image.max():.3f}]")
    
    with torch.no_grad():
        # Get CNN encoder output
        tokens, _ = model.cnn_encoders[view](sample_image)
        print(f"\nCNN encoder output:")
        print(f"  shape: {tokens.shape}")
        print(f"  range: [{tokens.min():.3f}, {tokens.max():.3f}]")
        print(f"  mean: {tokens.mean():.3f}, std: {tokens.std():.3f}")
        
        # Full forward pass
        loss, pred, mask, metrics = model.forward_single_view(sample_image, view)
        
        print(f"\nMask:")
        print(f"  shape: {mask.shape}")
        print(f"  n_masked: {mask.sum().item()} / {mask.numel()}")
        print(f"  mask_ratio: {mask.float().mean():.3f}")
        
        print(f"\nPrediction:")
        print(f"  shape: {pred.shape}")
        print(f"  range: [{pred.min():.3f}, {pred.max():.3f}]")
        print(f"  mean: {pred.mean():.3f}, std: {pred.std():.3f}")
        
        # Get target
        target = model.patchify(sample_image)
        print(f"\nTarget (patchified input):")
        print(f"  shape: {target.shape}")
        print(f"  range: [{target.min():.3f}, {target.max():.3f}]")
        print(f"  mean: {target.mean():.3f}, std: {target.std():.3f}")
        
        # Check if norm_target is applied
        if model.norm_target:
            print("\n[INFO] norm_target=True, target patches are normalized per-patch")
            mean = target.mean(dim=-1, keepdim=True)
            std = target.std(dim=-1, keepdim=True)
            target_norm = (target - mean) / (std + 1e-6)
            print(f"  Normalized target range: [{target_norm.min():.3f}, {target_norm.max():.3f}]")
        else:
            print("\n[INFO] norm_target=False, using raw target patches")
        
        # Loss breakdown
        masked_pred = pred[mask]
        masked_target = target[mask]
        
        if model.norm_target:
            mean = target.mean(dim=-1, keepdim=True)
            std = target.std(dim=-1, keepdim=True)
            target_norm = (target - mean) / (std + 1e-6)
            masked_target = target_norm[mask]
        
        print(f"\nLoss computation:")
        print(f"  Masked pred range: [{masked_pred.min():.3f}, {masked_pred.max():.3f}]")
        print(f"  Masked target range: [{masked_target.min():.3f}, {masked_target.max():.3f}]")
        print(f"  MSE loss: {loss.item():.4f}")
        
        # Check if prediction range matches target range
        pred_range = pred.max() - pred.min()
        target_range = target.max() - target.min()
        print(f"\n  Prediction range span: {pred_range:.3f}")
        print(f"  Target range span: {target_range:.3f}")
        
        if abs(pred.mean() - masked_target.mean()) > 0.5:
            print(f"\n[WARNING] Large mean difference between pred and target!")
            print(f"  This suggests the model output range doesn't match target range")
            print(f"  Consider enabling norm_target=True or adjusting model output")


def diagnose_issue_summary(model, sample_image):
    """Summarize potential issues."""
    print("\n" + "=" * 60)
    print("POTENTIAL ISSUES SUMMARY")
    print("=" * 60)
    
    issues = []
    
    # Check 1: Data range
    if sample_image.min() < -1.5 or sample_image.max() > 1.5:
        issues.append("Data range seems off (expected ~[-1, 1] after normalization)")
    
    # Check 2: norm_target
    if not model.norm_target:
        issues.append("norm_target=False: Target patches are NOT normalized. Consider setting to True.")
    
    # Check 3: Very dark images
    if sample_image.mean() < -0.5:
        issues.append(f"Images appear very dark (mean={sample_image.mean():.3f}). Check brightness/gamma transforms.")
    
    # Check 4: Effective patch size
    eff = model.effective_patch_size
    if eff[0] > 32 or eff[1] > 32:
        issues.append(f"Large effective patch size {eff} may make reconstruction hard")
    
    if issues:
        print("\nPotential issues found:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    else:
        print("\nNo obvious issues found. Model should be learning.")
    
    print("\n" + "=" * 60)
    print("RECOMMENDATIONS")
    print("=" * 60)
    print("""
1. Enable norm_target=True in config:
   - This normalizes each patch independently
   - Helps with varying brightness across patches
   - Standard practice in MAE

2. Reduce augmentation intensity:
   random_brightness: 0.1  (was 0.2)
   random_contrast: 0.1    (was 0.2)
   random_gamma: [0.9, 1.1] (was [0.8, 1.2])

3. For visualization, disable normalization to see true reconstruction:
   - The model predicts normalized patches
   - Need to denormalize for visualization
""")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--labels_csv', type=str, required=True)
    parser.add_argument('--data_root', type=str, default=None)
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    if args.data_root:
        config.data.root_dir = args.data_root
    
    print("Configuration:")
    print(f"  norm_target: {config.model.get('norm_target', False)}")
    print(f"  mask_ratio: {config.model.mask_ratio}")
    print(f"  patch_size: {config.model.patch_size}")
    print(f"  scale_factor: {config.model.scale_factor}")
    print(f"  conv_chans: {config.model.enc_conv_chans}")
    
    # Check data
    dataset_raw, dataset_aug = diagnose_data(config, args.labels_csv)
    
    # Build model
    print("\n" + "=" * 60)
    print("BUILDING MODEL")
    print("=" * 60)
    model = build_multiview_mae(config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Get a sample
    sample = dataset_aug[0]
    sample_image = sample['image'].unsqueeze(0)  # (1, C, H, W, T)
    view = sample['view']
    print(f"\nUsing sample view: {view}")
    
    # Run diagnostics
    diagnose_patchify(model, sample_image.to(device))
    diagnose_forward_pass(model, sample_image, view)
    diagnose_issue_summary(model, sample_image.to(device))


if __name__ == '__main__':
    main()