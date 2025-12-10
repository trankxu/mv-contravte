"""
Quick diagnostic to compare single-view vs multi-view model architectures.

This script:
1. Creates both models with identical config
2. Runs the same input through both
3. Compares intermediate outputs to find where they diverge

Usage:
    python src/diagnose_architecture.py --config configs/finetune_config.yaml
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

# Import both models
from src.model import VTE_Classifier, build_classifier_model
from src.model_multiview import MultiViewVTEClassifier, build_multiview_classifier, VIEWS


def compare_architectures(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create random input
    B = 4
    C = config.model.in_chans
    H, W, T = config.model.image_size
    
    # Same random input for both models
    torch.manual_seed(42)
    x = torch.randn(B, C, H, W, T).to(device)
    
    print("="*60)
    print("ARCHITECTURE COMPARISON: Single-View vs Multi-View")
    print("="*60)
    print(f"\nInput shape: {list(x.shape)}")
    print(f"Input stats: mean={x.mean():.4f}, std={x.std():.4f}")
    
    # ========== SINGLE-VIEW MODEL ==========
    print("\n" + "-"*60)
    print("SINGLE-VIEW MODEL (working)")
    print("-"*60)
    
    single_model = build_classifier_model(config).to(device)
    single_model.eval()
    
    with torch.no_grad():
        # Step through single-view model
        skips, tokens = single_model.encoder_down(x)
        print(f"1. encoder_down:")
        print(f"   tokens: shape={list(tokens.shape)}, mean={tokens.mean():.4f}, std={tokens.std():.4f}")
        print(f"   sample_std (across dim 0): {tokens.std(dim=0).mean():.6f}")
        
        tokens_enc = single_model.encoder(tokens)
        cls_token = tokens_enc[:, 0, :]
        print(f"2. encoder (ViT):")
        print(f"   cls_token: shape={list(cls_token.shape)}, mean={cls_token.mean():.4f}, std={cls_token.std():.4f}")
        print(f"   cls sample_std: {cls_token.std(dim=0).mean():.6f}")
        
        tokens_fused = single_model.encoder_fusion(skips, tokens_enc[:, 1:, :], None)
        patch_mean = tokens_fused.mean(dim=1)
        print(f"3. encoder_fusion + mean:")
        print(f"   patch_mean: mean={patch_mean.mean():.4f}, std={patch_mean.std():.4f}")
        print(f"   patch sample_std: {patch_mean.std(dim=0).mean():.6f}")
        
        features = cls_token + patch_mean
        print(f"4. features (cls + patch_mean):")
        print(f"   features: mean={features.mean():.4f}, std={features.std():.4f}")
        print(f"   feature sample_std: {features.std(dim=0).mean():.6f}")
        
        logits = single_model.head(features)
        probs = F.softmax(logits, dim=1)[:, 1]
        print(f"5. classification:")
        print(f"   logits: mean={logits.mean():.4f}, std={logits.std():.4f}")
        print(f"   probs: mean={probs.mean():.4f}, std={probs.std():.6f}")
        print(f"   unique probs: {len(torch.unique(probs))}/{B}")
    
    # ========== MULTI-VIEW MODEL ==========
    print("\n" + "-"*60)
    print("MULTI-VIEW MODEL (potentially broken)")
    print("-"*60)
    
    config_mv = config.copy()
    config_mv.model.fusion_type = 'late'
    multi_model = build_multiview_classifier(config_mv).to(device)
    multi_model.eval()
    
    # Use same input for 4ch view only
    views_data = {'4ch': x}
    view_mask = torch.zeros(B, 3, dtype=torch.bool, device=device)
    view_mask[:, 2] = True  # Only 4ch available
    
    with torch.no_grad():
        # Step through multi-view model for 4ch
        view = '4ch'
        skips_mv, tokens_mv = multi_model.encoder_down[view](x)
        print(f"1. encoder_down[{view}]:")
        print(f"   tokens: shape={list(tokens_mv.shape)}, mean={tokens_mv.mean():.4f}, std={tokens_mv.std():.4f}")
        print(f"   sample_std: {tokens_mv.std(dim=0).mean():.6f}")
        
        tokens_enc_mv = multi_model.encoder(tokens_mv)
        cls_token_mv = tokens_enc_mv[:, 0, :]
        print(f"2. encoder (shared ViT):")
        print(f"   cls_token: mean={cls_token_mv.mean():.4f}, std={cls_token_mv.std():.4f}")
        print(f"   cls sample_std: {cls_token_mv.std(dim=0).mean():.6f}")
        
        tokens_fused_mv = multi_model.encoder_fusion[view](skips_mv, tokens_enc_mv[:, 1:, :], None)
        patch_mean_mv = tokens_fused_mv.mean(dim=1)
        print(f"3. encoder_fusion[{view}] + mean:")
        print(f"   patch_mean: mean={patch_mean_mv.mean():.4f}, std={patch_mean_mv.std():.4f}")
        print(f"   patch sample_std: {patch_mean_mv.std(dim=0).mean():.6f}")
        
        features_mv = cls_token_mv + patch_mean_mv
        print(f"4. features (cls + patch_mean):")
        print(f"   features: mean={features_mv.mean():.4f}, std={features_mv.std():.4f}")
        print(f"   feature sample_std: {features_mv.std(dim=0).mean():.6f}")
        
        # Per-view head (late fusion)
        if multi_model.view_heads is not None:
            logits_mv = multi_model.view_heads[view](features_mv)
            probs_mv = F.softmax(logits_mv, dim=1)[:, 1]
            print(f"5. view_heads[{view}]:")
            print(f"   logits: mean={logits_mv.mean():.4f}, std={logits_mv.std():.4f}")
            print(f"   probs: mean={probs_mv.mean():.4f}, std={probs_mv.std():.6f}")
            print(f"   unique probs: {len(torch.unique(probs_mv))}/{B}")
    
    # ========== COMPARE ==========
    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    
    print(f"\nTokens difference (should be ~0):")
    print(f"   mean diff: {(tokens - tokens_mv).abs().mean():.6f}")
    
    print(f"\nCLS token difference (should be ~0):")
    print(f"   mean diff: {(cls_token - cls_token_mv).abs().mean():.6f}")
    
    print(f"\nFeatures difference (should be ~0):")
    print(f"   mean diff: {(features - features_mv).abs().mean():.6f}")
    
    print(f"\nSingle-view probs: {probs.cpu().numpy().round(4)}")
    print(f"Multi-view probs:  {probs_mv.cpu().numpy().round(4)}")
    
    if (probs - probs_mv).abs().max() > 0.01:
        print("\n[WARNING] Output probabilities differ significantly!")
        print("This suggests the model architectures are NOT equivalent.")
    else:
        print("\n[OK] Architectures produce similar outputs for same input.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/finetune_multiview_config.yaml')
    args = parser.parse_args()
    
    config = OmegaConf.load(args.config)
    compare_architectures(config)


if __name__ == '__main__':
    main()