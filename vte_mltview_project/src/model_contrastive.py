"""
Multi-view VTE Classifier with Contrastive Learning Branches.

Architecture:
- Separate CNN encoder per view (2ch, 3ch, 4ch)
- Shared ViT encoder
- Two projection branches per view:
  1. Disease branch: For supervised contrastive learning (VTE classification)
  2. View branch: For view-specific contrastive learning

The disease branch learns VTE-discriminative features.
The view branch learns view-specific anatomical features.
"""

from __future__ import annotations

import math
from typing import Optional, Dict, List, Tuple
from functools import partial
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

try:
    from timm.layers import DropPath, Mlp
except ImportError:
    from timm.models.layers import DropPath, Mlp

# Import base components from model_multiview
from src.model_multiview import (
    DownsampleEncoder, MultiScaleFusion, ViTEncoder,
    ViewFusion, init_weights, get_model_config,
    VIEWS, VIEW_TO_IDX, N_VIEWS
)

checkpoint = partial(torch_checkpoint, use_reentrant=False)


@dataclass
class ContrastiveOutput:
    """Output container for contrastive learning forward pass."""
    logits: torch.Tensor  # (B, num_classes) classification logits
    disease_embeddings: Dict[str, torch.Tensor]  # view -> (B, proj_dim)
    view_embeddings: Dict[str, torch.Tensor]  # view -> (B, proj_dim)
    view_features: Dict[str, torch.Tensor]  # view -> (B, embed_dim) raw features


class ProjectionHead(nn.Module):
    """
    MLP projection head for contrastive learning.
    
    Projects features to a lower-dimensional space for contrastive loss.
    """
    
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        out_dim: int = 128,
        num_layers: int = 2,
        use_bn: bool = True,
        last_bn: bool = False,
    ):
        super().__init__()
        
        layers = []
        for i in range(num_layers):
            is_last = (i == num_layers - 1)
            in_features = in_dim if i == 0 else hidden_dim
            out_features = out_dim if is_last else hidden_dim
            
            layers.append(nn.Linear(in_features, out_features))
            
            if not is_last:
                if use_bn:
                    layers.append(nn.BatchNorm1d(out_features))
                layers.append(nn.ReLU(inplace=True))
            elif last_bn:
                layers.append(nn.BatchNorm1d(out_features))
        
        self.proj = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class DualBranchProjector(nn.Module):
    """
    Dual-branch projection for a single view.
    
    Two separate projection heads:
    1. Disease projector: For supervised contrastive (VTE classification)
    2. View projector: For view-specific contrastive learning
    """
    
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        proj_dim: int = 128,
        use_bn: bool = True,
    ):
        super().__init__()
        
        self.disease_proj = ProjectionHead(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=proj_dim,
            num_layers=2,
            use_bn=use_bn,
        )
        
        self.view_proj = ProjectionHead(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=proj_dim,
            num_layers=2,
            use_bn=use_bn,
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, in_dim) input features
        
        Returns:
            disease_emb: (B, proj_dim) L2-normalized disease embedding
            view_emb: (B, proj_dim) L2-normalized view embedding
        """
        disease_emb = F.normalize(self.disease_proj(x), dim=1)
        view_emb = F.normalize(self.view_proj(x), dim=1)
        return disease_emb, view_emb


class MultiViewContrastiveClassifier(nn.Module):
    """
    Multi-view VTE classifier with contrastive learning branches.
    
    Architecture per view:
    - CNN encoder (DownsampleEncoder)
    - MultiScaleFusion
    - Shared ViT encoder
    - Dual-branch projector (disease + view)
    - Classification head
    
    Loss computation uses:
    1. Classification loss (CE/BCE)
    2. Disease contrastive loss (supervised, per view)
    3. View contrastive loss (unsupervised, cross-view)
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
        # Contrastive learning params
        proj_hidden_dim: int = 512,
        proj_dim: int = 128,
        use_proj_bn: bool = True,
        # Fusion
        fusion_type: str = 'late',  # 'late' or 'mean'
    ):
        super().__init__()
        
        self.views = views
        self.embed_dim = enc_embed_dim
        self.proj_dim = proj_dim
        self.fusion_type = fusion_type
        self.num_classes = num_classes
        self.n_views = len(views)
        
        # ============================================
        # Encoders (same as original)
        # ============================================
        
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
        
        # ============================================
        # Contrastive Learning Branches
        # ============================================
        
        # Dual-branch projector per view
        self.projectors = nn.ModuleDict({
            view: DualBranchProjector(
                in_dim=enc_embed_dim,
                hidden_dim=proj_hidden_dim,
                proj_dim=proj_dim,
                use_bn=use_proj_bn,
            )
            for view in views
        })
        
        # ============================================
        # Classification Heads
        # ============================================
        
        if fusion_type == 'late':
            # Per-view classification heads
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
            # Single head after view fusion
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
        
        # Feature extraction: CLS + patch mean
        cls_token = tokens_enc[:, 0, :]
        patch_mean = tokens_fused.mean(dim=1)
        features = cls_token + patch_mean
        
        return features
    
    def forward(
        self,
        views_data: Dict[str, torch.Tensor],
        view_mask: torch.Tensor,
        return_contrastive: bool = False,
    ) -> torch.Tensor | ContrastiveOutput:
        """
        Forward pass.
        
        Args:
            views_data: Dict mapping view name to (B, C, T, H, W) tensor
            view_mask: (B, n_views) boolean mask for available views
            return_contrastive: If True, return ContrastiveOutput with embeddings
        
        Returns:
            If return_contrastive=False: (B, num_classes) logits
            If return_contrastive=True: ContrastiveOutput with logits and embeddings
        """
        B = view_mask.shape[0]
        device = view_mask.device
        
        # Store features and embeddings
        all_features = {}
        disease_embeddings = {}
        view_embeddings = {}
        
        # Encode each view
        for i, view in enumerate(self.views):
            if view not in views_data:
                continue
            
            view_available = view_mask[:, i]
            
            if not view_available.any():
                continue
            
            # Encode
            if view_available.all():
                features = self.encode_view(views_data[view], view)
            else:
                # Handle mixed batch
                valid_indices = view_available.nonzero(as_tuple=True)[0]
                valid_data = views_data[view][valid_indices]
                valid_features = self.encode_view(valid_data, view)
                
                features = torch.zeros(B, self.embed_dim, device=device, dtype=valid_features.dtype)
                features[valid_indices] = valid_features
            
            all_features[view] = features
            
            # Project to contrastive spaces
            if return_contrastive:
                disease_emb, view_emb = self.projectors[view](features)
                disease_embeddings[view] = disease_emb
                view_embeddings[view] = view_emb
        
        # Classification
        if self.fusion_type == 'late':
            # Late fusion: per-view classification, average logits
            all_logits = torch.zeros(B, len(self.views), self.num_classes, device=device)
            
            for i, view in enumerate(self.views):
                if view in all_features:
                    logits_v = self.view_heads[view](all_features[view])
                    all_logits[:, i, :] = logits_v

            #self.view_weights = nn.Parameter(torch.tensor([0.1, 0.2, 0.7]), requires_grad=False)  # 2ch, 3ch, 4ch
            #weights = view_mask.float() * self.view_weights.to(device)
            #weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
            #logits = (all_logits * weights.unsqueeze(-1)).sum(dim=1)
            # Weighted average by availability
            mask_expanded = view_mask.unsqueeze(-1).float()
            n_available = mask_expanded.sum(dim=1, keepdim=True).clamp(min=1)
            logits = (all_logits * mask_expanded).sum(dim=1) / n_available.squeeze(-1)
        
        else:
            # Early fusion: fuse features, then classify
            fused = self.view_fusion(all_features, view_mask)
            logits = self.head(fused)
        
        if return_contrastive:
            return ContrastiveOutput(
                logits=logits,
                disease_embeddings=disease_embeddings,
                view_embeddings=view_embeddings,
                view_features=all_features,
            )
        
        return logits
    
    def load_pretrained(self, ckpt_path: str, strict: bool = False):
        """Load pretrained weights from MAE checkpoint."""
        print(f"Loading pretrained weights from {ckpt_path}")
        
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if 'model' in state_dict:
            state_dict = state_dict['model']
        
        # Categorize keys
        loadable = {}
        skipped = []
        
        for k, v in state_dict.items():
            if k.startswith('encoder_down.') or k.startswith('encoder_fusion.') or k.startswith('encoder.'):
                loadable[k] = v
            else:
                skipped.append(k)
        
        # Load
        if loadable:
            missing, unexpected = self.load_state_dict(loadable, strict=False)
            
            # Filter out expected missing keys (projectors, heads)
            expected_missing_prefixes = ('projectors.', 'view_heads.', 'head.', 'view_fusion.')
            actual_missing = [k for k in missing if not any(k.startswith(p) for p in expected_missing_prefixes)]
            
            print(f"  Loaded {len(loadable)} keys")
            print(f"  Skipped (decoder): {len(skipped)} keys")
            print(f"  Missing (encoder, should be 0): {len(actual_missing)}")
            if actual_missing:
                print(f"    {actual_missing[:5]}...")
    
    def get_encoder_params(self):
        """Get encoder parameters for layer-wise LR decay."""
        encoder_params = []
        encoder_params.extend(self.encoder_down.parameters())
        encoder_params.extend(self.encoder_fusion.parameters())
        encoder_params.extend(self.encoder.parameters())
        return encoder_params
    
    def get_head_params(self):
        """Get classification head and projector parameters."""
        head_params = []
        head_params.extend(self.projectors.parameters())
        if self.view_heads is not None:
            head_params.extend(self.view_heads.parameters())
        if self.head is not None:
            head_params.extend(self.head.parameters())
        if self.view_fusion is not None:
            head_params.extend(self.view_fusion.parameters())
        return head_params


def build_contrastive_classifier(config) -> MultiViewContrastiveClassifier:
    """Build contrastive classifier from config."""
    from omegaconf import DictConfig
    
    model_cfg = get_model_config(config.model.size)
    views = config.data.get('views', VIEWS)
    
    # Contrastive learning params
    proj_hidden_dim = config.model.get('proj_hidden_dim', 512)
    proj_dim = config.model.get('proj_dim', 128)
    use_proj_bn = config.model.get('use_proj_bn', True)
    
    return MultiViewContrastiveClassifier(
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
        proj_hidden_dim=proj_hidden_dim,
        proj_dim=proj_dim,
        use_proj_bn=use_proj_bn,
        fusion_type=config.model.get('fusion_type', 'late'),
    )