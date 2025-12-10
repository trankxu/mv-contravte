"""
Contrastive Learning Losses for Multi-View VTE Classification.

Two branches:
1. Disease Branch: Supervised contrastive loss for VTE classification
   - Positive pairs: Same VTE label, same view, different patients
   - Negative pairs: Different VTE label, same view, different patients

2. View Branch: Unsupervised contrastive loss for view-specific learning
   - Positive pairs: Same view from different patients (learn view-invariant features)
   - Negative pairs: Different views from the same patient (distinguish between views)

The intuition:
- Disease branch: Cluster patients by disease status, regardless of which view
- View branch: Cluster embeddings by view type, learn what makes each view unique
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss.
    
    From: "Supervised Contrastive Learning" (Khosla et al., NeurIPS 2020)
    
    Pulls together embeddings with the same label,
    pushes apart embeddings with different labels.
    
    For VTE classification:
    - Positive pairs: Same VTE status (both VTE+ or both VTE-)
    - Negative pairs: Different VTE status
    """
    
    def __init__(self, temperature: float = 0.07, base_temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
    
    def forward(
        self, 
        features: torch.Tensor, 
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            features: (N, D) feature embeddings (will be normalized)
            labels: (N,) class labels
            mask: (N,) boolean mask for valid samples
        
        Returns:
            Scalar loss
        """
        device = features.device
        batch_size = features.shape[0]
        
        if batch_size < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # Apply mask if provided
        if mask is not None:
            valid_idx = mask.nonzero(as_tuple=True)[0]
            if len(valid_idx) < 2:
                return torch.tensor(0.0, device=device, requires_grad=True)
            features = features[valid_idx]
            labels = labels[valid_idx]
            batch_size = features.shape[0]
        
        # Normalize features
        features = F.normalize(features, dim=1)
        
        # Create label mask: (N, N), True where labels match
        labels = labels.contiguous().view(-1, 1)
        label_mask = torch.eq(labels, labels.T).float().to(device)
        
        # Compute similarity matrix: (N, N)
        similarity = torch.matmul(features, features.T) / self.temperature
        
        # Mask to remove self-similarity from consideration
        logits_mask = torch.ones_like(label_mask) - torch.eye(batch_size, device=device)
        
        # Mask for positive pairs (same label, excluding self)
        pos_mask = label_mask * logits_mask
        
        # Check if we have any positive pairs
        n_positives = pos_mask.sum(dim=1)
        has_positives = (n_positives > 0)
        
        if not has_positives.any():
            # No positive pairs in batch - return 0 loss
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # For numerical stability: subtract max
        logits_max, _ = torch.max(similarity * logits_mask, dim=1, keepdim=True)
        logits = similarity - logits_max.detach()
        
        # Compute log_prob: log(exp(sim_i) / sum_j(exp(sim_j)))
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)
        
        # Compute mean of log-likelihood over positive pairs
        # Only for samples that have positives
        n_positives_safe = torch.clamp(n_positives, min=1)
        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / n_positives_safe
        
        # Only include samples with positives in loss
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = (loss * has_positives.float()).sum() / (has_positives.sum() + 1e-8)
        
        return loss


class ViewContrastiveLoss(nn.Module):
    """
    View-Specific Contrastive Loss (Unsupervised).
    
    Learns view-specific representations:
    - Positive pairs: Same view type from different patients
      (e.g., 2ch from patient A and 2ch from patient B should be similar)
    - Negative pairs: Different views from the same patient
      (e.g., 2ch and 4ch from patient A should be different)
    
    This encourages:
    - Each view encoder to capture view-specific anatomical features
    - Distinct representation spaces for different cardiac views
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        views: List[str] = ['2ch', '3ch', '4ch'],
    ):
        super().__init__()
        self.temperature = temperature
        self.views = views
        self.n_views = len(views)
        self.view_to_idx = {v: i for i, v in enumerate(views)}
    
    def forward(
        self,
        view_embeddings: Dict[str, torch.Tensor],
        view_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute view contrastive loss.
        
        Args:
            view_embeddings: Dict mapping view name to (B, D) embeddings
            view_mask: (B, n_views) boolean mask indicating available views
        
        Returns:
            Scalar loss
        """
        device = view_mask.device
        batch_size = view_mask.shape[0]
        
        if batch_size < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # Collect all embeddings with view labels
        all_embeddings = []
        all_view_labels = []
        all_patient_indices = []
        
        for v_idx, view in enumerate(self.views):
            if view not in view_embeddings:
                continue
            
            view_avail = view_mask[:, v_idx]
            valid_patients = view_avail.nonzero(as_tuple=True)[0]
            
            for patient_idx in valid_patients:
                emb = view_embeddings[view][patient_idx]
                all_embeddings.append(emb)
                all_view_labels.append(v_idx)
                all_patient_indices.append(patient_idx.item())
        
        if len(all_embeddings) < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # Stack into tensors
        embeddings = torch.stack(all_embeddings)  # (N, D)
        view_labels = torch.tensor(all_view_labels, device=device)  # (N,)
        patient_indices = torch.tensor(all_patient_indices, device=device)  # (N,)
        
        N = embeddings.shape[0]
        
        # Normalize embeddings
        embeddings = F.normalize(embeddings, dim=1)
        
        # Compute similarity matrix
        similarity = torch.matmul(embeddings, embeddings.T) / self.temperature  # (N, N)
        
        # Create masks
        # Same view mask: True if same view type
        same_view = view_labels.unsqueeze(0) == view_labels.unsqueeze(1)  # (N, N)
        
        # Same patient mask: True if same patient
        same_patient = patient_indices.unsqueeze(0) == patient_indices.unsqueeze(1)  # (N, N)
        
        # Self mask: diagonal
        self_mask = torch.eye(N, dtype=torch.bool, device=device)
        
        # POSITIVES: Same view, different patient (excluding self)
        # These should be pulled together
        pos_mask = same_view & ~same_patient & ~self_mask
        
        # NEGATIVES: Different view, same patient
        # These should be pushed apart
        neg_mask = ~same_view & same_patient
        
        # All valid comparisons (exclude self)
        valid_mask = ~self_mask
        
        # For each anchor, compute InfoNCE loss
        # Numerator: sum of exp(pos similarities)
        # Denominator: sum of exp(all valid similarities)
        
        # Check if we have valid positive pairs
        has_positives = pos_mask.any(dim=1)
        has_negatives = neg_mask.any(dim=1)
        
        if not has_positives.any():
            # No positive pairs - fallback to simpler loss
            # Just push apart different views from same patient
            if not has_negatives.any():
                return torch.tensor(0.0, device=device, requires_grad=True)
            
            # Use negative pairs as hard negatives
            neg_sim = (similarity * neg_mask.float()).sum() / (neg_mask.sum() + 1e-8)
            return F.relu(neg_sim + 0.5)  # Margin loss: push negatives below -0.5
        
        # Standard InfoNCE
        # For numerical stability
        logits_max, _ = similarity.max(dim=1, keepdim=True)
        logits = similarity - logits_max.detach()
        
        # Exp of similarities
        exp_logits = torch.exp(logits)
        
        # Sum of positive exp (same view, different patient)
        pos_sum = (exp_logits * pos_mask.float()).sum(dim=1)
        
        # Sum of all exp (excluding self)
        all_sum = (exp_logits * valid_mask.float()).sum(dim=1)
        
        # InfoNCE: -log(pos_sum / all_sum)
        # Only for samples that have positives
        loss = -torch.log(pos_sum / (all_sum + 1e-8) + 1e-8)
        loss = (loss * has_positives.float()).sum() / (has_positives.sum() + 1e-8)
        
        return loss


class CrossViewConsistencyLoss(nn.Module):
    """
    Cross-View Consistency Loss.
    
    An alternative/additional loss that encourages:
    - Same patient's different views to have consistent disease predictions
    - But distinct view representations
    
    This is useful when you want the disease branch to be view-invariant
    while the view branch captures view-specific features.
    """
    
    def __init__(self, margin: float = 0.5):
        super().__init__()
        self.margin = margin
    
    def forward(
        self,
        disease_embeddings: Dict[str, torch.Tensor],
        view_embeddings: Dict[str, torch.Tensor],
        view_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute cross-view consistency losses.
        
        Returns:
            disease_consistency: Loss encouraging same-patient disease embeddings to be similar
            view_separation: Loss encouraging different view embeddings to be distinct
        """
        device = view_mask.device
        batch_size = view_mask.shape[0]
        
        disease_loss = torch.tensor(0.0, device=device, requires_grad=True)
        view_loss = torch.tensor(0.0, device=device, requires_grad=True)
        n_pairs = 0
        
        views = list(disease_embeddings.keys())
        
        # For each patient, compare their different views
        for patient_idx in range(batch_size):
            available_views = []
            for v_idx, view in enumerate(views):
                if view_mask[patient_idx, v_idx]:
                    available_views.append(view)
            
            if len(available_views) < 2:
                continue
            
            # Compare all pairs of available views for this patient
            for i in range(len(available_views)):
                for j in range(i + 1, len(available_views)):
                    view_i = available_views[i]
                    view_j = available_views[j]
                    
                    # Disease embeddings should be similar (same patient, same disease status)
                    d_i = F.normalize(disease_embeddings[view_i][patient_idx], dim=0)
                    d_j = F.normalize(disease_embeddings[view_j][patient_idx], dim=0)
                    disease_sim = torch.dot(d_i, d_j)
                    disease_loss = disease_loss + (1 - disease_sim)  # Maximize similarity
                    
                    # View embeddings should be different (different anatomical views)
                    v_i = F.normalize(view_embeddings[view_i][patient_idx], dim=0)
                    v_j = F.normalize(view_embeddings[view_j][patient_idx], dim=0)
                    view_sim = torch.dot(v_i, v_j)
                    view_loss = view_loss + F.relu(view_sim + self.margin)  # Push apart
                    
                    n_pairs += 1
        
        if n_pairs > 0:
            disease_loss = disease_loss / n_pairs
            view_loss = view_loss / n_pairs
        
        return disease_loss, view_loss


class MultiViewContrastiveLoss(nn.Module):
    """
    Combined contrastive loss for multi-view VTE classification.
    
    Combines:
    1. Classification loss (CE) - standard supervised learning
    2. Disease branch loss: Supervised contrastive per view
       - Pulls together same VTE-status patients
       - Pushes apart different VTE-status patients
    3. View branch loss: View-specific contrastive
       - Learns view-characteristic features
       - Distinguishes between anatomical views
    4. (Optional) Cross-view consistency:
       - Same patient's disease features should be similar across views
       - Same patient's view features should be distinct across views
    """
    
    def __init__(
        self,
        temperature_disease: float = 0.07,
        temperature_view: float = 0.1,
        lambda_cls: float = 1.0,
        lambda_disease: float = 0.5,
        lambda_view: float = 0.3,
        lambda_consistency: float = 0.0,  # Set > 0 to enable cross-view consistency
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        views: List[str] = ['2ch', '3ch', '4ch'],
        warmup_epochs: int = 5
    ):
        super().__init__()
        
        self.lambda_cls = lambda_cls
        self.lambda_disease = lambda_disease
        self.lambda_view = lambda_view
        self.lambda_consistency = lambda_consistency
        self.views = views
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
        # Classification loss
        self.cls_loss_fn = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
        )
        
        # Disease branch: Supervised contrastive
        self.disease_contrast = SupConLoss(temperature=temperature_disease)
        
        # View branch: View-specific contrastive
        self.view_contrast = ViewContrastiveLoss(temperature=temperature_view, views=views)
        
        # Cross-view consistency (optional)
        if lambda_consistency > 0:
            self.consistency_loss = CrossViewConsistencyLoss()
        else:
            self.consistency_loss = None
    
    def set_epoch(self, epoch: int):
            """Set current epoch for warmup scheduling."""
            self.current_epoch = epoch

            # Warmup contrastive losses over first 10 epochs
            warmup_epochs = 10
            if epoch < warmup_epochs:
                self.warmup_scale = epoch / warmup_epochs
            else:
                self.warmup_scale = 1.0

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        disease_embeddings: Dict[str, torch.Tensor],
        view_embeddings: Dict[str, torch.Tensor],
        view_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined loss.
        
        Args:
            logits: (B, num_classes) classification logits
            labels: (B,) ground truth labels
            disease_embeddings: Dict[view -> (B, D)] disease branch embeddings
            view_embeddings: Dict[view -> (B, D)] view branch embeddings
            view_mask: (B, n_views) view availability mask
        
        Returns:
            total_loss: Combined scalar loss
            loss_dict: Dict with individual loss components (detached)
        """
        device = logits.device
        if self.current_epoch < self.warmup_epochs:
            warmup_scale = self.current_epoch / self.warmup_epochs
        else:
            warmup_scale = 1.0
            
        # 1. Classification loss
        cls_loss = self.cls_loss_fn(logits, labels)
        
        # 2. Disease branch: Supervised contrastive per view
        disease_loss = torch.tensor(0.0, device=device)
        n_disease = 0
        
        for v_idx, view in enumerate(self.views):
            if view not in disease_embeddings:
                continue
            
            view_avail = view_mask[:, v_idx]
            if view_avail.sum() < 2:
                continue
            
            loss_v = self.disease_contrast(
                features=disease_embeddings[view],
                labels=labels,
                mask=view_avail,
            )
            disease_loss = disease_loss + loss_v
            n_disease += 1
        
        if n_disease > 0:
            disease_loss = disease_loss / n_disease
        
        # 3. View branch: View-specific contrastive
        view_loss = self.view_contrast(view_embeddings, view_mask)
        
        # 4. Cross-view consistency (optional)
        consistency_disease = torch.tensor(0.0, device=device)
        consistency_view = torch.tensor(0.0, device=device)
        
        if self.consistency_loss is not None:
            consistency_disease, consistency_view = self.consistency_loss(
                disease_embeddings, view_embeddings, view_mask, labels
            )
        
        # Combined loss
        
        total_loss = (
            self.lambda_cls * cls_loss +
            warmup_scale * self.lambda_disease * disease_loss +  # Warmed up
            warmup_scale * self.lambda_view * view_loss +        # Warmed up
            self.lambda_consistency * (consistency_disease + consistency_view)
        )
        # Build loss dict (detached for logging)
        loss_dict = {
            'total': total_loss.item(),
            'cls': cls_loss.item(),
            'disease_contrast': disease_loss.item() if isinstance(disease_loss, torch.Tensor) else disease_loss,
            'view_contrast': view_loss.item() if isinstance(view_loss, torch.Tensor) else view_loss,
        }
        
        if self.lambda_consistency > 0:
            loss_dict['consistency_disease'] = consistency_disease.item() if isinstance(consistency_disease, torch.Tensor) else consistency_disease
            loss_dict['consistency_view'] = consistency_view.item() if isinstance(consistency_view, torch.Tensor) else consistency_view
        
        return total_loss, loss_dict


class FocalLoss(nn.Module):
    """Focal Loss for class imbalance."""
    
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            inputs, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction='none',
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()