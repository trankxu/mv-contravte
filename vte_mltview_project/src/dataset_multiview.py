"""Multi-view dataset for VTE detection.

Handles loading multiple cardiac MRI views (2ch, 3ch, 4ch) per patient.
Supports variable number of views per patient.

Two modes:
1. Single-view mode: Returns one view at a time (for pretraining each view's encoder)
2. Multi-view mode: Returns all available views for a patient (for multi-view fine-tuning)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Callable, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
import torch.nn.functional as F


# Supported views
VIEWS = ['2ch','3ch','4ch']
VIEW_TO_IDX = {v: i for i, v in enumerate(VIEWS)}
IDX_TO_VIEW = {i: v for i, v in enumerate(VIEWS)}


class MultiViewVTEDataset(Dataset):
    """
    Multi-view VTE dataset.
    
    In multi-view mode, each sample is a patient with all their available views.
    Missing views are returned as zeros with a mask indicating availability.
    """
    
    def __init__(
        self,
        data_root: str,
        labels_df: pd.DataFrame,
        n_frames: int = 20,
        image_size: Tuple[int, int] = (224, 224),
        transform: Optional[Callable] = None,
        views: List[str] = VIEWS,
        is_train: bool = True,
        include_uncertain: bool = False,
        normalize_mode: str = 'standard',  # 'standard', 'minmax', 'percentile', 'clahe'
        norm_mean: float = 0.5,  # Mean for standard normalization
        norm_std: float = 0.5,   # Std for standard normalization
    ):
        """
        Args:
            data_root: Root directory containing processed frames
            labels_df: DataFrame with columns [patient_id, folder_name, frames_dir, view, label, ...]
            n_frames: Target frames per clip
            image_size: Target image size (H, W)
            transform: Data augmentation (applied consistently across views)
            views: List of views to use
            is_train: Training mode
            include_uncertain: Include uncertain labels
            normalize_mode: Normalization strategy ('standard', 'percentile', 'minmax', 'clahe')
            norm_mean: Mean for standard normalization (when normalize_mode='standard')
            norm_std: Std for standard normalization (when normalize_mode='standard')
        """
        super().__init__()
        
        self.data_root = Path(data_root) if data_root else Path('.')
        self.n_frames = n_frames
        self.image_size = image_size
        self.transform = transform
        self.views = views
        self.is_train = is_train
        self.normalize_mode = normalize_mode
        self.norm_mean = float(norm_mean)
        self.norm_std = float(norm_std)
        
        # Filter data
        df = labels_df.copy()
        if not include_uncertain:
            df = df[~df['is_uncertain']]
        df = df[df['view'].isin(views)]
        
        # Build patient-level index
        self.patient_data = self._build_patient_index(df)
        self.patient_ids = list(self.patient_data.keys())
        
        # Print stats
        n_samples = len(self.patient_ids)
        labels = [self.patient_data[p]['label'] for p in self.patient_ids]
        n_pos = sum(1 for l in labels if l == 1)
        n_neg = sum(1 for l in labels if l == 0)
        print(f"MultiViewDataset: {n_samples} patients ({n_pos} VTE+, {n_neg} VTE-)")
        
        # View availability stats
        view_counts = {v: 0 for v in views}
        for p in self.patient_ids:
            for v in self.patient_data[p]['views'].keys():
                view_counts[v] += 1
        print(f"  View availability: {view_counts}")
    
    def _build_patient_index(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """Build index mapping patient_id to their view data."""
        patient_data = {}
        
        for _, row in df.iterrows():
            pid = row['patient_id']
            view = row['view']
            
            if pid not in patient_data:
                patient_data[pid] = {
                    'label': row['label'],
                    'views': {},
                }
            
            # Store first clip of each view (clip_idx == 0)
            # For multi-view training, we use one representative clip per view
            if view not in patient_data[pid]['views']:
                patient_data[pid]['views'][view] = {
                    'frames_dir': row['frames_dir'],
                    'n_frames': row['n_frames'],
                }
            elif row.get('clip_idx', 0) == 0:
                # Prefer clip_idx 0
                patient_data[pid]['views'][view] = {
                    'frames_dir': row['frames_dir'],
                    'n_frames': row['n_frames'],
                }
        
        return patient_data
    
    def _load_frames(self, frames_dir: str, n_frames_orig: int) -> torch.Tensor:
        """Load frames from directory."""
        # Try with data_root first
        path = self.data_root / frames_dir
        if not path.exists():
            path = Path(frames_dir)
        
        if not path.exists():
            # Return zeros if path doesn't exist
            return torch.zeros(self.n_frames, *self.image_size)
        
        # Get frame files
        frame_files = sorted([
            f for f in os.listdir(path)
            if f.endswith(('.png', '.jpg', '.jpeg'))
        ])
        
        if len(frame_files) == 0:
            return torch.zeros(self.n_frames, *self.image_size)
        
        # Load frames
        frames = []
        for f in frame_files[:self.n_frames]:
            img_path = path / f
            img = Image.open(img_path).convert('L')
            img = img.resize(self.image_size, Image.BILINEAR)
            frames.append(np.array(img, dtype=np.float32) / 255.0)
        
        frames = torch.tensor(np.stack(frames, axis=0))
        
        # Interpolate if needed
        if len(frames) < self.n_frames:
            frames = self._interpolate_frames(frames)
        
        return frames
    
    def _interpolate_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Interpolate frames to target count."""
        n_current = frames.shape[0]
        if n_current >= self.n_frames:
            return frames[:self.n_frames]
        
        # Trilinear interpolation
        frames = frames.unsqueeze(0).unsqueeze(0)  # (1, 1, T, H, W)
        frames = frames.permute(0, 1, 3, 4, 2)  # (1, 1, H, W, T)
        frames = F.interpolate(
            frames,
            size=(self.image_size[0], self.image_size[1], self.n_frames),
            mode='trilinear',
            align_corners=True,
        )
        frames = frames.permute(0, 1, 4, 2, 3).squeeze(0).squeeze(0)  # (T, H, W)
        return frames
    
    def __len__(self) -> int:
        return len(self.patient_ids)
    
    def _normalize_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Normalize frames.
        
        Modes:
        - 'standard' or 'fixed': (x - mean) / std, uses self.norm_mean/std if set
        - 'minmax': Per-clip min-max to [-1, 1]
        - 'percentile': Per-clip percentile to [-1, 1]  
        - 'clahe': Contrast Limited Adaptive Histogram Equalization
        """
        if self.normalize_mode == 'minmax':
            fmin, fmax = frames.min(), frames.max()
            if fmax - fmin > 1e-6:
                frames = (frames - fmin) / (fmax - fmin)
            frames = frames * 2 - 1
            
        elif self.normalize_mode == 'percentile':
            frames_flat = frames.flatten()
            p1 = torch.quantile(frames_flat, 0.01)
            p99 = torch.quantile(frames_flat, 0.99)
            if p99 - p1 > 1e-6:
                frames = (frames - p1) / (p99 - p1)
                frames = frames.clamp(0, 1)
            frames = frames * 2 - 1
            
        elif self.normalize_mode == 'clahe':
            try:
                import cv2
                frames_np = frames.numpy()
                T, H, W = frames_np.shape
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = np.zeros_like(frames_np)
                for t in range(T):
                    frame = (frames_np[t] * 255).astype(np.uint8)
                    enhanced[t] = clahe.apply(frame) / 255.0
                frames = torch.from_numpy(enhanced).float()
                frames = frames * 2 - 1
            except ImportError:
                frames_flat = frames.flatten()
                p1 = torch.quantile(frames_flat, 0.01)
                p99 = torch.quantile(frames_flat, 0.99)
                if p99 - p1 > 1e-6:
                    frames = (frames - p1) / (p99 - p1)
                    frames = frames.clamp(0, 1)
                frames = frames * 2 - 1
        else:
            # 'standard', 'fixed', or default
            # Use configured mean/std if available, else default to 0.5/0.5
            mean = getattr(self, 'norm_mean', 0.5)
            std = getattr(self, 'norm_std', 0.5)
            frames = (frames - mean) / std
        
        return frames
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Returns:
            Dict with:
                - views: Dict[str, Tensor] mapping view name to (1, H, W, T)
                - view_mask: Tensor (n_views,) boolean mask of available views
                - label: Tensor
                - patient_id: str
        """
        pid = self.patient_ids[idx]
        pdata = self.patient_data[pid]
        
        # Load all views
        views_data = {}
        view_mask = []
        
        for view in self.views:
            if view in pdata['views']:
                vinfo = pdata['views'][view]
                frames = self._load_frames(vinfo['frames_dir'], vinfo['n_frames'])
                views_data[view] = frames
                view_mask.append(True)
            else:
                # Missing view - zeros
                views_data[view] = torch.zeros(self.n_frames, *self.image_size)
                view_mask.append(False)
        
        # Apply transform consistently across views (same random params)
        if self.transform is not None:
            # Get transform params once
            transform_params = self.transform.get_params() if hasattr(self.transform, 'get_params') else None
            
            for view in self.views:
                if view_mask[self.views.index(view)]:
                    if transform_params is not None:
                        views_data[view] = self.transform.apply_with_params(
                            views_data[view], transform_params
                        )
                    else:
                        views_data[view] = self.transform(views_data[view])
        
        # Normalize and reshape: (T, H, W) -> (1, H, W, T)
        for view in self.views:
            frames = views_data[view]
            if view_mask[self.views.index(view)]:
                frames = self._normalize_frames(frames)
            else:
                frames = frames * 2 - 1  # Just scale zeros to [-1, 1] range
            frames = frames.unsqueeze(0).permute(0, 2, 3, 1)  # (1, H, W, T)
            views_data[view] = frames
        
        return {
            'views': views_data,
            'view_mask': torch.tensor(view_mask, dtype=torch.bool),
            'label': torch.tensor(pdata['label'], dtype=torch.long),
            'patient_id': pid,
        }


class SingleViewVTEDataset(Dataset):
    """
    Single-view dataset for pretraining.
    
    Each sample is one view clip. Used to pretrain view-specific CNN encoders
    before multi-view fine-tuning.
    """
    
    def __init__(
        self,
        data_root: str,
        labels_df: pd.DataFrame,
        n_frames: int = 20,
        image_size: Tuple[int, int] = (224, 224),
        transform: Optional[Callable] = None,
        views: List[str] = VIEWS,
        include_uncertain: bool = True,
        normalize_mode: str = 'percentile',  # 'minmax', 'percentile', or 'fixed'
    ):
        super().__init__()
        
        self.data_root = Path(data_root) if data_root else Path('.')
        self.n_frames = n_frames
        self.image_size = image_size
        self.transform = transform
        self.views = views
        self.normalize_mode = normalize_mode
        
        # Filter and build samples
        df = labels_df.copy()
        if not include_uncertain:
            df = df[~df['is_uncertain']]
        df = df[df['view'].isin(views)]
        
        self.samples = []
        for _, row in df.iterrows():
            self.samples.append({
                'patient_id': row['patient_id'],
                'frames_dir': row['frames_dir'],
                'n_frames': row['n_frames'],
                'view': row['view'],
                'label': row['label'],
            })
        
        print(f"SingleViewDataset: {len(self.samples)} samples (normalize_mode={normalize_mode})")
        view_counts = df['view'].value_counts()
        print(f"  {dict(view_counts)}")
    
    def _load_frames(self, frames_dir: str) -> torch.Tensor:
        """Load frames from directory."""
        path = self.data_root / frames_dir
        if not path.exists():
            path = Path(frames_dir)
        
        frame_files = sorted([
            f for f in os.listdir(path)
            if f.endswith(('.png', '.jpg', '.jpeg'))
        ])[:self.n_frames]
        
        frames = []
        for f in frame_files:
            img = Image.open(path / f).convert('L')
            img = img.resize(self.image_size, Image.BILINEAR)
            frames.append(np.array(img, dtype=np.float32) / 255.0)
        
        frames = torch.tensor(np.stack(frames, axis=0))
        
        # Interpolate if needed
        if len(frames) < self.n_frames:
            frames = frames.unsqueeze(0).unsqueeze(0).permute(0, 1, 3, 4, 2)
            frames = F.interpolate(
                frames,
                size=(self.image_size[0], self.image_size[1], self.n_frames),
                mode='trilinear',
                align_corners=True,
            )
            frames = frames.permute(0, 1, 4, 2, 3).squeeze(0).squeeze(0)
        
        return frames
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        
        frames = self._load_frames(sample['frames_dir'])
        
        if self.transform is not None:
            frames = self.transform(frames)
        
        # Enhanced normalization for dark medical images
        frames = self._normalize_frames(frames)
        
        frames = frames.unsqueeze(0).permute(0, 2, 3, 1)  # (1, H, W, T)
        
        return {
            'image': frames,
            'view': sample['view'],
            'view_idx': VIEW_TO_IDX[sample['view']],
            'label': torch.tensor(sample['label'], dtype=torch.long),
            'patient_id': sample['patient_id'],
        }
    
    def _normalize_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Normalize frames with options for dark medical images.
        
        Options:
        1. 'minmax': Per-sample min-max to [0, 1], then to [-1, 1]
        2. 'percentile': Use 1st-99th percentile for robustness
        3. 'clahe': Apply CLAHE for contrast enhancement
        4. 'fixed': Original (x - 0.5) / 0.5
        """
        normalize_mode = getattr(self, 'normalize_mode', 'percentile')
        
        if normalize_mode == 'minmax':
            # Per-sample min-max normalization
            fmin, fmax = frames.min(), frames.max()
            if fmax - fmin > 1e-6:
                frames = (frames - fmin) / (fmax - fmin)  # [0, 1]
            frames = frames * 2 - 1  # [-1, 1]
            
        elif normalize_mode == 'percentile':
            # Use percentiles for robustness to outliers
            frames_flat = frames.flatten()
            p1 = torch.quantile(frames_flat, 0.01)
            p99 = torch.quantile(frames_flat, 0.99)
            if p99 - p1 > 1e-6:
                frames = (frames - p1) / (p99 - p1)
                frames = frames.clamp(0, 1)
            frames = frames * 2 - 1  # [-1, 1]
            
        elif normalize_mode == 'clahe':
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
            # Great for medical images with low contrast
            try:
                import cv2
                frames_np = frames.numpy()
                T, H, W = frames_np.shape
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                
                enhanced = np.zeros_like(frames_np)
                for t in range(T):
                    frame = (frames_np[t] * 255).astype(np.uint8)
                    enhanced[t] = clahe.apply(frame) / 255.0
                
                frames = torch.from_numpy(enhanced).float()
                frames = frames * 2 - 1  # [-1, 1]
            except ImportError:
                print("Warning: cv2 not available for CLAHE, using percentile instead")
                frames_flat = frames.flatten()
                p1 = torch.quantile(frames_flat, 0.01)
                p99 = torch.quantile(frames_flat, 0.99)
                if p99 - p1 > 1e-6:
                    frames = (frames - p1) / (p99 - p1)
                    frames = frames.clamp(0, 1)
                frames = frames * 2 - 1
            
        else:  # 'fixed'
            frames = (frames - 0.5) / 0.5
        
        return frames


# ============================================================================
# Collate Functions
# ============================================================================

def multiview_collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    """Collate multi-view samples."""
    views = batch[0]['views'].keys()
    
    collated = {
        'views': {v: torch.stack([b['views'][v] for b in batch]) for v in views},
        'view_mask': torch.stack([b['view_mask'] for b in batch]),
        'label': torch.stack([b['label'] for b in batch]),
        'patient_id': [b['patient_id'] for b in batch],
    }
    
    return collated


# ============================================================================
# Transform with consistent params across views
# ============================================================================

class MultiViewTemporalTransform:
    """Transform that can be applied consistently across multiple views."""
    
    def __init__(
        self,
        random_horizontal_flip: float = 0.5,
        random_rotation: float = 15.0,
        random_scale: Tuple[float, float] = (0.9, 1.1),
        random_translate: Tuple[float, float] = (0.1, 0.1),
        random_gamma: Tuple[float, float] = (0.8, 1.2),
        random_brightness: float = 0.2,
        random_contrast: float = 0.2,
    ):
        self.random_horizontal_flip = random_horizontal_flip
        self.random_rotation = random_rotation
        self.random_scale = random_scale
        self.random_translate = random_translate
        self.random_gamma = random_gamma
        self.random_brightness = random_brightness
        self.random_contrast = random_contrast
    
    def get_params(self) -> Dict[str, Any]:
        """Generate random transform parameters."""
        return {
            'flip': np.random.random() < self.random_horizontal_flip,
            'angle': np.random.uniform(-self.random_rotation, self.random_rotation),
            'scale': np.random.uniform(*self.random_scale),
            'tx': np.random.uniform(-self.random_translate[0], self.random_translate[0]),
            'ty': np.random.uniform(-self.random_translate[1], self.random_translate[1]),
            'gamma': np.random.uniform(*self.random_gamma),
            'brightness': np.random.uniform(-self.random_brightness, self.random_brightness),
            'contrast': np.random.uniform(1 - self.random_contrast, 1 + self.random_contrast),
        }
    
    def apply_with_params(self, frames: torch.Tensor, params: Dict) -> torch.Tensor:
        """Apply transform with given parameters."""
        # Flip
        if params['flip']:
            frames = torch.flip(frames, dims=[2])  # W dimension
        
        # Rotation, scale, translation
        if params['angle'] != 0 or params['scale'] != 1.0 or params['tx'] != 0 or params['ty'] != 0:
            frames = self._affine_transform(
                frames, params['angle'], params['scale'], params['tx'], params['ty']
            )
        
        # Gamma
        if params['gamma'] != 1.0:
            frames = torch.pow(frames.clamp(min=1e-8), params['gamma'])
        
        # Brightness
        if params['brightness'] != 0:
            frames = frames + params['brightness']
        
        # Contrast
        if params['contrast'] != 1.0:
            mean = frames.mean()
            frames = (frames - mean) * params['contrast'] + mean
        
        return frames.clamp(0, 1)
    
    def _affine_transform(
        self, frames: torch.Tensor, angle: float, scale: float, tx: float, ty: float
    ) -> torch.Tensor:
        """Apply affine transformation to all frames."""
        T, H, W = frames.shape
        
        # Build affine matrix
        angle_rad = np.deg2rad(angle)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        
        theta = torch.tensor([
            [scale * cos_a, -scale * sin_a, tx],
            [scale * sin_a, scale * cos_a, ty],
        ], dtype=frames.dtype).unsqueeze(0).expand(T, -1, -1)
        
        frames = frames.unsqueeze(1)  # (T, 1, H, W)
        grid = F.affine_grid(theta, frames.shape, align_corners=True)
        frames = F.grid_sample(frames, grid, mode='bilinear', padding_mode='reflection', align_corners=True)
        
        return frames.squeeze(1)
    
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """Apply transform with random params."""
        params = self.get_params()
        return self.apply_with_params(frames, params)


# ============================================================================
# DataLoader creation
# ============================================================================

def create_multiview_dataloaders(
    config,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Create dataloaders for multi-view fine-tuning."""
    
    views = config.data.get('views', VIEWS)
    data_root = config.data.root_dir or ''
    
    # Normalization settings - support both old (normalize_mode) and new (mean/std) formats
    if config.data.get('mean') is not None and config.data.get('std') is not None:
        # New format: use mean/std directly
        normalize_mode = 'standard'
        mean_val = config.data.mean
        std_val = config.data.std
        # Handle list/tuple/ListConfig
        if hasattr(mean_val, '__iter__') and not isinstance(mean_val, str):
            norm_mean = float(list(mean_val)[0])
        else:
            norm_mean = float(mean_val)
        if hasattr(std_val, '__iter__') and not isinstance(std_val, str):
            norm_std = float(list(std_val)[0])
        else:
            norm_std = float(std_val)
    else:
        # Old format: use normalize_mode
        normalize_mode = config.data.get('normalize_mode', 'standard')
        norm_mean = 0.5
        norm_std = 0.5
    
    print(f"Normalization: mode={normalize_mode}, mean={norm_mean}, std={norm_std}")
    
    # Transforms
    train_transform = MultiViewTemporalTransform(
        random_horizontal_flip=config.transform.train.get('random_horizontal_flip', 0.5),
        random_rotation=config.transform.train.get('random_rotation', 10),
        random_scale=tuple(config.transform.train.get('random_scale', [0.95, 1.05])),
        random_translate=tuple(config.transform.train.get('random_translate', [0.05, 0.05])),
        random_gamma=tuple(config.transform.train.get('random_gamma', [0.9, 1.1])),
        random_brightness=config.transform.train.get('random_brightness', 0.1),
        random_contrast=config.transform.train.get('random_contrast', 0.1),
    )
    
    # Datasets
    train_dataset = MultiViewVTEDataset(
        data_root=data_root,
        labels_df=train_df,
        n_frames=config.data.n_frames,
        image_size=tuple(config.data.image_size),
        transform=train_transform,
        views=views,
        is_train=True,
        include_uncertain=False,
        normalize_mode=normalize_mode,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    
    val_dataset = MultiViewVTEDataset(
        data_root=data_root,
        labels_df=val_df,
        n_frames=config.data.n_frames,
        image_size=tuple(config.data.image_size),
        transform=None,
        views=views,
        is_train=False,
        include_uncertain=False,
        normalize_mode=normalize_mode,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    
    # Weighted sampler for class imbalance
    sampler = None
    shuffle = True
    if use_weighted_sampler:
        labels = [train_dataset.patient_data[p]['label'] for p in train_dataset.patient_ids]
        n_pos = sum(1 for l in labels if l == 1)
        n_neg = sum(1 for l in labels if l == 0)
        
        weight_pos = len(labels) / (2 * n_pos) if n_pos > 0 else 1.0
        weight_neg = len(labels) / (2 * n_neg) if n_neg > 0 else 1.0
        
        sample_weights = [weight_pos if l == 1 else weight_neg for l in labels]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        shuffle = False
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=config.train.n_workers,
        pin_memory=config.train.pin_memory,
        collate_fn=multiview_collate_fn,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.n_workers,
        pin_memory=config.train.pin_memory,
        collate_fn=multiview_collate_fn,
    )
    
    test_loader = None
    if test_df is not None:
        test_dataset = MultiViewVTEDataset(
            data_root=data_root,
            labels_df=test_df,
            n_frames=config.data.n_frames,
            image_size=tuple(config.data.image_size),
            transform=None,
            views=views,
            is_train=False,
            include_uncertain=False,
            normalize_mode=normalize_mode,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.train.batch_size,
            shuffle=False,
            num_workers=config.train.n_workers,
            pin_memory=config.train.pin_memory,
            collate_fn=multiview_collate_fn,
        )
    
    return train_loader, val_loader, test_loader


def create_singleview_pretrain_dataloader(
    config,
    labels_df: pd.DataFrame,
) -> DataLoader:
    """Create dataloader for single-view pretraining."""
    
    views = config.data.get('views', VIEWS)
    data_root = config.data.root_dir or ''
    
    transform = MultiViewTemporalTransform(
        random_horizontal_flip=config.transform.get('random_horizontal_flip', 0.5),
        random_rotation=config.transform.get('random_rotation', 15),
        random_scale=tuple(config.transform.get('random_scale', [0.9, 1.1])),
        random_translate=tuple(config.transform.get('random_translate', [0.1, 0.1])),
        random_gamma=tuple(config.transform.get('random_gamma', [0.8, 1.2])),
        random_brightness=config.transform.get('random_brightness', 0.2),
        random_contrast=config.transform.get('random_contrast', 0.2),
    )
    
    dataset = SingleViewVTEDataset(
        data_root=data_root,
        labels_df=labels_df,
        n_frames=config.data.n_frames,
        image_size=tuple(config.data.image_size),
        transform=transform,
        views=views,
        include_uncertain=True,
    )
    
    loader = DataLoader(
        dataset,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.n_workers,
        pin_memory=config.train.pin_memory,
        drop_last=True,
    )
    
    return loader