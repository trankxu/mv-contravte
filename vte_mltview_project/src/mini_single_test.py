"""
Minimal test: Use the WORKING single-view model architecture on 4ch data.

This isolates whether the problem is:
1. Multi-view architecture → Single-view should work
2. Data loading → Single-view will also fail
3. Something else fundamental

Usage:
    python src/minimal_test_singleview.py \
        --train_csv data/splits/train_multiview.csv \
        --val_csv data/splits/val_multiview.csv \
        --view 4ch
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import f1_score, roc_auc_score


# ============================================================================
# Simple Dataset - matches working single-view code
# ============================================================================

class SimpleViewDataset(Dataset):
    """Minimal dataset for single view."""
    
    def __init__(self, df, view, data_root='', image_size=(224, 224), n_frames=20, is_train=True):
        self.data_root = Path(data_root) if data_root else Path('.')
        self.image_size = image_size
        self.n_frames = n_frames
        self.is_train = is_train
        
        # Filter to specific view
        view_df = df[df['view'] == view].copy()
        
        # Group by patient
        self.samples = []
        for pid, group in view_df.groupby('patient_id'):
            row = group.iloc[0]
            self.samples.append({
                'patient_id': pid,
                'frames_dir': row['frames_dir'],
                'label': row['label'],
            })
        
        print(f"SimpleViewDataset ({view}): {len(self.samples)} patients")
        print(f"  Data root: {self.data_root}")
        labels = [s['label'] for s in self.samples]
        print(f"  Labels: {sum(labels)} positive, {len(labels) - sum(labels)} negative")
    
    def __len__(self):
        return len(self.samples)
    
    def _load_frames(self, frames_dir):
        """Load frames from directory."""
        # Combine data_root with frames_dir from CSV
        frames_path = self.data_root / frames_dir
        
        frame_files = sorted(frames_path.glob('*.png'))
        if len(frame_files) == 0:
            frame_files = sorted(frames_path.glob('*.jpg'))
        
        # DEBUG: Print first time
        if not hasattr(self, '_debug_printed'):
            self._debug_printed = True
            print(f"\n[DEBUG] _load_frames:")
            print(f"  frames_dir (from CSV): {frames_dir}")
            print(f"  data_root: {self.data_root}")
            print(f"  full path: {frames_path}")
            print(f"  exists: {frames_path.exists()}")
            print(f"  is_dir: {frames_path.is_dir() if frames_path.exists() else 'N/A'}")
            if frames_path.exists():
                png_count = len(list(frames_path.glob('*.png')))
                jpg_count = len(list(frames_path.glob('*.jpg')))
                print(f"  n_png: {png_count}, n_jpg: {jpg_count}")
                all_files = list(frames_path.iterdir())[:5]
                print(f"  first 5 files: {[f.name for f in all_files]}")
            print()
        
        if len(frame_files) == 0:
            return torch.zeros(self.n_frames, *self.image_size)
        
        # Sample frames uniformly
        n_available = len(frame_files)
        if n_available >= self.n_frames:
            indices = np.linspace(0, n_available - 1, self.n_frames, dtype=int)
        else:
            indices = list(range(n_available)) + [n_available - 1] * (self.n_frames - n_available)
        
        frames = []
        for idx in indices:
            img = Image.open(str(frame_files[idx])).convert('L')
            img = img.resize(self.image_size)
            frames.append(torch.from_numpy(np.array(img)).float() / 255.0)
        
        return torch.stack(frames)  # (T, H, W)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load frames
        frames = self._load_frames(sample['frames_dir'])  # (T, H, W)
        
        # Simple normalization: (x - 0.5) / 0.5 -> [-1, 1]
        frames = (frames - 0.5) / 0.5
        
        # Reshape: (T, H, W) -> (1, H, W, T)
        frames = frames.permute(1, 2, 0).unsqueeze(0)  # (1, H, W, T)
        
        return {
            'image': frames,
            'label': torch.tensor(sample['label'], dtype=torch.long),
            'patient_id': sample['patient_id'],
        }


# ============================================================================
# Simple Model - minimal working classifier
# ============================================================================

class SimpleConvBlock(nn.Module):
    """Simple 3D conv block."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x


class SimpleClassifier(nn.Module):
    """Minimal 3D CNN classifier - known to work."""
    
    def __init__(self, in_chans=1, num_classes=2):
        super().__init__()
        
        # Simple CNN backbone
        self.conv1 = SimpleConvBlock(in_chans, 32)    # (1, 224, 224, 20) -> (32, 112, 112, 10)
        self.conv2 = SimpleConvBlock(32, 64)          # -> (64, 56, 56, 5)
        self.conv3 = SimpleConvBlock(64, 128)         # -> (128, 28, 28, 2)
        self.conv4 = SimpleConvBlock(128, 256)        # -> (256, 14, 14, 1)
        
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Linear(256, num_classes)
    
    def forward(self, x):
        # x: (B, 1, H, W, T)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        x = self.gap(x)  # (B, 256, 1, 1, 1)
        x = x.view(x.size(0), -1)  # (B, 256)
        x = self.head(x)  # (B, num_classes)
        return x


# ============================================================================
# Training
# ============================================================================

def find_optimal_threshold(y_true, y_prob):
    best_f1, best_thresh = 0, 0.5
    for thresh in np.arange(0.1, 0.9, 0.05):
        preds = (y_prob >= thresh).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, thresh
    return best_thresh


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_probs, all_labels = [], []
    
    for batch in tqdm(loader, desc='Train'):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            probs = F.softmax(logits, dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        total_loss += loss.item()
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Check for collapse
    print(f"  Train probs: min={all_probs.min():.4f}, max={all_probs.max():.4f}, "
          f"std={all_probs.std():.6f}, unique={len(np.unique(all_probs.round(4)))}")
    
    return total_loss / len(loader), all_probs, all_labels


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_probs, all_labels, all_pids = [], [], []
    
    for batch in tqdm(loader, desc='Val'):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        logits = model(images)
        loss = criterion(logits, labels)
        
        probs = F.softmax(logits, dim=1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_pids.extend(batch['patient_id'])
        
        total_loss += loss.item()
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Check for collapse
    print(f"  Val probs: min={all_probs.min():.4f}, max={all_probs.max():.4f}, "
          f"std={all_probs.std():.6f}, unique={len(np.unique(all_probs.round(4)))}")
    
    # Metrics
    thresh = find_optimal_threshold(all_labels, all_probs)
    preds = (all_probs >= thresh).astype(int)
    
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.5
    
    f1 = f1_score(all_labels, preds, zero_division=0)
    
    return total_loss / len(loader), auc, f1, thresh, all_probs, all_labels, all_pids


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Testing view: {args.view}")
    print(f"Data root: {args.data_root}")
    print(f"Current working directory: {Path.cwd()}")
    
    # Load data
    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)
    
    # Debug: show first few frames_dir values
    print(f"\nFirst 3 frames_dir values for view '{args.view}' in train_csv:")
    view_rows = train_df[train_df['view'] == args.view].head(3)
    for _, row in view_rows.iterrows():
        fd = row['frames_dir']
        # Construct full path with data_root
        full_path = Path(args.data_root) / fd if args.data_root else Path(fd)
        exists = full_path.exists()
        print(f"  CSV frames_dir: {fd}")
        print(f"  Full path: {full_path}")
        print(f"    exists: {exists}")
        if exists:
            n_files = len(list(full_path.glob('*')))
            print(f"    n_files: {n_files}")
            if n_files > 0:
                first_files = list(full_path.glob('*'))[:3]
                print(f"    first files: {[f.name for f in first_files]}")
    print()
    
    # Load data
    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)
    
    # Create datasets
    train_dataset = SimpleViewDataset(train_df, args.view, data_root=args.data_root, is_train=True)
    val_dataset = SimpleViewDataset(val_df, args.view, data_root=args.data_root, is_train=False)
    
    if len(train_dataset) == 0:
        print(f"ERROR: No training data for view {args.view}")
        return
    
    # Weighted sampler
    labels = [s['label'] for s in train_dataset.samples]
    class_counts = np.bincount(labels)
    weights = 1.0 / class_counts
    sample_weights = [weights[l] for l in labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    train_loader = DataLoader(train_dataset, batch_size=8, sampler=sampler, num_workers=0)  # 0 for debug
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)  # 0 for debug
    
    # Model
    model = SimpleClassifier(in_chans=1, num_classes=2).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Quick test: check if model produces different outputs
    print("\n=== Initial Model Test ===")
    model.eval()
    with torch.no_grad():
        batch = next(iter(train_loader))
        images = batch['image'].to(device)
        labels_batch = batch['label']
        
        print(f"Input: shape={list(images.shape)}, mean={images.mean():.4f}, std={images.std():.4f}")
        
        # Check inter-sample variation
        if images.shape[0] > 1:
            diff = (images[0] - images[1]).abs().mean().item()
            print(f"Sample 0 vs 1 difference: {diff:.6f}")
        
        logits = model(images)
        probs = F.softmax(logits, dim=1)[:, 1]
        
        print(f"Logits: mean={logits.mean():.4f}, std={logits.std():.4f}")
        print(f"Probs: {probs.cpu().numpy().round(4)}")
        print(f"Labels: {labels_batch.tolist()}")
        
        if probs.std() < 0.01:
            print("[WARNING] Very low prob variance - model may collapse!")
        else:
            print("[OK] Model produces varied outputs")
    print("=" * 40 + "\n")
    
    # Training
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.5]).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    
    best_auc = 0
    for epoch in range(30):
        train_loss, train_probs, train_labels = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        val_loss, val_auc, val_f1, thresh, val_probs, val_labels, val_pids = validate(
            model, val_loader, criterion, device
        )
        
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
              f"val_auc={val_auc:.4f}, val_f1={val_f1:.4f}, thresh={thresh:.2f}")
        
        if val_auc > best_auc:
            best_auc = val_auc
            print(f"  *** New best AUC: {best_auc:.4f} ***")
        
        # Early check for collapse
        if epoch >= 3 and train_probs.std() < 0.001:
            print("\n[ERROR] Model collapsed! All outputs are identical.")
            print("Possible causes:")
            print("  1. Learning rate too high")
            print("  2. Data loading issue")
            print("  3. Model architecture problem")
            break
    
    print(f"\nFinal best AUC: {best_auc:.4f}")
    
    # Print final predictions
    print("\nFinal validation predictions:")
    for pid, label, prob in zip(val_pids, val_labels, val_probs):
        pred = 1 if prob >= thresh else 0
        print(f"  {pid}: label={label}, pred={pred}, prob={prob:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_csv', type=str, required=True)
    parser.add_argument('--val_csv', type=str, required=True)
    parser.add_argument('--data_root', type=str, default='data', help='Root directory for data (prepended to frames_dir from CSV)')
    parser.add_argument('--view', type=str, default='4ch')
    args = parser.parse_args()
    main(args)