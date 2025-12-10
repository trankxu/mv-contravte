#!/usr/bin/env python3
"""
Multi-view Cardiac MRI Data Preprocessing Script

Processes raw DICOM files → PNG frames → unified CSV for training.
Output CSV is compatible with existing VTE dataset/training code.

Views: 4ch, 3ch, 2ch, short_axis, long_axis

Usage:
    python scripts/prepare_multiview_data.py \
        --raw_data_root raw_iprime_data \
        --cardiac_csv cardiac_with_vte.csv \
        --existing_csv all_data.csv \
        --output_dir processed_multiview \
        --output_csv all_data_multiview.csv
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False
    print("Warning: pydicom not installed. Install with: pip install pydicom")


# ============================================================================
# Configuration
# ============================================================================

SUPPORTED_VIEWS = ['4ch', '3ch', '2ch', 'short_axis', 'long_axis']
MIN_FRAMES = 15
TARGET_FRAMES = 20
IMAGE_SIZE = 224


# ============================================================================
# DICOM Processing
# ============================================================================

def read_dicom(dicom_path: str) -> Optional[np.ndarray]:
    """Read DICOM file and return normalized pixel array (0-255)."""
    try:
        dcm = pydicom.dcmread(dicom_path)
        pixel_array = dcm.pixel_array
        
        # Apply VOI LUT if available
        try:
            pixel_array = apply_voi_lut(pixel_array, dcm)
        except:
            pass
        
        # Normalize to 0-255
        pixel_array = pixel_array.astype(np.float32)
        pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min() + 1e-8)
        pixel_array = (pixel_array * 255).astype(np.uint8)
        
        return pixel_array
    except Exception as e:
        return None


def get_dicom_files(series_dir: str) -> List[str]:
    """Get sorted DICOM files in directory."""
    dicom_files = []
    for f in os.listdir(series_dir):
        if f.endswith('.dcm') or '.' not in f:
            dicom_files.append(os.path.join(series_dir, f))
    dicom_files.sort()
    return dicom_files


def interpolate_frames(frames: np.ndarray, target: int) -> np.ndarray:
    """Interpolate frames to target count using linear interpolation."""
    n = len(frames)
    if n >= target:
        return frames
    
    old_idx = np.linspace(0, n - 1, n)
    new_idx = np.linspace(0, n - 1, target)
    
    interpolated = np.zeros((target, frames.shape[1], frames.shape[2]), dtype=frames.dtype)
    for i in range(frames.shape[1]):
        for j in range(frames.shape[2]):
            interpolated[:, i, j] = np.interp(new_idx, old_idx, frames[:, i, j])
    
    return interpolated


def process_series(
    series_dir: str,
    output_dir: str,
    target_frames: int = TARGET_FRAMES,
    image_size: int = IMAGE_SIZE,
) -> List[Tuple[str, int, int]]:
    """
    Process DICOM series to PNG frames.
    
    Returns list of (output_frames_dir, n_frames, clip_idx) for each clip.
    Short sequences (<target) are interpolated.
    Long sequences (>target) are split into non-overlapping clips.
    """
    dicom_files = get_dicom_files(series_dir)
    if len(dicom_files) == 0:
        return []
    
    # Read all frames
    frames = []
    for dcm_path in dicom_files:
        pixel_array = read_dicom(dcm_path)
        if pixel_array is not None:
            # Handle multi-dimensional data
            if pixel_array.ndim > 2:
                pixel_array = pixel_array[..., 0] if pixel_array.shape[-1] in [1, 3, 4] else pixel_array[0]
            # Resize
            pixel_array = cv2.resize(pixel_array, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
            frames.append(pixel_array)
    
    if len(frames) == 0:
        return []
    
    frames = np.array(frames)
    n_frames = len(frames)
    
    results = []
    
    if n_frames < target_frames:
        # Interpolate short sequence to target
        frames = interpolate_frames(frames, target_frames)
        clip_dir = os.path.join(output_dir, 'frames')
        os.makedirs(clip_dir, exist_ok=True)
        
        for i, frame in enumerate(frames):
            cv2.imwrite(os.path.join(clip_dir, f'frame_{i:04d}.png'), frame)
        
        results.append((clip_dir, target_frames, 0))
    
    elif n_frames == target_frames:
        # Exact match - use as-is
        clip_dir = os.path.join(output_dir, 'frames')
        os.makedirs(clip_dir, exist_ok=True)
        
        for i, frame in enumerate(frames):
            cv2.imwrite(os.path.join(clip_dir, f'frame_{i:04d}.png'), frame)
        
        results.append((clip_dir, target_frames, 0))
    
    else:
        # Split into non-overlapping clips
        n_clips = n_frames // target_frames
        
        for clip_idx in range(n_clips):
            start = clip_idx * target_frames
            end = start + target_frames
            clip_frames = frames[start:end]
            
            clip_dir = os.path.join(output_dir + f'_clip{clip_idx:02d}', 'frames')
            os.makedirs(clip_dir, exist_ok=True)
            
            for i, frame in enumerate(clip_frames):
                cv2.imwrite(os.path.join(clip_dir, f'frame_{i:04d}.png'), frame)
            
            results.append((clip_dir, target_frames, clip_idx))
    
    return results


# ============================================================================
# Main Processing Pipeline
# ============================================================================

def process_all_views(
    cardiac_df: pd.DataFrame,
    existing_df: pd.DataFrame,
    raw_data_root: str,
    output_dir: str,
    target_frames: int = TARGET_FRAMES,
    image_size: int = IMAGE_SIZE,
    min_frames: int = MIN_FRAMES,
) -> pd.DataFrame:
    """
    Process all views from cardiac_with_vte.csv and merge with existing 4ch data.
    
    Returns combined DataFrame compatible with existing dataset code.
    """
    
    # Filter valid series (supported views + minimum frames)
    valid_df = cardiac_df[
        (cardiac_df['view_type'].isin(SUPPORTED_VIEWS)) &
        (cardiac_df['num_dicom_files'] >= min_frames)
    ].copy()
    print(f"Valid series (supported views, >= {min_frames} frames): {len(valid_df)}")
    
    # Get existing 4ch patient IDs to skip
    existing_patients_4ch = set(existing_df['patient_id'].unique())
    print(f"Existing 4ch patients: {len(existing_patients_4ch)}")
    
    # Process new views
    new_records = []
    
    for _, row in tqdm(valid_df.iterrows(), total=len(valid_df), desc="Processing series"):
        case_folder = row['case_folder']
        patient_id = case_folder.split('_')[0]
        view_type = row['view_type']
        serial_folder = row['serial_folder']
        
        # Skip 4ch for existing patients (already processed)
        if view_type == '4ch' and patient_id in existing_patients_4ch:
            continue
        
        # Get VTE label
        vte_label = row['vte_label']
        is_uncertain = pd.isna(vte_label) or vte_label == -1
        label = int(vte_label) if not is_uncertain else -1
        
        # Find series path
        series_path = os.path.join(raw_data_root, case_folder, serial_folder)
        
        if not os.path.exists(series_path):
            # Try path from CSV (handle Windows paths)
            alt_path = row.get('serial_path', '')
            if alt_path:
                alt_path = alt_path.replace('..\\', '').replace('\\', '/')
                series_path = os.path.join(os.path.dirname(raw_data_root), alt_path)
        
        if not os.path.exists(series_path):
            continue
        
        # Create output folder
        folder_name = f"{case_folder}_{view_type}_{serial_folder}"
        output_folder = os.path.join(output_dir, folder_name)
        
        # Process series
        try:
            clips = process_series(
                series_dir=series_path,
                output_dir=output_folder,
                target_frames=target_frames,
                image_size=image_size,
            )
            
            for frames_dir, n_frames, clip_idx in clips:
                clip_folder_name = folder_name if clip_idx == 0 else f"{folder_name}_clip{clip_idx:02d}"
                
                new_records.append({
                    'patient_id': patient_id,
                    'folder_name': clip_folder_name,
                    'frames_dir': frames_dir,
                    'n_frames': n_frames,
                    'width': image_size,
                    'height': image_size,
                    'label': label,
                    'is_uncertain': is_uncertain,
                    'clip_idx': clip_idx,
                    'original_folder': folder_name,
                    'view': view_type,
                })
                
        except Exception as e:
            print(f"Error processing {series_path}: {e}")
            continue
    
    print(f"New samples created: {len(new_records)}")
    
    # Prepare existing data
    existing_df = existing_df.copy()
    if 'view' not in existing_df.columns:
        existing_df['view'] = '4ch'
    if 'clip_idx' not in existing_df.columns:
        existing_df['clip_idx'] = 0
    
    # Select columns for output
    output_cols = [
        'patient_id', 'folder_name', 'frames_dir', 'n_frames',
        'width', 'height', 'label', 'is_uncertain', 'clip_idx',
        'original_folder', 'view'
    ]
    
    # Ensure existing_df has all columns
    for col in output_cols:
        if col not in existing_df.columns:
            if col == 'original_folder':
                existing_df[col] = existing_df['folder_name']
            else:
                existing_df[col] = ''
    
    # Combine
    existing_subset = existing_df[output_cols]
    new_df = pd.DataFrame(new_records)[output_cols] if new_records else pd.DataFrame(columns=output_cols)
    
    combined_df = pd.concat([existing_subset, new_df], ignore_index=True)
    combined_df = combined_df.sort_values(['patient_id', 'view', 'clip_idx']).reset_index(drop=True)
    
    return combined_df


def print_summary(df: pd.DataFrame):
    """Print dataset summary statistics."""
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    
    print(f"\nTotal samples (clips): {len(df)}")
    print(f"Unique patients: {df['patient_id'].nunique()}")
    
    print(f"\nSamples by view:")
    for view in SUPPORTED_VIEWS:
        n = len(df[df['view'] == view])
        if n > 0:
            print(f"  {view}: {n}")
    
    certain_df = df[~df['is_uncertain']]
    print(f"\nLabels (certain only):")
    print(f"  VTE+: {len(certain_df[certain_df['label'] == 1])}")
    print(f"  VTE-: {len(certain_df[certain_df['label'] == 0])}")
    print(f"  Uncertain: {len(df[df['is_uncertain']])}")
    
    views_per_patient = df.groupby('patient_id')['view'].apply(lambda x: len(x.unique()))
    print(f"\nViews per patient: min={views_per_patient.min()}, max={views_per_patient.max()}, mean={views_per_patient.mean():.1f}")
    
    print("="*60)


def main(args):
    print("="*60)
    print("Multi-View Cardiac MRI Preprocessing")
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    if not PYDICOM_AVAILABLE:
        print("ERROR: pydicom required. Install: pip install pydicom")
        sys.exit(1)
    
    # Load data
    print(f"\nLoading cardiac_with_vte.csv: {args.cardiac_csv}")
    cardiac_df = pd.read_csv(args.cardiac_csv)
    print(f"Total series: {len(cardiac_df)}")
    
    print(f"\nLoading existing all_data.csv: {args.existing_csv}")
    existing_df = pd.read_csv(args.existing_csv)
    print(f"Existing samples: {len(existing_df)}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process all views
    combined_df = process_all_views(
        cardiac_df=cardiac_df,
        existing_df=existing_df,
        raw_data_root=args.raw_data_root,
        output_dir=args.output_dir,
        target_frames=args.n_frames,
        image_size=args.image_size,
        min_frames=args.min_frames,
    )
    
    # Save output CSV
    combined_df.to_csv(args.output_csv, index=False)
    print(f"\nSaved: {args.output_csv}")
    
    # Print summary
    print_summary(combined_df)
    
    print(f"\nEnd: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Done!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess multi-view cardiac MRI data')
    parser.add_argument('--raw_data_root', type=str, required=True, help='Path to raw_iprime_data/')
    parser.add_argument('--cardiac_csv', type=str, required=True, help='Path to cardiac_with_vte.csv')
    parser.add_argument('--existing_csv', type=str, required=True, help='Path to existing all_data.csv')
    parser.add_argument('--output_dir', type=str, default='processed_multiview', help='Output directory for frames')
    parser.add_argument('--output_csv', type=str, default='all_data_multiview.csv', help='Output CSV path')
    parser.add_argument('--n_frames', type=int, default=20, help='Target frames per clip')
    parser.add_argument('--image_size', type=int, default=224, help='Output image size')
    parser.add_argument('--min_frames', type=int, default=15, help='Minimum frames to include')
    
    args = parser.parse_args()
    main(args)