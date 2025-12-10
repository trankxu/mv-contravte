#!/usr/bin/env python3
"""
Split multi-view dataset into train/val/test splits.

Stratified split at patient level, then includes all views/clips for each patient.
Only uses 2ch, 3ch, 4ch views.

Usage:
    python scripts/split_multiview_data.py \
        --input_csv all_data_multiview.csv \
        --output_dir splits \
        --train_ratio 0.7 \
        --val_ratio 0.15 \
        --test_ratio 0.15
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def split_multiview_data(
    input_csv: str,
    output_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    views: list = ['2ch', '3ch', '4ch'],
    seed: int = 42,
    include_uncertain_in_pretrain: bool = True,
):
    """
    Split multi-view data into train/val/test at patient level.
    
    Args:
        input_csv: Path to all_data_multiview.csv
        output_dir: Output directory for split CSVs
        train_ratio: Fraction for training
        val_ratio: Fraction for validation  
        test_ratio: Fraction for test
        views: List of views to include
        seed: Random seed
        include_uncertain_in_pretrain: Include uncertain labels in pretrain set
    """
    np.random.seed(seed)
    
    # Load data
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} total samples")
    
    # Filter to target views
    df = df[df['view'].isin(views)].copy()
    print(f"Filtered to {views}: {len(df)} samples")
    
    # Fix Windows path separators
    df['frames_dir'] = df['frames_dir'].str.replace('\\', '/')
    
    # Get patient-level info (certain labels only for stratification)
    certain_df = df[~df['is_uncertain']]
    patient_labels = certain_df.groupby('patient_id')['label'].first().reset_index()
    print(f"\nPatients with certain labels: {len(patient_labels)}")
    print(f"  VTE+: {(patient_labels['label'] == 1).sum()}")
    print(f"  VTE-: {(patient_labels['label'] == 0).sum()}")
    
    # Stratified split at patient level
    patients_pos = patient_labels[patient_labels['label'] == 1]['patient_id'].tolist()
    patients_neg = patient_labels[patient_labels['label'] == 0]['patient_id'].tolist()
    
    # Split positive patients
    n_pos = len(patients_pos)
    n_train_pos = int(n_pos * train_ratio)
    n_val_pos = int(n_pos * val_ratio)
    
    np.random.shuffle(patients_pos)
    train_pos = patients_pos[:n_train_pos]
    val_pos = patients_pos[n_train_pos:n_train_pos + n_val_pos]
    test_pos = patients_pos[n_train_pos + n_val_pos:]
    
    # Split negative patients
    n_neg = len(patients_neg)
    n_train_neg = int(n_neg * train_ratio)
    n_val_neg = int(n_neg * val_ratio)
    
    np.random.shuffle(patients_neg)
    train_neg = patients_neg[:n_train_neg]
    val_neg = patients_neg[n_train_neg:n_train_neg + n_val_neg]
    test_neg = patients_neg[n_train_neg + n_val_neg:]
    
    # Combine
    train_patients = set(train_pos + train_neg)
    val_patients = set(val_pos + val_neg)
    test_patients = set(test_pos + test_neg)
    
    print(f"\nPatient split:")
    print(f"  Train: {len(train_patients)} ({len(train_pos)} VTE+, {len(train_neg)} VTE-)")
    print(f"  Val:   {len(val_patients)} ({len(val_pos)} VTE+, {len(val_neg)} VTE-)")
    print(f"  Test:  {len(test_patients)} ({len(test_pos)} VTE+, {len(test_neg)} VTE-)")
    
    # Get all samples for each split (certain labels only for finetune)
    train_df = certain_df[certain_df['patient_id'].isin(train_patients)].copy()
    val_df = certain_df[certain_df['patient_id'].isin(val_patients)].copy()
    test_df = certain_df[certain_df['patient_id'].isin(test_patients)].copy()
    
    print(f"\nSample split (certain labels, all views):")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Val:   {len(val_df)} samples")
    print(f"  Test:  {len(test_df)} samples")
    
    # View distribution
    print(f"\nTrain view distribution:")
    print(train_df['view'].value_counts())
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save splits
    train_df.to_csv(output_dir / 'train.csv', index=False)
    val_df.to_csv(output_dir / 'val.csv', index=False)
    test_df.to_csv(output_dir / 'test.csv', index=False)
    
    # Create pretrain set (includes uncertain + all patients)
    if include_uncertain_in_pretrain:
        # Include all samples (uncertain + certain) from all patients
        pretrain_df = df.copy()
    else:
        # Only certain samples
        pretrain_df = certain_df.copy()
    
    pretrain_df.to_csv(output_dir / 'pretrain.csv', index=False)
    print(f"\nPretrain set: {len(pretrain_df)} samples")
    
    # Save summary
    summary = {
        'total_samples': len(df),
        'views': views,
        'train_patients': len(train_patients),
        'val_patients': len(val_patients),
        'test_patients': len(test_patients),
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'pretrain_samples': len(pretrain_df),
        'seed': seed,
    }
    
    import json
    with open(output_dir / 'split_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSaved splits to {output_dir}")
    
    return train_df, val_df, test_df, pretrain_df


def main():
    parser = argparse.ArgumentParser(description='Split multi-view data')
    parser.add_argument('--input_csv', type=str, required=True, help='Input CSV path')
    parser.add_argument('--output_dir', type=str, default='splits', help='Output directory')
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--test_ratio', type=float, default=0.15)
    parser.add_argument('--views', type=str, nargs='+', default=['2ch', '3ch', '4ch'])
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    split_multiview_data(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        views=args.views,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()