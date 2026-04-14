"""
Split Evidence Windows by Chart IDs

Splits evidence_windows.jsonl into train/val/test using the exact same chart splits
that were determined during triplet generation. This ensures perfect alignment between
triplet datasets and evidence window datasets.

Flow:
1. Load chart splits from triplets/chart_splits.json (created by window_triplet_writer.py)
2. Load all evidence windows from evidence_windows.jsonl
3. Assign each window to train/val/test based on its chart_id
4. Write split files and verify zero overlap
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict


def split_evidence_windows_by_charts(evidence_windows_file: str, 
                                     chart_splits_file: str,
                                     output_dir: str):
    """Split evidence windows using pre-determined chart splits from triplet generation"""
    
    print(f"\n{'='*70}")
    print("Evidence Window Splitter - Using Triplet Chart Splits")
    print(f"{'='*70}")
    
    # Load chart splits from triplet generation
    print(f"\n1. Loading chart splits from: {chart_splits_file}")
    with open(chart_splits_file, 'r') as f:
        chart_splits = json.load(f)
    
    train_charts_set = set(chart_splits['train_charts'])
    val_charts_set = set(chart_splits['val_charts'])
    test_charts_set = set(chart_splits['test_charts'])
    
    print(f"   Train charts: {len(train_charts_set):,}")
    print(f"   Val charts: {len(val_charts_set):,}")
    print(f"   Test charts: {len(test_charts_set):,}")
    
    # Load evidence windows
    print(f"\n2. Loading evidence windows from: {evidence_windows_file}")
    train_windows = []
    val_windows = []
    test_windows = []
    skipped = 0
    
    with open(evidence_windows_file, 'r') as f:
        for line in f:
            window = json.loads(line.strip())
            chart_id = window['chart_id']
            
            if chart_id in train_charts_set:
                train_windows.append(window)
            elif chart_id in val_charts_set:
                val_windows.append(window)
            elif chart_id in test_charts_set:
                test_windows.append(window)
            else:
                skipped += 1
    
    total_windows = len(train_windows) + len(val_windows) + len(test_windows)
    
    print(f"   Total windows loaded: {total_windows:,}")
    print(f"   Train: {len(train_windows):,} ({len(train_windows)/total_windows*100:.1f}%)")
    print(f"   Val: {len(val_windows):,} ({len(val_windows)/total_windows*100:.1f}%)")
    print(f"   Test: {len(test_windows):,} ({len(test_windows)/total_windows*100:.1f}%)")
    if skipped > 0:
        print(f"   Skipped (not in chart splits): {skipped:,}")
    
    # Write split files
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n3. Writing split files to: {output_dir}")
    
    train_file = output_dir_path / "train_evidence_windows.jsonl"
    val_file = output_dir_path / "val_evidence_windows.jsonl"
    test_file = output_dir_path / "test_evidence_windows.jsonl"
    
    with open(train_file, 'w') as f:
        for window in train_windows:
            f.write(json.dumps(window) + '\n')
    
    with open(val_file, 'w') as f:
        for window in val_windows:
            f.write(json.dumps(window) + '\n')
    
    with open(test_file, 'w') as f:
        for window in test_windows:
            f.write(json.dumps(window) + '\n')
    
    print(f"   ✓ {train_file.name}: {len(train_windows):,} windows")
    print(f"   ✓ {val_file.name}: {len(val_windows):,} windows")
    print(f"   ✓ {test_file.name}: {len(test_windows):,} windows")
    
    # Verify no overlap
    print(f"\n4. Verifying chart isolation...")
    train_chart_ids = {w['chart_id'] for w in train_windows}
    val_chart_ids = {w['chart_id'] for w in val_windows}
    test_chart_ids = {w['chart_id'] for w in test_windows}
    
    train_val_overlap = train_chart_ids & val_chart_ids
    train_test_overlap = train_chart_ids & test_chart_ids
    val_test_overlap = val_chart_ids & test_chart_ids
    
    print(f"   Train-Val chart overlap: {len(train_val_overlap)}")
    print(f"   Train-Test chart overlap: {len(train_test_overlap)}")
    print(f"   Val-Test chart overlap: {len(val_test_overlap)}")
    
    if len(train_val_overlap) == 0 and len(train_test_overlap) == 0 and len(val_test_overlap) == 0:
        print(f"   ✓ Perfect isolation - ZERO chart overlap!")
    else:
        print(f"   ✗ WARNING: Chart overlap detected!")
    
    # Additional statistics
    print(f"\n5. Statistics:")
    print(f"   Unique charts in train: {len(train_chart_ids):,}")
    print(f"   Unique charts in val: {len(val_chart_ids):,}")
    print(f"   Unique charts in test: {len(test_chart_ids):,}")
    print(f"   Avg windows per chart (train): {len(train_windows)/len(train_chart_ids):.1f}")
    print(f"   Avg windows per chart (val): {len(val_windows)/len(val_chart_ids):.1f}")
    print(f"   Avg windows per chart (test): {len(test_windows)/len(test_chart_ids):.1f}")
    
    print(f"\n{'='*70}")
    print("Evidence window splitting complete!")
    print(f"{'='*70}\n")
    
    return {
        'train': len(train_windows),
        'val': len(val_windows),
        'test': len(test_windows),
        'train_charts': len(train_chart_ids),
        'val_charts': len(val_chart_ids),
        'test_charts': len(test_chart_ids),
        'overlaps': {
            'train_val': len(train_val_overlap),
            'train_test': len(train_test_overlap),
            'val_test': len(val_test_overlap)
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Split evidence windows using chart splits from triplet generation'
    )
    parser.add_argument(
        '--evidence_windows',
        type=str,
        required=True,
        help='Path to evidence_windows.jsonl file'
    )
    parser.add_argument(
        '--chart_splits',
        type=str,
        required=True,
        help='Path to chart_splits.json file (from triplet generation)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory for split files'
    )
    
    args = parser.parse_args()
    
    evidence_windows_file = Path(args.evidence_windows)
    chart_splits_file = Path(args.chart_splits)
    output_dir = Path(args.output_dir)
    
    if not evidence_windows_file.exists():
        print(f"ERROR: Evidence windows file not found: {evidence_windows_file}")
        sys.exit(1)
    
    if not chart_splits_file.exists():
        print(f"ERROR: Chart splits file not found: {chart_splits_file}")
        print(f"Please run triplet_training_pipeline.py first to generate chart splits")
        sys.exit(1)
    
    split_evidence_windows_by_charts(
        str(evidence_windows_file),
        str(chart_splits_file),
        str(output_dir)
    )