"""
Redistribute Triplets Script

Takes existing train, val, and test triplet files and redistributes them
so that each split contains ALL DX codes with a specified ratio.

Default ratio: 70% train, 15% val, 15% test per DX code
"""

import argparse
import json
import logging
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class RedistributionConfig:
    """Configuration for triplet redistribution"""
    train_ratio: float = 0.70  # 70% to train
    val_ratio: float = 0.15    # 15% to val
    test_ratio: float = 0.15   # 15% to test
    random_seed: int = 42
    
    def __post_init__(self):
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"Ratios must sum to 1.0, got {total}")


def load_triplets(filepath: str) -> List[dict]:
    """Load triplets from a JSONL file"""
    triplets = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                triplets.append(json.loads(line))
    return triplets


def save_triplets(triplets: List[dict], filepath: str):
    """Save triplets to a JSONL file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for triplet in triplets:
            f.write(json.dumps(triplet, ensure_ascii=False) + '\n')


def get_dx_code_from_triplet(triplet: dict) -> str:
    """Extract DX code from a triplet (handles nested structure)"""
    # Try nested structure first (anchor.dx_code)
    if 'anchor' in triplet and isinstance(triplet['anchor'], dict):
        dx_code = triplet['anchor'].get('dx_code', '')
        if dx_code:
            return dx_code.upper()
    
    # Fallback to top-level dx_code
    if 'dx_code' in triplet:
        return triplet['dx_code'].upper()
    
    # Fallback to label
    if 'label' in triplet:
        return triplet['label'].upper()
    
    return 'UNKNOWN'


def group_triplets_by_dx_code(triplets: List[dict]) -> Dict[str, List[dict]]:
    """Group triplets by their DX code"""
    grouped = defaultdict(list)
    for triplet in triplets:
        dx_code = get_dx_code_from_triplet(triplet)
        grouped[dx_code].append(triplet)
    return dict(grouped)


def redistribute_triplets(
    train_file: str,
    val_file: str,
    test_file: str,
    output_dir: str,
    config: RedistributionConfig
) -> Dict[str, any]:
    """
    Redistribute triplets so each split has all DX codes.
    
    Args:
        train_file: Path to original train triplets
        val_file: Path to original val triplets
        test_file: Path to original test triplets
        output_dir: Directory to save redistributed triplets
        config: Redistribution configuration
        
    Returns:
        Statistics about the redistribution
    """
    random.seed(config.random_seed)
    
    logger.info("=" * 70)
    logger.info("TRIPLET REDISTRIBUTION")
    logger.info("=" * 70)
    logger.info(f"Train ratio: {config.train_ratio:.0%}")
    logger.info(f"Val ratio: {config.val_ratio:.0%}")
    logger.info(f"Test ratio: {config.test_ratio:.0%}")
    logger.info(f"Random seed: {config.random_seed}")
    logger.info("")
    
    # Step 1: Load all triplets
    logger.info("Loading triplet files...")
    train_triplets = load_triplets(train_file)
    val_triplets = load_triplets(val_file)
    test_triplets = load_triplets(test_file)
    
    logger.info(f"  Original train: {len(train_triplets):,} triplets")
    logger.info(f"  Original val: {len(val_triplets):,} triplets")
    logger.info(f"  Original test: {len(test_triplets):,} triplets")
    
    # Step 2: Pool all triplets
    all_triplets = train_triplets + val_triplets + test_triplets
    logger.info(f"  Total pooled: {len(all_triplets):,} triplets")
    logger.info("")
    
    # Step 3: Group by DX code
    logger.info("Grouping triplets by DX code...")
    grouped = group_triplets_by_dx_code(all_triplets)
    dx_codes = sorted(grouped.keys())
    logger.info(f"  Found {len(dx_codes):,} unique DX codes")
    
    # Check triplet counts per DX code
    counts = {dx: len(trips) for dx, trips in grouped.items()}
    min_count = min(counts.values())
    max_count = max(counts.values())
    avg_count = sum(counts.values()) / len(counts)
    logger.info(f"  Triplets per DX code: min={min_count}, max={max_count}, avg={avg_count:.1f}")
    logger.info("")
    
    # Step 4: Redistribute for each DX code
    logger.info("Redistributing triplets...")
    new_train = []
    new_val = []
    new_test = []
    
    redistribution_stats = {
        'dx_codes': {},
        'warnings': []
    }
    
    for dx_code in dx_codes:
        triplets = grouped[dx_code]
        n_total = len(triplets)
        
        # Shuffle to randomize selection
        random.shuffle(triplets)
        
        # Calculate split sizes
        n_train = int(round(n_total * config.train_ratio))
        n_val = int(round(n_total * config.val_ratio))
        n_test = n_total - n_train - n_val  # Remainder goes to test
        
        # Ensure at least 1 in each split if possible
        if n_total >= 3:
            n_train = max(1, n_train)
            n_val = max(1, n_val)
            n_test = max(1, n_test)
            
            # Adjust if we over-allocated
            while n_train + n_val + n_test > n_total:
                if n_train > n_val and n_train > n_test:
                    n_train -= 1
                elif n_val > n_test:
                    n_val -= 1
                else:
                    n_test -= 1
        
        # Split the triplets
        train_split = triplets[:n_train]
        val_split = triplets[n_train:n_train + n_val]
        test_split = triplets[n_train + n_val:n_train + n_val + n_test]
        
        new_train.extend(train_split)
        new_val.extend(val_split)
        new_test.extend(test_split)
        
        redistribution_stats['dx_codes'][dx_code] = {
            'total': n_total,
            'train': len(train_split),
            'val': len(val_split),
            'test': len(test_split)
        }
        
        # Warn if any split is empty
        if len(train_split) == 0:
            redistribution_stats['warnings'].append(f"{dx_code}: no triplets in train")
        if len(val_split) == 0:
            redistribution_stats['warnings'].append(f"{dx_code}: no triplets in val")
        if len(test_split) == 0:
            redistribution_stats['warnings'].append(f"{dx_code}: no triplets in test")
    
    # Shuffle final splits
    random.shuffle(new_train)
    random.shuffle(new_val)
    random.shuffle(new_test)
    
    logger.info(f"  New train: {len(new_train):,} triplets")
    logger.info(f"  New val: {len(new_val):,} triplets")
    logger.info(f"  New test: {len(new_test):,} triplets")
    logger.info("")
    
    # Step 5: Save redistributed triplets
    logger.info(f"Saving redistributed triplets to {output_dir}...")
    
    train_output = os.path.join(output_dir, "train_triplets.jsonl")
    val_output = os.path.join(output_dir, "val_triplets.jsonl")
    test_output = os.path.join(output_dir, "test_triplets.jsonl")
    
    save_triplets(new_train, train_output)
    save_triplets(new_val, val_output)
    save_triplets(new_test, test_output)
    
    logger.info(f"  Saved: {train_output}")
    logger.info(f"  Saved: {val_output}")
    logger.info(f"  Saved: {test_output}")
    logger.info("")
    
    # Save redistribution statistics
    stats_file = os.path.join(output_dir, "redistribution_stats.json")
    with open(stats_file, 'w') as f:
        json.dump({
            'config': {
                'train_ratio': config.train_ratio,
                'val_ratio': config.val_ratio,
                'test_ratio': config.test_ratio,
                'random_seed': config.random_seed
            },
            'original': {
                'train': len(train_triplets),
                'val': len(val_triplets),
                'test': len(test_triplets),
                'total': len(all_triplets)
            },
            'redistributed': {
                'train': len(new_train),
                'val': len(new_val),
                'test': len(new_test),
                'total': len(new_train) + len(new_val) + len(new_test)
            },
            'dx_codes': redistribution_stats['dx_codes'],
            'warnings': redistribution_stats['warnings']
        }, f, indent=2)
    logger.info(f"  Saved stats: {stats_file}")
    
    return {
        'train_file': train_output,
        'val_file': val_output,
        'test_file': test_output,
        'stats': redistribution_stats,
        'counts': {
            'train': len(new_train),
            'val': len(new_val),
            'test': len(new_test),
            'dx_codes': len(dx_codes)
        }
    }


def validate_redistributed_triplets(
    train_file: str,
    val_file: str,
    test_file: str
) -> Tuple[bool, Dict[str, any]]:
    """
    Validate that redistributed triplets have all DX codes in all splits.
    
    Returns:
        Tuple of (passed, validation_details)
    """
    logger.info("=" * 70)
    logger.info("VALIDATION")
    logger.info("=" * 70)
    
    # Load triplets
    train = load_triplets(train_file)
    val = load_triplets(val_file)
    test = load_triplets(test_file)
    
    # Get DX codes per split
    def get_dx_codes(triplets: List[dict]) -> set:
        return {get_dx_code_from_triplet(t) for t in triplets}
    
    train_codes = get_dx_codes(train)
    val_codes = get_dx_codes(val)
    test_codes = get_dx_codes(test)
    all_codes = train_codes | val_codes | test_codes
    
    logger.info(f"Total unique DX codes: {len(all_codes)}")
    logger.info(f"DX codes in train: {len(train_codes)}")
    logger.info(f"DX codes in val: {len(val_codes)}")
    logger.info(f"DX codes in test: {len(test_codes)}")
    logger.info("")
    
    # Check for missing codes
    missing_in_train = all_codes - train_codes
    missing_in_val = all_codes - val_codes
    missing_in_test = all_codes - test_codes
    
    validation_passed = True
    issues = []
    
    if missing_in_train:
        validation_passed = False
        issues.append(f"Missing {len(missing_in_train)} DX codes in train: {sorted(missing_in_train)[:10]}...")
        logger.error(f"❌ Missing {len(missing_in_train)} DX codes in TRAIN")
        for code in sorted(missing_in_train)[:5]:
            logger.error(f"   - {code}")
        if len(missing_in_train) > 5:
            logger.error(f"   ... and {len(missing_in_train) - 5} more")
    
    if missing_in_val:
        validation_passed = False
        issues.append(f"Missing {len(missing_in_val)} DX codes in val: {sorted(missing_in_val)[:10]}...")
        logger.error(f"❌ Missing {len(missing_in_val)} DX codes in VAL")
        for code in sorted(missing_in_val)[:5]:
            logger.error(f"   - {code}")
        if len(missing_in_val) > 5:
            logger.error(f"   ... and {len(missing_in_val) - 5} more")
    
    if missing_in_test:
        validation_passed = False
        issues.append(f"Missing {len(missing_in_test)} DX codes in test: {sorted(missing_in_test)[:10]}...")
        logger.error(f"❌ Missing {len(missing_in_test)} DX codes in TEST")
        for code in sorted(missing_in_test)[:5]:
            logger.error(f"   - {code}")
        if len(missing_in_test) > 5:
            logger.error(f"   ... and {len(missing_in_test) - 5} more")
    
    # Count triplets per DX code per split
    def count_per_dx(triplets: List[dict]) -> Dict[str, int]:
        counts = defaultdict(int)
        for t in triplets:
            dx = get_dx_code_from_triplet(t)
            counts[dx] += 1
        return dict(counts)
    
    train_counts = count_per_dx(train)
    val_counts = count_per_dx(val)
    test_counts = count_per_dx(test)
    
    logger.info("")
    logger.info("Triplet distribution per DX code:")
    logger.info("-" * 50)
    
    # Show summary statistics
    train_per_dx = list(train_counts.values())
    val_per_dx = list(val_counts.values())
    test_per_dx = list(test_counts.values())
    
    logger.info(f"Train - min: {min(train_per_dx)}, max: {max(train_per_dx)}, avg: {sum(train_per_dx)/len(train_per_dx):.1f}")
    logger.info(f"Val   - min: {min(val_per_dx)}, max: {max(val_per_dx)}, avg: {sum(val_per_dx)/len(val_per_dx):.1f}")
    logger.info(f"Test  - min: {min(test_per_dx)}, max: {max(test_per_dx)}, avg: {sum(test_per_dx)/len(test_per_dx):.1f}")
    
    # Show sample of distribution
    logger.info("")
    logger.info("Sample DX code distribution:")
    logger.info(f"{'DX Code':<15} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    logger.info("-" * 50)
    
    sample_codes = sorted(all_codes)[:10]
    for code in sample_codes:
        t = train_counts.get(code, 0)
        v = val_counts.get(code, 0)
        te = test_counts.get(code, 0)
        total = t + v + te
        logger.info(f"{code:<15} {t:>8} {v:>8} {te:>8} {total:>8}")
    
    if len(all_codes) > 10:
        logger.info(f"... and {len(all_codes) - 10} more DX codes")
    
    logger.info("")
    
    # Verify combination types distribution
    def count_combinations(triplets: List[dict]) -> Dict[str, int]:
        counts = defaultdict(int)
        for t in triplets:
            combo = t.get('combination_type', 'UNKNOWN')
            counts[combo] += 1
        return dict(counts)
    
    train_combos = count_combinations(train)
    val_combos = count_combinations(val)
    test_combos = count_combinations(test)
    
    all_combos = set(train_combos.keys()) | set(val_combos.keys()) | set(test_combos.keys())
    
    logger.info("Combination type distribution:")
    logger.info(f"{'Combo':<10} {'Train':>10} {'Val':>10} {'Test':>10}")
    logger.info("-" * 45)
    for combo in sorted(all_combos):
        t = train_combos.get(combo, 0)
        v = val_combos.get(combo, 0)
        te = test_combos.get(combo, 0)
        logger.info(f"{combo:<10} {t:>10,} {v:>10,} {te:>10,}")
    
    logger.info("")
    
    if validation_passed:
        logger.info("✅ VALIDATION PASSED!")
        logger.info(f"   All {len(all_codes)} DX codes present in all splits")
    else:
        logger.error("❌ VALIDATION FAILED!")
        for issue in issues:
            logger.error(f"   {issue}")
    
    return validation_passed, {
        'passed': validation_passed,
        'total_dx_codes': len(all_codes),
        'train_dx_codes': len(train_codes),
        'val_dx_codes': len(val_codes),
        'test_dx_codes': len(test_codes),
        'missing_in_train': list(missing_in_train),
        'missing_in_val': list(missing_in_val),
        'missing_in_test': list(missing_in_test),
        'issues': issues
    }


def main():
    parser = argparse.ArgumentParser(
        description='Redistribute triplets so each split has all DX codes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with default 70/15/15 split
  python redistribute_triplets.py \\
      --train input/train_triplets.jsonl \\
      --val input/val_triplets.jsonl \\
      --test input/test_triplets.jsonl \\
      --output-dir output/redistributed/

  # Custom split ratios
  python redistribute_triplets.py \\
      --train input/train_triplets.jsonl \\
      --val input/val_triplets.jsonl \\
      --test input/test_triplets.jsonl \\
      --output-dir output/redistributed/ \\
      --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1
"""
    )
    
    parser.add_argument('--train', required=True,
                        help='Path to original train triplets JSONL')
    parser.add_argument('--val', required=True,
                        help='Path to original val triplets JSONL')
    parser.add_argument('--test', required=True,
                        help='Path to original test triplets JSONL')
    parser.add_argument('--output-dir', required=True,
                        help='Directory to save redistributed triplets')
    parser.add_argument('--train-ratio', type=float, default=0.70,
                        help='Ratio of triplets per DX code for train (default: 0.70)')
    parser.add_argument('--val-ratio', type=float, default=0.15,
                        help='Ratio of triplets per DX code for val (default: 0.15)')
    parser.add_argument('--test-ratio', type=float, default=0.15,
                        help='Ratio of triplets per DX code for test (default: 0.15)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--validate-only', action='store_true',
                        help='Only validate existing redistributed files')
    
    args = parser.parse_args()
    
    # Validate ratios
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 0.001:
        logger.error(f"Ratios must sum to 1.0, got {total_ratio}")
        sys.exit(1)
    
    # Check input files exist
    for filepath, name in [(args.train, 'train'), (args.val, 'val'), (args.test, 'test')]:
        if not os.path.exists(filepath):
            logger.error(f"{name.capitalize()} file not found: {filepath}")
            sys.exit(1)
    
    if args.validate_only:
        # Just validate existing redistributed files
        train_output = os.path.join(args.output_dir, "train_triplets.jsonl")
        val_output = os.path.join(args.output_dir, "val_triplets.jsonl")
        test_output = os.path.join(args.output_dir, "test_triplets.jsonl")
        
        for filepath, name in [(train_output, 'train'), (val_output, 'val'), (test_output, 'test')]:
            if not os.path.exists(filepath):
                logger.error(f"Redistributed {name} file not found: {filepath}")
                sys.exit(1)
        
        passed, _ = validate_redistributed_triplets(train_output, val_output, test_output)
        sys.exit(0 if passed else 1)
    
    # Create configuration
    config = RedistributionConfig(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed
    )
    
    # Run redistribution
    result = redistribute_triplets(
        train_file=args.train,
        val_file=args.val,
        test_file=args.test,
        output_dir=args.output_dir,
        config=config
    )
    
    # Validate the redistributed triplets
    passed, validation_result = validate_redistributed_triplets(
        result['train_file'],
        result['val_file'],
        result['test_file']
    )
    
    # Final summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    logger.info(f"Total DX codes: {result['counts']['dx_codes']}")
    logger.info(f"Train triplets: {result['counts']['train']:,} ({config.train_ratio:.0%})")
    logger.info(f"Val triplets: {result['counts']['val']:,} ({config.val_ratio:.0%})")
    logger.info(f"Test triplets: {result['counts']['test']:,} ({config.test_ratio:.0%})")
    logger.info("")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("")
    
    if passed:
        logger.info("✅ Redistribution completed successfully!")
        logger.info("")
        logger.info("Next steps:")
        logger.info(f"  python train_embedding_model.py \\")
        logger.info(f"      --train-file {result['train_file']} \\")
        logger.info(f"      --val-file {result['val_file']} \\")
        logger.info(f"      --debug")
    else:
        logger.error("❌ Redistribution completed but validation failed!")
        logger.error("   Please check the warnings above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
