"""
Analyze Triplet Dataset - DX Code Distribution

Shows:
1. Total unique DX codes
2. For each DX code: how many triplets contain it (as anchor OR positive)
"""

import json
import argparse
from collections import Counter, defaultdict
from pathlib import Path


def load_triplets(triplet_file: str) -> list:
    """Load triplets from JSONL file"""
    triplets = []
    with open(triplet_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                triplets.append(json.loads(line))
    return triplets


def analyze_dx_codes(triplets: list) -> dict:
    """
    Analyze DX code distribution.
    A triplet is counted for a DX code if it appears as anchor OR positive.
    """
    
    # Track triplets per DX code (anchor or positive)
    dx_code_triplet_count = Counter()
    
    # Also track separately for detailed analysis
    anchor_only = Counter()
    positive_only = Counter()
    both_roles = Counter()
    
    # Debug: print first triplet keys
    if triplets:
        print(f"\n   [DEBUG] Sample triplet keys: {list(triplets[0].keys())}")
    
    for triplet in triplets:
        # Try multiple field names for anchor DX code
        anchor_dx = (triplet.get('anchor_dx_code') or 
                     triplet.get('dx_code') or 
                     triplet.get('anchor', {}).get('dx_code') if isinstance(triplet.get('anchor'), dict) else None or
                     '')
        if anchor_dx:
            anchor_dx = anchor_dx.upper()
        
        # Try multiple field names for positive DX code  
        positive_dx = (triplet.get('positive_dx_code') or
                       triplet.get('positive', {}).get('dx_code') if isinstance(triplet.get('positive'), dict) else None or
                       '')
        if positive_dx:
            positive_dx = positive_dx.upper()
        
        # Count this triplet for anchor DX code
        if anchor_dx:
            dx_code_triplet_count[anchor_dx] += 1
            anchor_only[anchor_dx] += 1
        
        # Count this triplet for positive DX code (if different from anchor)
        if positive_dx and positive_dx != anchor_dx:
            dx_code_triplet_count[positive_dx] += 1
            positive_only[positive_dx] += 1
        elif positive_dx and positive_dx == anchor_dx:
            both_roles[anchor_dx] += 1
    
    return {
        'dx_code_triplet_count': dx_code_triplet_count,
        'anchor_only': anchor_only,
        'positive_only': positive_only,
        'both_roles': both_roles
    }


def print_dx_code_table(analysis: dict, triplets: list, show_all: bool = False):
    """Print table of all DX codes with triplet counts"""
    
    dx_counts = analysis['dx_code_triplet_count']
    anchor_counts = analysis['anchor_only']
    
    print(f"\n{'='*80}")
    print(f"DX CODE TRIPLET COUNTS (Anchor OR Positive)")
    print(f"{'='*80}")
    
    print(f"\n{'DX Code':<15} {'Total Triplets':>15} {'As Anchor':>12} {'As Positive':>12}")
    print(f"{'-'*15} {'-'*15} {'-'*12} {'-'*12}")
    
    # Sort by total count descending
    sorted_codes = sorted(dx_counts.items(), key=lambda x: x[1], reverse=True)
    
    if not show_all and len(sorted_codes) > 100:
        # Show top 50 and bottom 50
        print(f"\n--- TOP 50 DX CODES ---")
        for dx_code, total in sorted_codes[:50]:
            as_anchor = anchor_counts.get(dx_code, 0)
            as_positive = total - as_anchor
            print(f"{dx_code:<15} {total:>15,} {as_anchor:>12,} {as_positive:>12,}")
        
        print(f"\n... ({len(sorted_codes) - 100} DX codes omitted) ...")
        
        print(f"\n--- BOTTOM 50 DX CODES ---")
        for dx_code, total in sorted_codes[-50:]:
            as_anchor = anchor_counts.get(dx_code, 0)
            as_positive = total - as_anchor
            print(f"{dx_code:<15} {total:>15,} {as_anchor:>12,} {as_positive:>12,}")
    else:
        for dx_code, total in sorted_codes:
            as_anchor = anchor_counts.get(dx_code, 0)
            as_positive = total - as_anchor
            print(f"{dx_code:<15} {total:>15,} {as_anchor:>12,} {as_positive:>12,}")


def print_summary(triplets: list, analysis: dict):
    """Print analysis summary"""
    
    dx_counts = analysis['dx_code_triplet_count']
    
    print(f"\n{'='*80}")
    print(f"TRIPLET DATASET SUMMARY")
    print(f"{'='*80}")
    
    print(f"\n📊 BASIC STATS:")
    print(f"   Total triplets: {len(triplets):,}")
    print(f"   Total unique DX codes: {len(dx_counts):,}")
    
    # Distribution stats
    counts = list(dx_counts.values())
    if counts:
        print(f"\n📈 DISTRIBUTION STATS:")
        print(f"   Mean triplets/code: {sum(counts)/len(counts):.1f}")
        sorted_counts = sorted(counts)
        median = sorted_counts[len(sorted_counts)//2]
        print(f"   Median triplets/code: {median}")
        print(f"   Min triplets/code: {min(counts)}")
        print(f"   Max triplets/code: {max(counts)}")
        print(f"   Codes with 1 triplet: {sum(1 for c in counts if c == 1)}")
        print(f"   Codes with <10 triplets: {sum(1 for c in counts if c < 10)}")
        print(f"   Codes with <50 triplets: {sum(1 for c in counts if c < 50)}")
        print(f"   Codes with 50-100 triplets: {sum(1 for c in counts if 50 <= c <= 100)}")
        print(f"   Codes with 100-500 triplets: {sum(1 for c in counts if 100 < c <= 500)}")
        print(f"   Codes with >500 triplets: {sum(1 for c in counts if c > 500)}")
    
    # Combination types
    combo_counts = Counter(t.get('combination_type', 'unknown') for t in triplets)
    print(f"\n📦 COMBINATION TYPE DISTRIBUTION:")
    for combo, count in combo_counts.most_common():
        pct = 100 * count / len(triplets)
        print(f"   {combo}: {count:,} ({pct:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description='Analyze triplet dataset DX codes')
    parser.add_argument('--input', type=str, default='output/train_triplets.jsonl',
                       help='Path to triplets JSONL file')
    parser.add_argument('--show-all', action='store_true',
                       help='Show all DX codes (default: top 50 and bottom 50)')
    
    args = parser.parse_args()
    
    # Check if file exists
    if not Path(args.input).exists():
        print(f"❌ File not found: {args.input}")
        return
    
    # Load triplets
    print(f"Loading triplets from: {args.input}")
    triplets = load_triplets(args.input)
    print(f"Loaded {len(triplets):,} triplets")
    
    # Analyze
    print("\nAnalyzing DX code distribution...")
    analysis = analyze_dx_codes(triplets)
    
    # Print summary
    print_summary(triplets, analysis)
    
    # Print full table
    print_dx_code_table(analysis, triplets, args.show_all)
    
    print(f"\n✓ Analysis complete!")


if __name__ == '__main__':
    main()
