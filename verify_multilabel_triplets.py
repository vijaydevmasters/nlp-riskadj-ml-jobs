"""
Verify that multi-label sibling exclusion is implemented in triplet datasets.

This script checks:
1. Identifies multi-label evidence (same text with multiple dx_codes)
2. Verifies that sibling codes are NOT used as negatives in triplets
3. Reports statistics for all curriculum jsonl files
"""

import json
from collections import defaultdict
from pathlib import Path


def load_triplets(filepath):
    """Load triplets from jsonl file"""
    triplets = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                triplets.append(json.loads(line))
    return triplets


def analyze_multilabel_compliance(triplets):
    """
    Check if multi-label sibling exclusion is properly implemented.
    
    Returns:
        dict with analysis results
    """
    # Build evidence_dx_index from triplets
    evidence_dx_index = defaultdict(lambda: defaultdict(list))
    
    for triplet in triplets:
        anchor = triplet['anchor']
        positive = triplet['positive']
        
        # Add anchor to index
        anchor_eid = anchor.get('evidence_id')
        anchor_code = anchor.get('dx_code')
        
        if anchor_eid and anchor_code:
            evidence_dx_index[anchor_eid][anchor_code].append(anchor)
        
        # Add positive to index (CRITICAL - was missing!)
        pos_eid = positive.get('evidence_id')
        pos_code = positive.get('dx_code')
        
        if pos_eid and pos_code:
            evidence_dx_index[pos_eid][pos_code].append(positive)
    
    # Identify multi-label evidence
    multilabel_evidence = {}
    for eid, dx_dict in evidence_dx_index.items():
        if len(dx_dict) >= 2:
            multilabel_evidence[eid] = set(dx_dict.keys())
    
    # Check for violations (sibling codes used as negatives)
    violations = []
    total_multilabel_triplets = 0
    
    for triplet in triplets:
        anchor = triplet['anchor']
        negative = triplet['negative']
        
        anchor_eid = anchor.get('evidence_id')
        anchor_code = anchor.get('dx_code')
        neg_code = negative.get('dx_code')
        
        # Check if anchor is from multi-label evidence
        if anchor_eid in multilabel_evidence:
            total_multilabel_triplets += 1
            
            # Get sibling codes for this evidence
            sibling_codes = multilabel_evidence[anchor_eid]
            
            # Check if negative is a sibling code
            if neg_code in sibling_codes and neg_code != anchor_code:
                violations.append({
                    'evidence_id': anchor_eid,
                    'anchor_code': anchor_code,
                    'negative_code': neg_code,
                    'anchor_text': anchor.get('text', '')[:100],
                    'negative_text': negative.get('text', '')[:100],
                    'sibling_codes': list(sibling_codes)
                })
    
    return {
        'total_triplets': len(triplets),
        'total_evidence': len(evidence_dx_index),
        'multilabel_evidence_count': len(multilabel_evidence),
        'multilabel_triplets': total_multilabel_triplets,
        'violations': violations,
        'violation_count': len(violations),
        'multilabel_evidence_details': {
            eid: list(codes) for eid, codes in list(multilabel_evidence.items())[:5]  # Sample
        }
    }


def main():
    """Check all curriculum jsonl files"""
    
    triplet_files = [
        'dataset/triplets/curriculum/progressive.jsonl',
        'dataset/triplets/train_triplets.jsonl',
        'dataset/triplets/val_triplets.jsonl',
        'dataset/triplets/test_triplets.jsonl',
    ]
    
    print("="*80)
    print("MULTI-LABEL SIBLING EXCLUSION VERIFICATION")
    print("="*80)
    
    for filepath in triplet_files:
        path = Path(filepath)
        
        if not path.exists():
            print(f"\n⚠️  File not found: {filepath}")
            continue
        
        print(f"\n{'='*80}")
        print(f"📄 Analyzing: {path.name}")
        print(f"{'='*80}")
        
        triplets = load_triplets(filepath)
        results = analyze_multilabel_compliance(triplets)
        
        print(f"Total triplets: {results['total_triplets']:,}")
        print(f"Total evidence instances: {results['total_evidence']:,}")
        print(f"Multi-label evidence: {results['multilabel_evidence_count']:,} instances")
        print(f"Triplets with multi-label anchors: {results['multilabel_triplets']:,}")
        
        # Show sample multi-label evidence
        if results['multilabel_evidence_details']:
            print(f"\nSample multi-label evidence (first 5):")
            for eid, codes in list(results['multilabel_evidence_details'].items())[:3]:
                print(f"  {eid}: {codes}")
        
        # Check for violations
        print(f"\n{'='*40}")
        if results['violation_count'] == 0:
            print("✅ NO VIOLATIONS FOUND!")
            print("All multi-label siblings are properly excluded from negatives.")
        else:
            print(f"❌ VIOLATIONS FOUND: {results['violation_count']}")
            print("\nFirst 3 violations:")
            for v in results['violations'][:3]:
                print(f"\nEvidence ID: {v['evidence_id']}")
                print(f"  Sibling codes: {v['sibling_codes']}")
                print(f"  Anchor code: {v['anchor_code']}")
                print(f"  Negative code (SHOULD NOT BE SIBLING): {v['negative_code']} ❌")
                print(f"  Anchor text: {v['anchor_text']}...")
                print(f"  Negative text: {v['negative_text']}...")
    
    print(f"\n{'='*80}")
    print("VERIFICATION COMPLETE")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
