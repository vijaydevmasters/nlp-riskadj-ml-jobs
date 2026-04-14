"""
Window Triplet Dataset Writer with Curriculum Support

Writes triplet datasets organized for curriculum learning.
"""

import json
import logging
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from window_triplet_generator import WindowTripletExample, WindowTripletGenerator, TripletIndexBuilder
from filtration_tracker import FiltrationTracker


class WindowTripletWriter:
    """Writer for window triplet datasets with curriculum organization"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def write_triplet_splits(self, triplets: List[WindowTripletExample],
                            output_dir: str, train_ratio: float = 0.7,
                            val_ratio: float = 0.15) -> Dict:
        """Write train/val/test splits - CHART-BASED SPLITTING"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Group triplets by anchor chart_id
        chart_triplets = defaultdict(list)
        for triplet in triplets:
            anchor_chart = triplet.anchor_chart_id
            chart_triplets[anchor_chart].append(triplet)
        
        # Split CHARTS (not triplets) 70/15/15
        all_charts = list(chart_triplets.keys())
        random.seed(42)
        random.shuffle(all_charts)
        
        total_charts = len(all_charts)
        train_chart_count = int(train_ratio * total_charts)
        val_chart_count = int(val_ratio * total_charts)
        
        train_charts = all_charts[:train_chart_count]
        val_charts = all_charts[train_chart_count:train_chart_count + val_chart_count]
        test_charts = all_charts[train_chart_count + val_chart_count:]
        
        # **SAVE CHART SPLITS TO FILE**
        chart_splits_file = os.path.join(output_dir, 'chart_splits.json')
        with open(chart_splits_file, 'w') as f:
            json.dump({
                'train_charts': train_charts,
                'val_charts': val_charts,
                'test_charts': test_charts
            }, f, indent=2)
        
        print(f"\nChart splits saved to: {chart_splits_file}")
        print(f"  Train charts: {len(train_charts):,}")
        print(f"  Val charts: {len(val_charts):,}")
        print(f"  Test charts: {len(test_charts):,}")
        
        # Collect triplets for each split
        train_triplets = []
        for chart_id in train_charts:
            train_triplets.extend(chart_triplets[chart_id])
        
        val_triplets = []
        for chart_id in val_charts:
            val_triplets.extend(chart_triplets[chart_id])
        
        test_triplets = []
        for chart_id in test_charts:
            test_triplets.extend(chart_triplets[chart_id])
        
        # Shuffle triplets WITHIN each split
        random.shuffle(train_triplets)
        random.shuffle(val_triplets)
        random.shuffle(test_triplets)
        
        total_triplets = len(train_triplets) + len(val_triplets) + len(test_triplets)
        
        # Write splits
        print(f"\nWriting splits to {output_dir}")
        self._write_triplets_to_file(train_triplets, f"{output_dir}/train_triplets.jsonl")
        self._write_triplets_to_file(val_triplets, f"{output_dir}/val_triplets.jsonl")
        self._write_triplets_to_file(test_triplets, f"{output_dir}/test_triplets.jsonl")
        
        print(f"  Train: {len(train_triplets):,} triplets ({len(train_triplets)/total_triplets*100:.1f}%)")
        print(f"  Val: {len(val_triplets):,} triplets ({len(val_triplets)/total_triplets*100:.1f}%)")
        print(f"  Test: {len(test_triplets):,} triplets ({len(test_triplets)/total_triplets*100:.1f}%)")
        
        # Write curriculum files
        curriculum_stats = self._write_curriculum_stages(train_triplets, output_dir)
        
        # Calculate statistics
        return {
            'train': self._calculate_split_stats(train_triplets),
            'val': self._calculate_split_stats(val_triplets),
            'test': self._calculate_split_stats(test_triplets),
            'curriculum': curriculum_stats,
            'total': total_triplets,
            'chart_splits': {
                'train_charts': len(train_charts),
                'val_charts': len(val_charts),
                'test_charts': len(test_charts)
            }
        }
    
    def _write_curriculum_stages(self, train_triplets: List[WindowTripletExample],
                                output_dir: str) -> Dict:
        """Write essential curriculum stage files"""
        
        curriculum_dir = os.path.join(output_dir, 'curriculum')
        os.makedirs(curriculum_dir, exist_ok=True)
        
        stats = {}
        
        # Define curriculum stages
        stages = [
            {
                'name': 'stage1_easy',
                'filter': lambda t: t.combination_type == 'W-D-D' and t.triplet_difficulty == 'easy',
                'description': 'Easiest: W-D-D with easy negatives'
            },
            {
                'name': 'stage2_canonical',
                'filter': lambda t: t.combination_type in ['W-D-D', 'W-D-W'],
                'description': 'Canonical: Description-based combinations'
            },
            {
                'name': 'stage3_mixed',
                'filter': lambda t: t.combination_type != 'W-W-W',
                'description': 'Mixed: All except pure window-window-window'
            },
            {
                'name': 'stage4_all',
                'filter': lambda t: True,
                'description': 'All: Complete dataset'
            }
        ]
        
        self.logger.info("\nWriting curriculum stages:")
        for stage in stages:
            stage_triplets = [t for t in train_triplets if stage['filter'](t)]
            if stage_triplets:
                filename = f"{curriculum_dir}/{stage['name']}.jsonl"
                self._write_triplets_to_file(stage_triplets, filename)
                stats[stage['name']] = len(stage_triplets)
                self.logger.info(f"  {stage['name']}: {len(stage_triplets):,} triplets")
        
        # Write progressive file (ordered by difficulty)
        self._write_progressive_curriculum(train_triplets, curriculum_dir)
        stats['progressive'] = len(train_triplets)
        
        return stats
    
    def _write_progressive_curriculum(self, train_triplets: List[WindowTripletExample],
                                     curriculum_dir: str):
        """Write triplets ordered by difficulty"""
        
        # Define sort order
        combo_order = {'W-D-D': 0, 'W-D-W': 1, 'W-W-D': 2, 'W-W-W': 3}
        diff_order = {'easy': 0, 'medium': 1, 'hard': 2}
        
        # Sort triplets
        sorted_triplets = sorted(
            train_triplets,
            key=lambda t: (
                diff_order.get(t.triplet_difficulty, 1),
                combo_order.get(t.combination_type, 2)
            )
        )
        
        filename = f"{curriculum_dir}/progressive.jsonl"
        self._write_triplets_to_file(sorted_triplets, filename)
        self.logger.info(f"  progressive: {len(sorted_triplets):,} triplets (ordered)")
    
    def _write_triplets_to_file(self, triplets: List[WindowTripletExample], filepath: str):
        """Write triplets to JSONL file"""
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            for triplet in triplets:
                record = {
                    'anchor': {
                        'text': triplet.anchor_text,
                        'dx_code': triplet.anchor_dx_code,
                        'evidence_id': triplet.anchor_evidence_id,
                        'chart_id': triplet.anchor_chart_id
                    },
                    'positive': {
                        'text': triplet.positive_text,
                        'dx_code': triplet.positive_dx_code,
                        'evidence_id': triplet.positive_evidence_id,
                        'chart_id': triplet.positive_chart_id
                    },
                    'negative': {
                        'text': triplet.negative_text,
                        'dx_code': triplet.negative_dx_code,
                        'evidence_id': triplet.negative_evidence_id,
                        'chart_id': triplet.negative_chart_id
                    },
                    'combination_type': triplet.combination_type,
                    'difficulty': triplet.triplet_difficulty
                }
                f.write(json.dumps(record) + '\n')
    
    def _calculate_split_stats(self, triplets: List[WindowTripletExample]) -> Dict:
        """Calculate statistics for a split"""
        
        if not triplets:
            return {'count': 0}
        
        combination_counts = defaultdict(int)
        difficulty_counts = defaultdict(int)
        unique_dx_codes = set()
        unique_evidence_ids = set()
        
        for triplet in triplets:
            combination_counts[triplet.combination_type] += 1
            difficulty_counts[triplet.triplet_difficulty] += 1
            unique_dx_codes.add(triplet.anchor_dx_code)
            unique_dx_codes.add(triplet.negative_dx_code)
            unique_evidence_ids.add(triplet.anchor_evidence_id)
        
        return {
            'count': len(triplets),
            'combinations': dict(combination_counts),
            'difficulties': dict(difficulty_counts),
            'unique_dx_codes': len(unique_dx_codes),
            'unique_evidence_ids': len(unique_evidence_ids)
        }


class WindowTripletDatasetService:
    """Main service for window triplet dataset generation"""
    
    def __init__(self, max_triplets_per_evidence: int = 50,
                 max_triplets_per_code: int = 500,
                 negatives_per_pair: int = 3,
                 tracker: Optional[FiltrationTracker] = None):
        # Store parameters for later generator initialization
        self.max_triplets_per_evidence = max_triplets_per_evidence
        self.max_triplets_per_code = max_triplets_per_code
        self.negatives_per_pair = negatives_per_pair
        self.tracker = tracker
        self.writer = WindowTripletWriter()
        self.logger = logging.getLogger(__name__)
    
    def generate_window_dataset(self, evidence_windows_file: str, output_dir: str,
                               train_ratio: float = 0.7, val_ratio: float = 0.15) -> Dict:
        """Generate window triplet dataset from evidence windows"""
        
        self.logger.info("=== Window Triplet Dataset Generation ===")
        
        # Build indices using TripletIndexBuilder now in window_triplet_generator
        index_builder = TripletIndexBuilder()
        
        # Pass tracker to index builder for window filtration tracking
        dx_code_index, _, _, code_family_index, evidence_dx_index, multilabel_evidence = \
            index_builder.build_comprehensive_index(evidence_windows_file, tracker=self.tracker)
        
        if not evidence_dx_index:
            self.logger.warning("No evidence windows found")
            return {}
        
        # Initialize generator with multi-label info and tracker
        generator = WindowTripletGenerator(
            max_triplets_per_evidence=self.max_triplets_per_evidence,
            max_triplets_per_code=self.max_triplets_per_code,
            negatives_per_pair=self.negatives_per_pair,
            evidence_dx_index=evidence_dx_index,
            multilabel_evidence=multilabel_evidence,
            tracker=self.tracker
        )
        
        # Generate triplets
        triplets = generator.generate_window_triplets(
            dx_code_index, code_family_index, evidence_dx_index, multilabel_evidence
        )
        
        if not triplets:
            self.logger.warning("No triplets generated")
            return {}
        
        # Write splits
        split_stats = self.writer.write_triplet_splits(
            triplets, output_dir, train_ratio, val_ratio
        )
        
        return {
            'splits': split_stats,
            'generation': {
                'total_triplets': generator.stats.total_triplets,
                'unique_dx_codes': generator.stats.unique_dx_codes,
                'unique_evidence_ids': generator.stats.unique_evidence_ids,
                'combinations': dict(generator.stats.combination_counts),
                'difficulties': dict(generator.stats.difficulty_counts)
            }
        }


def main():
    """Test the window triplet writer independently"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate window triplets from evidence windows')
    parser.add_argument('--input', '-i', required=True, help='Input evidence windows file')
    parser.add_argument('--output', '-o', required=True, help='Output directory for triplets')
    parser.add_argument('--max-per-evidence', type=int, default=50, 
                       help='Maximum triplets per evidence')
    parser.add_argument('--max-per-code', type=int, default=500,
                       help='Maximum triplets per dx code')
    parser.add_argument('--negatives', type=int, default=3,
                       help='Number of negatives per positive pair')
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    # Create service and generate dataset
    service = WindowTripletDatasetService(
        max_triplets_per_evidence=args.max_per_evidence,
        max_triplets_per_code=args.max_per_code,
        negatives_per_pair=args.negatives
    )
    
    stats = service.generate_window_dataset(
        args.input,
        args.output,
        train_ratio=0.7,
        val_ratio=0.15
    )
    
    if stats:
        print(f"\n✅ Window triplet generation complete!")
        print(f"Output directory: {args.output}")
    else:
        print("\n❌ Failed to generate triplets")


if __name__ == "__main__":
    main()
