"""
Parallel Window Generation Services

Service-oriented architecture for generating evidence windows and triplets only.

UPDATED: Now uses ChartAwareTripletGenerator for:
- NO data leakage (charts split FIRST, triplets generated per split)
- Minimum budget enforcement (50 triplets per DX code or ERROR)
- Boost mechanism (resample negatives if standard generation insufficient)
"""

import json
import logging
import os
from typing import Dict, List

from config import CONFIG
from window_batch_manager import WindowBatchManager
from chart_aware_triplet_generator import ChartAwareTripletGenerator, ChartAwareTripletConfig
from window_statistics import WindowStatistics
from filtration_tracker import FiltrationTracker


class WindowGenerationConfig:
    """Configuration for evidence window generation"""
    
    def __init__(self, output_dir: str = None, max_workers: int = None):
        self.output_dir = output_dir or CONFIG.OUTPUT_DIR
        self.max_workers = max_workers or CONFIG.MAX_WORKERS or min(12, os.cpu_count())
        self.window_size = CONFIG.EVIDENCE_WINDOW_SIZE
        self.create_multiple_windows = CONFIG.CREATE_MULTIPLE_WINDOWS
        self.window_positions = CONFIG.WINDOW_POSITIONS
        self.logger = logging.getLogger(__name__)
    
    def create_output_directory(self):
        """Create output directory if it doesn't exist"""
        os.makedirs(self.output_dir, exist_ok=True)


class WindowGenerationReporter:
    """Reports window generation progress"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def print_generation_start(self, chart_count: int, max_workers: int, 
                              window_size: int, create_multiple: bool):
        """Print window generation start information"""
        self.logger.info("Starting parallel evidence window generation...")
        self.logger.info(f"   Charts: {chart_count:,}")
        self.logger.info(f"   Max workers: {max_workers}")
        self.logger.info(f"   Algorithm: Fuzzy text-based matching")
        self.logger.info(f"   Window size: {window_size} words")
        self.logger.info(f"   Multiple windows: {create_multiple}")
        self.logger.info("")
    
    def print_batch_preparation_results(self, prep_stats: Dict):
        """Print batch preparation results"""
        self.logger.info(f"   Created {prep_stats['batches_created']} batches")
        self.logger.info(f"   Charts with evidence: {prep_stats['charts_with_evidence']:,}")
        self.logger.info(f"   Average batch size: {prep_stats['avg_batch_size']:.1f}")
    
    def print_window_generation_results(self, window_stats: Dict):
        """Print window generation results"""
        window_count = window_stats.get('total_windows', 0)
        self.logger.info(f"   Collected {window_count:,} evidence windows")
        
        window_types = window_stats.get('window_types', {})
        if window_types:
            self.logger.info(f"   Window distribution:")
            for wtype, count in window_types.items():
                self.logger.info(f"      - {wtype}: {count:,}")
    
    def print_triplet_generation_results(self, triplet_stats: Dict):
        """Print triplet generation results"""
        splits = triplet_stats.get('splits', {})
        gen_stats = triplet_stats.get('generation', {})
        
        self.logger.info(f"   Generated {gen_stats.get('total_triplets', 0):,} triplet pairs")
        self.logger.info(f"   Train: {splits.get('train', {}).get('count', 0):,} triplets")
        self.logger.info(f"   Val: {splits.get('val', {}).get('count', 0):,} triplets")
        self.logger.info(f"   Test: {splits.get('test', {}).get('count', 0):,} triplets")
        
        if 'combinations' in gen_stats:
            self.logger.info(f"   Combinations:")
            for combo, count in gen_stats['combinations'].items():
                self.logger.info(f"      - {combo}: {count:,}")


class ParallelWindowOrchestrator:
    """Orchestrates the complete evidence window and triplet generation process"""
    
    def __init__(self, output_dir: str = None, max_workers: int = None,
                 min_triplets_per_code: int = 50, max_triplets_per_code: int = 500):
        self.config = WindowGenerationConfig(output_dir, max_workers)
        self.batch_manager = WindowBatchManager()
        self.reporter = WindowGenerationReporter()
        self.statistics = WindowStatistics()
        
        # Initialize filtration tracker
        self.tracker = FiltrationTracker()
        
        # Store triplet config
        self.min_triplets_per_code = min_triplets_per_code
        self.max_triplets_per_code = max_triplets_per_code
        
        self.logger = logging.getLogger(__name__)
    
    def generate_triplet_dataset(self, chart_ids: List[str], evidence_loader, 
                                gcs_loader) -> Dict:
        """
        Orchestrate the complete triplet dataset generation process.
        
        UPDATED: Now uses ChartAwareTripletGenerator for:
        - NO data leakage (charts split FIRST, then triplets per split)
        - Minimum budget enforcement (error if < min_triplets_per_code)
        - Boost mechanism (resample negatives if needed)
        """
        
        output_dir = self.config.output_dir
        self.config.create_output_directory()
        
        # Set tracker config
        self.tracker.set_config({
            'min_triplets_per_code': self.min_triplets_per_code,
            'max_triplets_per_code': self.max_triplets_per_code,
            'negatives_per_pair': CONFIG.NEGATIVES_PER_PAIR,
            'window_size': self.config.window_size,
            'create_multiple_windows': self.config.create_multiple_windows,
        })
        
        # Step 1: Report start
        self.reporter.print_generation_start(
            len(chart_ids), 
            self.config.max_workers,
            self.config.window_size,
            self.config.create_multiple_windows
        )
        
        # Count evidence items for tracker
        total_evidence_items = 0
        charts_with_evidence = 0
        for chart_id in chart_ids:
            evidence_list = evidence_loader.get_evidence_for_chart(chart_id)
            if evidence_list:
                charts_with_evidence += 1
                total_evidence_items += len(evidence_list)
        
        self.tracker.set_input_stats(
            charts_requested=len(chart_ids),
            charts_with_evidence=charts_with_evidence,
            evidence_items=total_evidence_items
        )
        
        # Step 2: Generate evidence windows
        self.logger.info("1. Generating evidence windows in parallel...")
        windows_result = self.batch_manager.generate_evidence_windows(
            chart_ids=chart_ids,
            evidence_loader=evidence_loader,
            gcs_loader=gcs_loader,
            output_dir=output_dir,
            max_workers=self.config.max_workers
        )
        
        # windows_result is now a dict; pull out the file path and no-match list
        evidence_windows_file = windows_result.get('evidence_windows_file')
        no_fuzzy_match_charts = windows_result.get('no_fuzzy_match_charts', [])
        
        if not evidence_windows_file or not os.path.exists(evidence_windows_file):
            self.logger.error("Failed to generate evidence windows")
            return {'error': 'Evidence window generation failed'}
        
        # Get window statistics
        window_stats = self.statistics.analyze_evidence_windows(evidence_windows_file)
        self.reporter.print_window_generation_results(window_stats)
        
        # Step 3: Generate triplets using CHART-AWARE generator
        self.logger.info("\n2. Generating CHART-AWARE triplet dataset...")
        self.logger.info(f"   Min triplets per code: {self.min_triplets_per_code}")
        self.logger.info(f"   Max triplets per code: {self.max_triplets_per_code}")
        self.logger.info("   ✓ Charts will be split FIRST (no data leakage)")
        self.logger.info("   ✓ Minimum budget enforced (error if not reached)")
        
        triplet_output_dir = os.path.join(output_dir, 'triplets')
        
        # Create chart-aware triplet config
        triplet_config = ChartAwareTripletConfig(
            min_triplets_per_code=self.min_triplets_per_code,
            max_triplets_per_code=self.max_triplets_per_code,
            negatives_per_pair=CONFIG.NEGATIVES_PER_PAIR,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15
        )
        
        # Generate using chart-aware generator
        triplet_generator = ChartAwareTripletGenerator(triplet_config)
        
        try:
            triplet_stats = triplet_generator.generate_dataset(
                evidence_windows_file=evidence_windows_file,
                output_dir=triplet_output_dir
            )
        except ValueError as e:
            self.logger.error(f"Triplet generation failed: {e}")
            return {'error': str(e)}
        
        # Convert stats format for reporter
        if triplet_stats:
            # Build stats in expected format
            formatted_stats = {
                'splits': {
                    'train': {'count': triplet_stats.get('train', {}).get('total_triplets', 0)},
                    'val': {'count': triplet_stats.get('val', {}).get('total_triplets', 0)},
                    'test': {'count': triplet_stats.get('test', {}).get('total_triplets', 0)}
                },
                'generation': {
                    'total_triplets': sum(
                        s.get('total_triplets', 0) for s in triplet_stats.values()
                    ),
                    'combinations': dict(
                        triplet_stats.get('train', {}).get('combination_counts', {})
                    )
                }
            }
            self.reporter.print_triplet_generation_results(formatted_stats)
        
        # Step 4: Compile final statistics
        final_stats = self._compile_final_stats(window_stats, triplet_stats)
        # Attach the no-fuzzy-match list so callers can write it to CSV
        final_stats['no_fuzzy_match_charts'] = no_fuzzy_match_charts
        self._save_generation_stats(final_stats, output_dir)
        
        # Step 5: Skip old filtration report (not compatible with chart-aware generator)
        # The chart-aware generator prints its own comprehensive stats
        self.logger.info("\n✅ Generation complete! See stats above.")
        
        return final_stats
    
    def _compile_final_stats(self, window_stats: Dict, triplet_stats: Dict) -> Dict:
        """Compile final statistics"""
        
        return {
            'generation_config': {
                'max_workers': self.config.max_workers,
                'algorithm': 'fuzzy_text_based_matching',
                'output_directory': self.config.output_dir,
                'window_size': self.config.window_size,
                'create_multiple_windows': self.config.create_multiple_windows,
                'window_positions': self.config.window_positions
            },
            'window_generation': {
                'charts_processed': window_stats.get('charts_processed', 0),
                'windows_created': window_stats.get('total_windows', 0),
                'window_types': window_stats.get('window_types', {})
            },
            'triplet_generation': triplet_stats,
            'performance': {
                'success_rate': 1.0 if triplet_stats else 0.0,
                'windows_per_evidence': window_stats.get('windows_per_evidence', 0)
            }
        }
    
    def _save_generation_stats(self, final_stats: Dict, output_dir: str):
        """Save statistics to file"""
        import json
        stats_file = os.path.join(output_dir, "triplet_generation_stats.json")
        with open(stats_file, 'w') as f:
            json.dump(final_stats, f, indent=2)
        self.logger.info(f"Statistics saved to: {stats_file}")


def create_parallel_evidence_windows(chart_ids: List[str], evidence_loader, 
                                   gcs_loader, output_dir: str = None, 
                                   max_workers: int = None,
                                   min_triplets_per_code: int = 50,
                                   max_triplets_per_code: int = 500) -> Dict:
    """
    Create evidence windows and triplets (main entry point)
    
    Args:
        chart_ids: List of chart IDs to process
        evidence_loader: Evidence data loader
        gcs_loader: GCS HOCR loader
        output_dir: Output directory
        max_workers: Maximum parallel workers
        min_triplets_per_code: Minimum triplets per DX code (default: 50)
        max_triplets_per_code: Maximum triplets per DX code (default: 500)
    
    Returns:
        Statistics dictionary
    
    Raises:
        ValueError: If any DX code cannot reach minimum triplet count
    """
    
    orchestrator = ParallelWindowOrchestrator(
        output_dir=output_dir, 
        max_workers=max_workers,
        min_triplets_per_code=min_triplets_per_code,
        max_triplets_per_code=max_triplets_per_code
    )
    return orchestrator.generate_triplet_dataset(chart_ids, evidence_loader, gcs_loader)
