"""
Parallel BIO Dataset Generation Services

Service-oriented architecture for generating BIO datasets using parallel processing
with evidence windows and window-based triplet generation.
"""

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List

from tqdm import tqdm

from batch_manager import BatchManager
from chart_worker import process_chart_batch_worker
from config import CONFIG
from statistics import MLStatistics
from window_triplet_generator import WindowTripletDatasetService


class ParallelProcessingConfig:
    """Configuration for parallel processing with evidence windows"""
    
    def __init__(self, output_dir: str = None, max_workers: int = None, 
                 generate_triplets: bool = True):
        self.output_dir = output_dir or CONFIG.OUTPUT_DIR
        self.max_workers = max_workers or CONFIG.MAX_WORKERS or min(12, os.cpu_count())
        self.generate_triplets = generate_triplets
        self.window_size = CONFIG.EVIDENCE_WINDOW_SIZE
        self.create_multiple_windows = CONFIG.CREATE_MULTIPLE_WINDOWS
        self.window_positions = CONFIG.WINDOW_POSITIONS
        self.logger = logging.getLogger(__name__)
    
    def create_output_directory(self):
        """Create output directory if it doesn't exist"""
        os.makedirs(self.output_dir, exist_ok=True)


class DatasetGenerationReporter:
    """Reports dataset generation progress"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def print_generation_start(self, chart_count: int, max_workers: int, 
                              window_size: int, create_multiple: bool, generate_triplets: bool):
        """Print dataset generation start information"""
        self.logger.info("🚀 Starting parallel BIO dataset generation with evidence windows...")
        self.logger.info(f"   Charts: {chart_count:,}")
        self.logger.info(f"   Max workers: {max_workers}")
        self.logger.info("   Algorithm: Fuzzy text-based matching")
        self.logger.info(f"   🪟 Window size: {window_size} words")
        self.logger.info(f"   📍 Multiple windows: {create_multiple} ({', '.join(CONFIG.WINDOW_POSITIONS) if create_multiple else 'single'})")
        if generate_triplets:
            self.logger.info("   🔗 Triplet generation: ENABLED (4 combinations: W-W-W, W-W-D, W-D-W, W-D-D)")
        self.logger.info("")
    
    def print_batch_preparation_results(self, prep_stats: Dict):
        """Print batch preparation results"""
        self.logger.info(f"   ✅ Created {prep_stats['batches_created']} batches")
        self.logger.info(f"   📊 Charts with evidence: {prep_stats['charts_with_evidence']:,}")
        self.logger.info(f"   📊 Average batch size: {prep_stats['avg_batch_size']:.1f}")
    
    def print_merge_results(self, merge_stats: Dict):
        """Print merge results"""
        self.logger.info(f"   ✅ Merged {merge_stats['total_examples']:,} examples")
        self.logger.info(f"   📊 Evidence examples: {merge_stats['evidence_examples']:,}")
        self.logger.info(f"   📊 Negative examples: {merge_stats['negative_examples']:,}")
    
    def print_evidence_windows_merge_results(self, window_stats: Dict):
        """Print evidence windows merge results"""
        window_count = window_stats.get('total_windows', 0)
        window_types = window_stats.get('window_types', {})
        self.logger.info(f"   ✅ Collected {window_count:,} evidence windows")
        if window_types:
            self.logger.info(f"   📊 Window distribution:")
            for wtype, count in window_types.items():
                self.logger.info(f"      - {wtype}: {count:,}")
    
    def print_triplet_generation_results(self, triplet_stats: Dict):
        """Print triplet generation results"""
        splits = triplet_stats.get('splits', {})
        gen_stats = triplet_stats.get('generation', {})
        
        self.logger.info(f"   ✅ Generated {gen_stats.get('total_triplets', 0):,} triplet pairs")
        self.logger.info(f"   📊 Train: {splits.get('train', {}).get('count', 0):,} triplets")
        self.logger.info(f"   📊 Val: {splits.get('val', {}).get('count', 0):,} triplets")
        self.logger.info(f"   📊 Test: {splits.get('test', {}).get('count', 0):,} triplets")
        
        if 'combinations' in gen_stats:
            self.logger.info(f"   📊 Combinations:")
            for combo, count in gen_stats['combinations'].items():
                self.logger.info(f"      - {combo}: {count:,}")
        
        if 'difficulties' in gen_stats:
            self.logger.info(f"   📊 Difficulties:")
            for diff, count in gen_stats['difficulties'].items():
                self.logger.info(f"      - {diff}: {count:,}")


class ParallelWorkerExecutor:
    """Executes parallel workers for evidence window generation"""
    
    def __init__(self, max_workers: int, batch_manager: BatchManager):
        self.max_workers = max_workers
        self.batch_manager = batch_manager
        self.logger = logging.getLogger(__name__)
    
    def execute_batches_parallel(self, batches: List, gcs_bucket_name: str) -> List[Dict]:
        """Execute all batches in parallel and return worker statistics"""
        
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit jobs
            futures = []
            for batch in batches:
                batch_data = self.batch_manager.get_serialized_batch_data(batch)
                
                future = executor.submit(
                    process_chart_batch_worker,
                    batch_data['chart_ids'],
                    gcs_bucket_name,
                    batch_data['evidence_map'],
                    batch_data['output_file'],
                    batch_data['batch_id']
                )
                futures.append(future)
            
            # Collect results with progress bar
            worker_stats = []
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing batches"):
                try:
                    stats = future.result(timeout=CONFIG.BATCH_TIMEOUT)
                    worker_stats.append(stats)
                except Exception as e:
                    self.logger.error(f"❌ Batch failed: {e}")
                    worker_stats.append(self._create_failed_batch_stats())
        
        return worker_stats
    
    def _create_failed_batch_stats(self) -> Dict:
        """Create statistics for failed batch"""
        return {
            'charts_processed': 0,
            'training_examples': 0,
            'evidence_examples': 0,
            'negative_examples': 0,
            'failed_charts': 1,
            'evidence_windows_created': 0
        }


class WorkerStatisticsAggregator:
    """Aggregates worker statistics including window counts"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def aggregate_worker_stats(self, worker_stats: List[Dict]) -> Dict:
        """Aggregate statistics from all workers"""
        
        aggregated = {
            'total_workers': len(worker_stats),
            'charts_processed': 0,
            'training_examples': 0,
            'evidence_examples': 0,
            'negative_examples': 0,
            'failed_charts': 0,
            'evidence_windows_created': 0
        }
        
        for stats in worker_stats:
            aggregated['charts_processed'] += stats.get('charts_processed', 0)
            aggregated['training_examples'] += stats.get('training_examples', 0)
            aggregated['evidence_examples'] += stats.get('evidence_examples', 0)
            aggregated['negative_examples'] += stats.get('negative_examples', 0)
            aggregated['failed_charts'] += stats.get('failed_charts', 0)
            aggregated['evidence_windows_created'] += stats.get('evidence_windows_created', 0)
        
        return aggregated


class ParallelDatasetGenerationOrchestrator:
    """Orchestrates the entire parallel dataset generation process"""
    
    def __init__(self, config: ParallelProcessingConfig, batch_manager: BatchManager):
        self.config = config
        self.batch_manager = batch_manager
        self.reporter = DatasetGenerationReporter()
        self.worker_executor = ParallelWorkerExecutor(config.max_workers, batch_manager)
        self.stats_aggregator = WorkerStatisticsAggregator()
        
        # Initialize window triplet service
        if config.generate_triplets:
            self.triplet_service = WindowTripletDatasetService(
                max_triplets_per_evidence=CONFIG.MAX_TRIPLETS_PER_EVIDENCE,
                max_triplets_per_code=CONFIG.MAX_TRIPLETS_PER_CODE,
                negatives_per_pair=CONFIG.NEGATIVES_PER_PAIR
            )
        else:
            self.triplet_service = None
        
        # Initialize ML statistics
        self.ml_stats = MLStatistics()
        self.logger = logging.getLogger(__name__)
    
    def generate_dataset(self, chart_ids: List[str], evidence_loader, gcs_loader) -> Dict:
        """Orchestrate the complete dataset generation process"""
        
        output_dir = self.config.output_dir
        self.config.create_output_directory()
        
        # Step 1: Report start
        self.reporter.print_generation_start(
            len(chart_ids), 
            self.config.max_workers,
            self.config.window_size,
            self.config.create_multiple_windows,
            self.config.generate_triplets
        )
        
        # Step 2: Prepare batches
        self.logger.info("1. Preparing batches for parallel processing...")
        batches, prep_stats = self.batch_manager.prepare_batches(
            chart_ids, evidence_loader, self.config.max_workers
        )
        
        if not batches:
            self.logger.error("❌ No charts with evidence found")
            return {'error': 'No charts with evidence'}
        
        self.reporter.print_batch_preparation_results(prep_stats)
        
        # Step 3: Process batches in parallel
        self.logger.info("\n2. Processing batches in parallel...")
        worker_stats = self.worker_executor.execute_batches_parallel(batches, gcs_loader.bucket.name)
        processing_stats = self.stats_aggregator.aggregate_worker_stats(worker_stats)
        
        self.logger.info(f"   📊 Evidence windows created: {processing_stats['evidence_windows_created']:,}")
        
        self._merge_ml_statistics_from_workers(worker_stats)
        
        # Step 4: Merge BIO training examples
        self.logger.info("\n3. Merging BIO training examples...")
        examples_file = os.path.join(output_dir, "bio_training_examples.jsonl")
        batch_files = [batch.output_file for batch in batches]
        merge_stats = self.batch_manager.merge_results(batch_files, examples_file)
        self.reporter.print_merge_results(merge_stats)
        
        # Step 5: Merge evidence window files
        self.logger.info("\n4. Merging evidence window files...")
        window_stats = self.batch_manager.merge_evidence_window_files(output_dir)
        evidence_windows_file = window_stats.get('evidence_windows_file')
        self.reporter.print_evidence_windows_merge_results(window_stats)
        
        # Step 6: Generate window triplets
        triplet_stats = {}
        if self.triplet_service and evidence_windows_file and os.path.exists(evidence_windows_file):
            self.logger.info("\n5. Generating window triplet dataset (4 combinations)...")
            triplet_output_dir = os.path.join(output_dir, 'triplets')
            
            triplet_stats = self.triplet_service.generate_window_dataset(
                evidence_windows_file=evidence_windows_file,
                output_dir=triplet_output_dir,
                train_ratio=CONFIG.TRAIN_RATIO,
                val_ratio=CONFIG.VAL_RATIO
            )
            
            if triplet_stats:
                self.reporter.print_triplet_generation_results(triplet_stats)
                
                if triplet_stats.get('splits', {}).get('curriculum'):
                    self.logger.info("   📚 Curriculum learning files:")
                    for stage_name, count in triplet_stats['splits']['curriculum'].items():
                        if 'stage' in stage_name:
                            self.logger.info(f"      - {stage_name}: {count:,} triplets")
        
        # Step 7: Create dataset splits
        self.logger.info("\n6. Creating train/val/test splits...")
        split_stats = self.batch_manager.create_dataset_splits(examples_file, output_dir)
        
        # Step 8: Compile and save final statistics
        final_stats = self._compile_final_stats(
            prep_stats, processing_stats, merge_stats, split_stats, 
            window_stats, triplet_stats
        )
        self._save_generation_stats(final_stats, output_dir)
        
        # Cleanup and print summary
        self.batch_manager.cleanup()
        
        self.logger.info("\n📊 Comprehensive ML Statistics:")
        self.ml_stats.print_summary()
        
        ml_stats_file = os.path.join(output_dir, "comprehensive_ml_statistics.json")
        self.ml_stats.export_summary(ml_stats_file)
        
        self._print_final_summary(final_stats, output_dir)
        
        return final_stats
    
    def _merge_ml_statistics_from_workers(self, worker_stats: List[Dict]):
        """Merge ML statistics from all workers"""
        for stats in worker_stats:
            if 'ml_statistics' in stats:
                self.ml_stats.merge_worker_stats(stats['ml_statistics'])
    
    def _compile_final_stats(self, prep_stats: Dict, processing_stats: Dict, 
                            merge_stats: Dict, split_stats: Dict, 
                            window_stats: Dict = None, triplet_stats: Dict = None) -> Dict:
        """Compile final statistics"""
        
        final_stats = {
            'generation_config': {
                'max_workers': self.config.max_workers,
                'algorithm': 'fuzzy_text_based_matching',
                'output_directory': self.config.output_dir,
                'window_size': self.config.window_size,
                'create_multiple_windows': self.config.create_multiple_windows,
                'window_positions': self.config.window_positions,
                'triplet_generation_enabled': self.config.generate_triplets
            },
            'preparation': prep_stats,
            'processing': processing_stats,
            'merging': merge_stats,
            'splits': split_stats,
            'performance': {
                'success_rate': (processing_stats['charts_processed'] / 
                               prep_stats['charts_with_evidence']) if prep_stats['charts_with_evidence'] > 0 else 0,
                'evidence_ratio': (merge_stats['evidence_examples'] / 
                                 merge_stats['total_examples']) if merge_stats['total_examples'] > 0 else 0,
                'windows_per_evidence': (processing_stats['evidence_windows_created'] / 
                                        merge_stats['evidence_examples']) if merge_stats['evidence_examples'] > 0 else 0
            }
        }
        
        if window_stats:
            final_stats['evidence_windows'] = window_stats
        
        if triplet_stats:
            final_stats['triplet_generation'] = triplet_stats
        
        return final_stats
    
    def _save_generation_stats(self, final_stats: Dict, output_dir: str):
        """Save statistics to file"""
        stats_file = os.path.join(output_dir, "dataset_generation_stats.json")
        import json
        with open(stats_file, 'w') as f:
            json.dump(final_stats, f, indent=2)
        self.logger.info(f"📝 Statistics saved to: {stats_file}")
    
    def _print_final_summary(self, stats: Dict, output_dir: str):
        """Print final summary"""
        
        window_output = ""
        if stats.get('evidence_windows'):
            window_stats = stats['evidence_windows']
            window_count = window_stats.get('total_windows', 0)
            window_output = f"""
🪟 Evidence Windows:
   Total: {window_count:,} windows
   Windows per evidence: ~{stats['performance'].get('windows_per_evidence', 0):.1f}"""
        
        triplet_output = ""
        if stats.get('triplet_generation'):
            gen = stats['triplet_generation'].get('generation', {})
            splits = stats['triplet_generation'].get('splits', {})
            
            triplet_output = f"""
🔗 Window Triplet Dataset:
   Total: {gen.get('total_triplets', 0):,} triplets
   Train: {splits.get('train', {}).get('count', 0):,} | Val: {splits.get('val', {}).get('count', 0):,} | Test: {splits.get('test', {}).get('count', 0):,}
   
   Combinations:"""
            for combo, count in gen.get('combinations', {}).items():
                triplet_output += f"\n   - {combo}: {count:,}"

        self.logger.info(f"""
✅ Parallel Dataset Generation Complete!

📝 Generated Files:
   BIO: train_bio.json, val_bio.json, test_bio.json
   Evidence Windows: evidence_windows.jsonl
   Triplets: triplets/*.jsonl{window_output}{triplet_output}

📂 Output Directory: {output_dir}/
""")


class ParallelBIOGenerator:
    """Main parallel BIO dataset generator"""
    
    def __init__(self, output_dir: str = None, max_workers: int = None, 
                 generate_triplets: bool = True):
        self.config = ParallelProcessingConfig(output_dir, max_workers, generate_triplets)
        self.batch_manager = BatchManager()
        self.orchestrator = ParallelDatasetGenerationOrchestrator(
            self.config, self.batch_manager
        )
        self.logger = logging.getLogger(__name__)
    
    def generate_dataset(self, chart_ids: List[str], evidence_loader, gcs_loader) -> Dict:
        """Generate BIO dataset with evidence windows and triplets"""
        return self.orchestrator.generate_dataset(chart_ids, evidence_loader, gcs_loader)


def create_parallel_bio_dataset(chart_ids: List[str], evidence_loader, gcs_loader, 
                               output_dir: str = None, max_workers: int = None,
                               generate_triplets: bool = True) -> Dict:
    """Create BIO dataset with evidence windows and window triplets"""
    
    generator = ParallelBIOGenerator(output_dir, max_workers, generate_triplets)
    return generator.generate_dataset(chart_ids, evidence_loader, gcs_loader)
