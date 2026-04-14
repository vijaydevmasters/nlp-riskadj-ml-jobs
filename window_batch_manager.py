"""
Window Batch Management Services

Service-oriented architecture for managing parallel processing of evidence windows only.
"""

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Any
from pathlib import Path

from tqdm import tqdm

from config import CONFIG
from shared_utilities import JSONLWriter, DirectoryManager
from csv_loader import Evidence


@dataclass
class WindowBatchInfo:
    """Batch information for window generation"""
    batch_id: int
    chart_ids: List[str]
    evidence_map: Dict[str, List[Evidence]]
    output_file: str


class WindowTempDirectoryManager:
    """Manages temporary directories for window generation"""
    
    def __init__(self):
        self.worker_temp_dir = os.path.join(CONFIG.TEMP_DIR, "window_workers")
        self.logger = logging.getLogger(__name__)
    
    def create_temp_directories(self):
        """Create temporary directories"""
        DirectoryManager.create_directory(self.worker_temp_dir)
        self.logger.debug(f"Created temp directory: {self.worker_temp_dir}")
    
    def get_worker_temp_dir(self) -> str:
        """Get worker temporary directory"""
        return self.worker_temp_dir
    
    def cleanup_temp_directory(self):
        """Clean up entire temp directory"""
        DirectoryManager.cleanup_directory(self.worker_temp_dir, "*.jsonl")
        self.logger.info("Cleaned up temporary files")


class WindowBatchCreator:
    """Creates batches for parallel window processing"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def create_window_batches(self, chart_ids: List[str], evidence_map: Dict[str, List[Evidence]], 
                             max_workers: int, temp_dir: str) -> List[WindowBatchInfo]:
        """Split charts into batches for parallel processing"""
        
        # Calculate optimal batch size
        batch_size = max(10, len(chart_ids) // (max_workers * 4))
        
        batches = []
        for i in range(0, len(chart_ids), batch_size):
            batch_chart_ids = chart_ids[i:i + batch_size]
            
            # Get Evidence objects for this batch
            batch_evidence_map = {
                chart_id: evidence_map.get(chart_id, []) 
                for chart_id in batch_chart_ids
            }
            
            # Create output file for this batch
            batch_id = i // batch_size
            output_file = os.path.join(temp_dir, f"windows_batch_{batch_id}.jsonl")
            
            batches.append(WindowBatchInfo(
                batch_id=batch_id,
                chart_ids=batch_chart_ids,
                evidence_map=batch_evidence_map,
                output_file=output_file
            ))
        
        self.logger.info(f"Created {len(batches)} batches with ~{batch_size} charts each")
        return batches
    
    def serialize_batch_for_worker(self, batch: WindowBatchInfo) -> Dict[str, Any]:
        """Serialize batch data for sending to worker process"""
        # Convert Evidence objects to dicts for serialization
        from dataclasses import asdict
        
        serialized_evidence_map = {}
        for chart_id, evidence_list in batch.evidence_map.items():
            serialized_evidence_map[chart_id] = [
                asdict(evidence) for evidence in evidence_list
            ]
        
        return {
            'batch_id': batch.batch_id,
            'chart_ids': batch.chart_ids,
            'evidence_map': serialized_evidence_map,
            'output_file': batch.output_file
        }


class WindowResultMerger:
    """Merges evidence window results from parallel processing"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def merge_evidence_window_files(self, temp_dir: str, output_dir: str) -> Dict:
        """Merge evidence window files from all workers"""
        output_file = os.path.join(output_dir, "evidence_windows.jsonl")
        window_files = DirectoryManager.get_files(temp_dir, "windows_batch_*.jsonl")
        
        if not window_files:
            self.logger.warning("No evidence window files found to merge")
            return {'total_windows': 0}
        
        writer = JSONLWriter(output_file)
        total_windows = 0
        window_type_counts = {}
        evidence_position_counts = {}
        charts_processed = set()
        
        for window_file in window_files:
            from shared_utilities import JSONLReader
            reader = JSONLReader(str(window_file))
            
            for record in reader.read_records():
                writer.write_record(record)
                total_windows += 1
                
                # Track statistics
                window_type = record.get('window_type', 'unknown')
                evidence_position = record.get('evidence_position', 'unknown')
                chart_id = record.get('chart_id')
                
                window_type_counts[window_type] = window_type_counts.get(window_type, 0) + 1
                evidence_position_counts[evidence_position] = evidence_position_counts.get(evidence_position, 0) + 1
                
                if chart_id:
                    charts_processed.add(chart_id)
        
        # Clean up individual window files
        for window_file in window_files:
            window_file.unlink(missing_ok=True)
        
        self.logger.info(f"Merged {len(window_files)} evidence window files: {total_windows:,} windows")
        
        # Log window distribution
        if window_type_counts:
            self.logger.info("Window type distribution:")
            for wtype, count in sorted(window_type_counts.items()):
                self.logger.info(f"  {wtype}: {count:,} ({count/total_windows*100:.1f}%)")
        
        return {
            'total_windows': total_windows,
            'evidence_windows_file': output_file,
            'window_types': window_type_counts,
            'evidence_positions': evidence_position_counts,
            'charts_processed': len(charts_processed),
            'files_merged': len(window_files)
        }


class WindowWorkerExecutor:
    """Executes parallel workers for evidence window generation"""
    
    def __init__(self, max_workers: int):
        self.max_workers = max_workers
        self.logger = logging.getLogger(__name__)
    
    def execute_window_batches(self, batches: List[WindowBatchInfo], 
                              gcs_bucket_name: str, batch_creator: WindowBatchCreator) -> List[Dict]:
        """Execute all batches in parallel and return worker statistics"""
        
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit jobs
            futures = []
            for batch in batches:
                batch_data = batch_creator.serialize_batch_for_worker(batch)
                
                future = executor.submit(
                    process_window_batch_worker,
                    batch_data['chart_ids'],
                    gcs_bucket_name,
                    batch_data['evidence_map'],
                    batch_data['output_file'],
                    batch_data['batch_id']
                )
                futures.append(future)
            
            # Collect results with progress bar
            worker_stats = []
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing window batches"):
                try:
                    stats = future.result(timeout=CONFIG.BATCH_TIMEOUT)
                    worker_stats.append(stats)
                except Exception as e:
                    self.logger.error(f"Batch failed: {e}")
                    worker_stats.append(self._create_failed_batch_stats())
        
        return worker_stats
    
    def _create_failed_batch_stats(self) -> Dict:
        """Create statistics for failed batch"""
        return {
            'charts_processed': 0,
            'evidence_windows_created': 0,
            'failed_charts': 1
        }


class WindowBatchManager:
    """Main window batch management orchestrator"""
    
    def __init__(self):
        self.temp_manager = WindowTempDirectoryManager()
        self.batch_creator = WindowBatchCreator()
        self.result_merger = WindowResultMerger()
        self.worker_executor = WindowWorkerExecutor(CONFIG.MAX_WORKERS or 8)
        self.logger = logging.getLogger(__name__)
        
        # Create temp directories
        self.temp_manager.create_temp_directories()
    
    def generate_evidence_windows(self, chart_ids: List[str], evidence_loader, 
                                 gcs_loader, output_dir: str, max_workers: int) -> Dict:
        """Generate evidence windows from charts.
        
        Returns:
            Dict with keys:
                'evidence_windows_file'  : str       - path to merged JSONL output
                'no_fuzzy_match_charts'  : List[str] - charts where hOCR was found
                                                       but no evidence was fuzzy-matched
                (plus all keys from WindowResultMerger: total_windows, window_types, etc.)
        """
        
        # Get evidence for charts
        self.logger.info(f"Pre-filtering evidence for {len(chart_ids)} charts...")
        
        evidence_map = {}
        total_evidence = 0
        for chart_id in chart_ids:
            evidence_list = evidence_loader.get_evidence_for_chart(chart_id)
            if evidence_list:
                evidence_map[chart_id] = evidence_list
                total_evidence += len(evidence_list)
        
        charts_with_evidence = list(evidence_map.keys())
        
        if not charts_with_evidence:
            self.logger.warning("No charts with evidence found")
            return {'evidence_windows_file': None, 'no_fuzzy_match_charts': []}
        
        self.logger.info(f"Found {total_evidence:,} evidence items for {len(charts_with_evidence)} charts")
        
        # Create batches
        batches = self.batch_creator.create_window_batches(
            charts_with_evidence, evidence_map, max_workers, 
            self.temp_manager.get_worker_temp_dir()
        )
        
        # Process batches in parallel
        self.logger.info(f"Processing {len(batches)} batches in parallel...")
        self.worker_executor = WindowWorkerExecutor(max_workers)
        worker_stats = self.worker_executor.execute_window_batches(
            batches, gcs_loader.bucket.name, self.batch_creator
        )
        
        # Aggregate no-fuzzy-match charts from all workers
        no_fuzzy_match_charts = []
        for ws in worker_stats:
            no_fuzzy_match_charts.extend(ws.get('no_fuzzy_match_charts', []))
        
        if no_fuzzy_match_charts:
            self.logger.info(
                f"⚠️  {len(no_fuzzy_match_charts):,} charts had hOCR in GCS but "
                f"no evidence was fuzzy-matched to their text"
            )
        
        # Merge results
        window_stats = self.result_merger.merge_evidence_window_files(
            self.temp_manager.get_worker_temp_dir(), output_dir
        )
        
        # Cleanup
        self.cleanup()
        
        # Return enriched stats dict (includes evidence_windows_file + no_fuzzy_match_charts)
        window_stats['no_fuzzy_match_charts'] = no_fuzzy_match_charts
        return window_stats
    
    def cleanup(self):
        """Clean up all temporary files"""
        self.temp_manager.cleanup_temp_directory()


# Module-level worker function for multiprocessing
def process_window_batch_worker(chart_batch: List[str], 
                               gcs_bucket_name: str,
                               batch_evidence_map: Dict[str, List[Dict]], 
                               output_file: str,
                               worker_id: int) -> Dict:
    """Worker function for parallel window processing"""
    
    # Configure logging
    logging.basicConfig(level=CONFIG.LOG_LEVEL, format=CONFIG.LOG_FORMAT)
    
    from window_chart_processor import WindowChartProcessor
    
    processor = WindowChartProcessor(worker_id, debug_mode=(len(chart_batch) <= 2))
    return processor.process_window_batch(
        chart_batch, gcs_bucket_name, batch_evidence_map, output_file
    )
