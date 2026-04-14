"""
Batch Management Services

Clean implementation for batch processing and dataset management with evidence windows.
"""

import json
import logging
import os
import random
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Any

from config import CONFIG
from shared_utilities import JSONLReader, JSONLWriter, DirectoryManager
from csv_loader import Evidence


@dataclass
class BatchInfo:
    """Batch information"""
    batch_id: int
    chart_ids: List[str]
    evidence_map: Dict[str, List[Evidence]]
    output_file: str


class TempDirectoryManager:
    """Manages temporary directories and file cleanup"""
    
    def __init__(self):
        self.worker_temp_dir = os.path.join(CONFIG.TEMP_DIR, "parallel_workers")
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
    
    def cleanup_batch_files(self, batch_files: List[str]):
        """Clean up specific batch files"""
        for batch_file in batch_files:
            try:
                if os.path.exists(batch_file):
                    os.remove(batch_file)
            except Exception as e:
                self.logger.warning(f"Error deleting {batch_file}: {e}")


class BatchCreator:
    """Creates batches for parallel processing"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def create_batches(self, chart_ids: List[str], evidence_map: Dict[str, List[Evidence]], 
                      max_workers: int, temp_dir: str) -> List[BatchInfo]:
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
            output_file = os.path.join(temp_dir, f"batch_{batch_id}.jsonl")
            
            batches.append(BatchInfo(
                batch_id=batch_id,
                chart_ids=batch_chart_ids,
                evidence_map=batch_evidence_map,
                output_file=output_file
            ))
        
        self.logger.info(f"Created {len(batches)} batches with ~{batch_size} charts each")
        return batches
    
    def serialize_batch_for_worker(self, batch: BatchInfo) -> Dict[str, Any]:
        """Serialize batch data for sending to worker process"""
        # Convert Evidence objects to dicts for serialization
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


class ResultMerger:
    """Merges results from parallel processing"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def merge_batch_files(self, batch_files: List[str], output_file: str) -> Dict:
        """Merge all batch files into single output file"""
        
        merge_stats = {
            'total_examples': 0,
            'evidence_examples': 0,
            'negative_examples': 0
        }
        
        writer = JSONLWriter(output_file)
        
        for batch_file in batch_files:
            if os.path.exists(batch_file):
                reader = JSONLReader(batch_file)
                for record in reader.read_records():
                    writer.write_record(record)
                    
                    merge_stats['total_examples'] += 1
                    if record.get('has_evidence', False):
                        merge_stats['evidence_examples'] += 1
                    else:
                        merge_stats['negative_examples'] += 1
        
        self.logger.info(f"Merged {len(batch_files)} batches: {merge_stats['total_examples']:,} examples")
        return merge_stats
    
    def merge_evidence_window_files(self, temp_dir: str, output_dir: str) -> Dict:
        """Merge evidence window files from all workers"""
        output_file = os.path.join(output_dir, CONFIG.evidence_windows_file.split('/')[-1])  # Just filename
        window_files = DirectoryManager.get_files(temp_dir, "evidence_windows_*.jsonl")
        
        if not window_files:
            self.logger.warning("No evidence window files found to merge")
            return {'total_windows': 0}
        
        writer = JSONLWriter(output_file)
        total_windows = 0
        window_type_counts = defaultdict(int)
        evidence_position_counts = defaultdict(int)
        
        for window_file in window_files:
            reader = JSONLReader(str(window_file))
            for record in reader.read_records():
                writer.write_record(record)
                total_windows += 1
                
                # Track window types and positions
                window_type = record.get('window_type', 'unknown')
                evidence_position = record.get('evidence_position', 'unknown')
                window_type_counts[window_type] += 1
                evidence_position_counts[evidence_position] += 1
        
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
            'window_types': dict(window_type_counts),
            'evidence_positions': dict(evidence_position_counts),
            'files_merged': len(window_files)
        }


class DatasetSplitter:
    """Creates train/val/test splits"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def create_splits(self, examples_file: str, output_dir: str) -> Dict:
        """Create train/val/test splits by chart ID"""
        
        # Load examples and group by chart
        chart_examples = {}
        reader = JSONLReader(examples_file)
        
        for example in reader.read_records():
            chart_id = example['chart_id']
            if chart_id not in chart_examples:
                chart_examples[chart_id] = []
            chart_examples[chart_id].append(example)
        
        if not chart_examples:
            self.logger.error("No valid examples found for splitting")
            return {'error': 'No valid examples found'}
        
        # Split chart IDs
        chart_ids = list(chart_examples.keys())
        random.seed(42)
        random.shuffle(chart_ids)
        
        total_charts = len(chart_ids)
        train_size = int(CONFIG.TRAIN_RATIO * total_charts)
        val_size = int(CONFIG.VAL_RATIO * total_charts)
        
        train_charts = set(chart_ids[:train_size])
        val_charts = set(chart_ids[train_size:train_size + val_size])
        test_charts = set(chart_ids[train_size + val_size:])
        
        # Create splits
        splits = {
            'train': [],
            'val': [],
            'test': []
        }
        
        for chart_id, examples in chart_examples.items():
            if chart_id in train_charts:
                splits['train'].extend(examples)
            elif chart_id in val_charts:
                splits['val'].extend(examples)
            else:
                splits['test'].extend(examples)
        
        # Save splits
        split_stats = {}
        for split_name, examples in splits.items():
            output_file = os.path.join(output_dir, f'{split_name}_bio.json')
            with open(output_file, 'w') as f:
                json.dump(examples, f, indent=2)
            
            # Count positive/negative examples in split
            positive_count = sum(1 for ex in examples if ex.get('has_evidence', False))
            negative_count = len(examples) - positive_count
            
            split_stats[split_name] = {
                'examples': len(examples),
                'positive_examples': positive_count,
                'negative_examples': negative_count,
                'charts': len(train_charts if split_name == 'train' else 
                            val_charts if split_name == 'val' else test_charts),
                'file': output_file
            }
        
        self.logger.info(f"Dataset splits: train={split_stats['train']['examples']:,}, "
                        f"val={split_stats['val']['examples']:,}, "
                        f"test={split_stats['test']['examples']:,}")
        
        return split_stats


class WindowSplitter:
    """Creates train/val/test splits for evidence windows"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def split_evidence_windows(self, windows_file: str, output_dir: str) -> Dict:
        """Split evidence windows by chart ID maintaining window balance"""
        
        # Load windows and group by chart
        chart_windows = defaultdict(list)
        window_type_counts = defaultdict(int)
        
        reader = JSONLReader(windows_file)
        for window in reader.read_records():
            chart_id = window['chart_id']
            chart_windows[chart_id].append(window)
            window_type_counts[window.get('window_type', 'unknown')] += 1
        
        if not chart_windows:
            self.logger.error("No evidence windows found for splitting")
            return {'error': 'No windows found'}
        
        # Split chart IDs
        chart_ids = list(chart_windows.keys())
        random.seed(42)
        random.shuffle(chart_ids)
        
        total_charts = len(chart_ids)
        train_size = int(CONFIG.TRAIN_RATIO * total_charts)
        val_size = int(CONFIG.VAL_RATIO * total_charts)
        
        train_charts = set(chart_ids[:train_size])
        val_charts = set(chart_ids[train_size:train_size + val_size])
        test_charts = set(chart_ids[train_size + val_size:])
        
        # Create window splits
        splits = {
            'train': {'windows': [], 'file': os.path.join(output_dir, CONFIG.train_evidence_windows_file.split('/')[-1])},
            'val': {'windows': [], 'file': os.path.join(output_dir, 'val_evidence_windows.jsonl')},
            'test': {'windows': [], 'file': os.path.join(output_dir, CONFIG.test_evidence_windows_file.split('/')[-1])}
        }
        
        # Distribute windows
        for chart_id, windows in chart_windows.items():
            if chart_id in train_charts:
                splits['train']['windows'].extend(windows)
            elif chart_id in val_charts:
                splits['val']['windows'].extend(windows)
            else:
                splits['test']['windows'].extend(windows)
        
        # Save splits and calculate statistics
        split_stats = {}
        for split_name, split_data in splits.items():
            # Write windows to file
            writer = JSONLWriter(split_data['file'])
            window_types = defaultdict(int)
            
            for window in split_data['windows']:
                writer.write_record(window)
                window_types[window.get('window_type', 'unknown')] += 1
            
            split_stats[split_name] = {
                'windows': len(split_data['windows']),
                'charts': len(train_charts if split_name == 'train' else 
                            val_charts if split_name == 'val' else test_charts),
                'window_types': dict(window_types),
                'file': split_data['file']
            }
        
        self.logger.info(f"Window splits: train={split_stats['train']['windows']:,}, "
                        f"val={split_stats['val']['windows']:,}, "
                        f"test={split_stats['test']['windows']:,}")
        
        return split_stats


class BatchManager:
    """Main batch management orchestrator"""
    
    def __init__(self):
        self.temp_manager = TempDirectoryManager()
        self.batch_creator = BatchCreator()
        self.result_merger = ResultMerger()
        self.dataset_splitter = DatasetSplitter()
        self.window_splitter = WindowSplitter()
        self.logger = logging.getLogger(__name__)
        
        # Create temp directories
        self.temp_manager.create_temp_directories()
    
    def prepare_batches(self, chart_ids: List[str], evidence_loader, max_workers: int) -> Tuple[List[BatchInfo], Dict]:
        """Prepare batches for parallel processing"""
        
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
            return [], {}
        
        self.logger.info(f"Found {total_evidence:,} evidence items for {len(charts_with_evidence)} charts")
        
        # Estimate windows to be created
        if CONFIG.CREATE_MULTIPLE_WINDOWS:
            estimated_windows = total_evidence * len(CONFIG.WINDOW_POSITIONS)
            self.logger.info(f"Estimated windows to create: ~{estimated_windows:,}")
        
        # Create batches
        batches = self.batch_creator.create_batches(
            charts_with_evidence, evidence_map, max_workers, 
            self.temp_manager.get_worker_temp_dir()
        )
        
        preparation_stats = {
            'total_charts': len(chart_ids),
            'charts_with_evidence': len(charts_with_evidence),
            'total_evidence': total_evidence,
            'batches_created': len(batches),
            'avg_batch_size': len(charts_with_evidence) / len(batches) if batches else 0,
            'estimated_windows': total_evidence * (len(CONFIG.WINDOW_POSITIONS) if CONFIG.CREATE_MULTIPLE_WINDOWS else 1)
        }
        
        return batches, preparation_stats
    
    def get_serialized_batch_data(self, batch: BatchInfo) -> Dict[str, Any]:
        """Get serialized batch data for worker process"""
        return self.batch_creator.serialize_batch_for_worker(batch)
    
    def merge_results(self, batch_files: List[str], output_file: str) -> Dict:
        """Merge batch results"""
        stats = self.result_merger.merge_batch_files(batch_files, output_file)
        self.temp_manager.cleanup_batch_files(batch_files)
        return stats
    
    def merge_evidence_window_files(self, output_dir: str) -> Dict:
        """Merge evidence window files from workers"""
        return self.result_merger.merge_evidence_window_files(
            self.temp_manager.get_worker_temp_dir(), output_dir
        )
    
    def create_dataset_splits(self, examples_file: str, output_dir: str) -> Dict:
        """Create train/val/test splits for BIO examples"""
        return self.dataset_splitter.create_splits(examples_file, output_dir)
    
    def create_window_splits(self, windows_file: str, output_dir: str) -> Dict:
        """Create train/val/test splits for evidence windows"""
        return self.window_splitter.split_evidence_windows(windows_file, output_dir)
    
    def cleanup(self):
        """Clean up all temporary files"""
        self.temp_manager.cleanup_temp_directory()
