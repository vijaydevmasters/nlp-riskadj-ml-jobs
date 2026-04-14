"""
Evidence Windows Splitting Services

Service-oriented architecture for splitting evidence windows by charts for evaluation.
"""

import argparse
import logging
import os
import random
from typing import Dict, List, Set

from config import CONFIG
from shared_utilities import JSONLReader, JSONLWriter


class ArgumentParser:
    """Service for parsing command line arguments"""
    
    def parse_arguments(self):
        """Parse and validate command line arguments"""
        parser = argparse.ArgumentParser(description='Split evidence windows by charts for evaluation')
        
        parser.add_argument('--input', '-i', 
                           default=CONFIG.evidence_windows_file,
                           help=f'Input evidence windows file (default: {CONFIG.evidence_windows_file})')
        parser.add_argument('--output-dir', '-o',
                           default=CONFIG.OUTPUT_DIR,
                           help=f'Output directory for split files (default: {CONFIG.OUTPUT_DIR})')
        parser.add_argument('--train-ratio', type=float, default=CONFIG.TRAIN_RATIO,
                           help=f'Training split ratio (default: {CONFIG.TRAIN_RATIO})')
        parser.add_argument('--seed', type=int, default=42,
                           help='Random seed for reproducible splits (default: 42)')
        
        return parser.parse_args()


class InputFileValidator:
    """Service for validating input evidence windows file"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def validate_input_file(self, evidence_file: str) -> bool:
        """Validate input evidence windows file"""
        if not os.path.exists(evidence_file):
            self.logger.error(f"❌ Evidence windows file not found: {evidence_file}")
            self.logger.info("Run parallel_training_pipeline.py first to create evidence windows")
            return False
        
        file_size = os.path.getsize(evidence_file)
        if file_size == 0:
            self.logger.error(f"❌ Evidence windows file is empty: {evidence_file}")
            return False
        
        self.logger.info(f"✅ Input file validated: {evidence_file}")
        self.logger.info(f"   File size: {file_size / 1024 / 1024:.1f} MB")
        
        return True


class EvidenceWindowLoader:
    """Service for loading evidence windows from JSONL file"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def load_evidence_windows(self, evidence_file: str) -> Dict[str, List[Dict]]:
        """Load evidence windows and group by chart ID"""
        
        self.logger.info("1. Loading and grouping evidence windows by chart...")
        windows_by_chart = {}
        total_windows = 0
        window_types = {'evidence_at_start': 0, 'evidence_centered': 0, 'evidence_at_end': 0}
        
        reader = JSONLReader(evidence_file)
        for record in reader.read_records():
            chart_id = record['chart_id']
            
            if chart_id not in windows_by_chart:
                windows_by_chart[chart_id] = []
            
            windows_by_chart[chart_id].append(record)
            total_windows += 1
            
            # Track window types
            window_type = record.get('window_type', 'unknown')
            if window_type in window_types:
                window_types[window_type] += 1
        
        if not windows_by_chart:
            raise ValueError("No valid evidence windows found")
        
        self.logger.info(f"   ✅ Loaded {total_windows:,} evidence windows from {len(windows_by_chart)} charts")
        self.logger.info(f"   Window distribution: Start={window_types['evidence_at_start']:,}, "
                        f"Center={window_types['evidence_centered']:,}, "
                        f"End={window_types['evidence_at_end']:,}")
        
        return windows_by_chart


class ChartSplitter:
    """Service for splitting chart IDs into train/test sets"""
    
    def __init__(self, train_ratio: float, seed: int):
        self.train_ratio = train_ratio
        self.seed = seed
        self.logger = logging.getLogger(__name__)
    
    def split_chart_ids(self, chart_ids: List[str]) -> Dict[str, Set[str]]:
        """Split chart IDs into train/test sets"""
        
        self.logger.info("2. Splitting charts by ID...")
        
        # Shuffle chart IDs for random splitting
        random.seed(self.seed)
        shuffled_chart_ids = chart_ids.copy()
        random.shuffle(shuffled_chart_ids)
        
        # Calculate split sizes
        total_charts = len(shuffled_chart_ids)
        train_size = int(self.train_ratio * total_charts)
        
        # Create splits
        train_chart_ids = set(shuffled_chart_ids[:train_size])
        test_chart_ids = set(shuffled_chart_ids[train_size:])
        
        self.logger.info(f"   Train charts: {len(train_chart_ids)} ({len(train_chart_ids)/total_charts:.1%})")
        self.logger.info(f"   Test charts: {len(test_chart_ids)} ({len(test_chart_ids)/total_charts:.1%})")
        
        return {
            'train_chart_ids': train_chart_ids,
            'test_chart_ids': test_chart_ids
        }


class SplitFileWriter:
    """Service for writing split files"""
    
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.logger = logging.getLogger(__name__)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
    
    def write_split_files(self, windows_by_chart: Dict[str, List[Dict]], 
                         chart_splits: Dict[str, Set[str]]) -> Dict[str, Dict]:
        """Write train/test split files"""
        
        self.logger.info("3. Writing split files...")
        split_stats = {}
        
        # Define output files
        output_files = {
            'train': (chart_splits['train_chart_ids'], CONFIG.train_evidence_windows_file),
            'test': (chart_splits['test_chart_ids'], CONFIG.test_evidence_windows_file)
        }
        
        for split_name, (chart_ids, output_file) in output_files.items():
            stats = self._write_single_split_file(
                output_file, windows_by_chart, chart_ids, split_name
            )
            split_stats[split_name] = stats
        
        return split_stats
    
    def _write_single_split_file(self, output_file: str, windows_by_chart: Dict, 
                                chart_ids: Set[str], split_name: str) -> Dict:
        """Write single split file"""
        
        window_count = 0
        unique_dx_codes = set()
        window_types = {}
        
        writer = JSONLWriter(output_file)
        
        for chart_id in chart_ids:
            if chart_id in windows_by_chart:
                for record in windows_by_chart[chart_id]:
                    writer.write_record(record)
                    window_count += 1
                    unique_dx_codes.add(record.get('dx_code', 'unknown'))
                    
                    # Track window types
                    wtype = record.get('window_type', 'unknown')
                    window_types[wtype] = window_types.get(wtype, 0) + 1
        
        stats = {
            'charts': len(chart_ids),
            'windows': window_count,
            'unique_dx_codes': len(unique_dx_codes),
            'window_types': window_types,
            'file': output_file
        }
        
        self.logger.info(f"   ✅ {os.path.basename(output_file)}: {window_count:,} windows")
        
        return stats


class SplitResultsReporter:
    """Service for reporting split results"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def report_split_results(self, split_stats: Dict[str, Dict]) -> None:
        """Report comprehensive split results"""
        
        train_stats = split_stats['train']
        test_stats = split_stats['test']
        
        self.logger.info(f"""
✅ Evidence Window Splitting Complete!

📊 Split Summary:
  Train: {train_stats['windows']:,} windows from {train_stats['charts']} charts
  Test:  {test_stats['windows']:,} windows from {test_stats['charts']} charts
  
  Train DX codes: {train_stats['unique_dx_codes']}
  Test DX codes:  {test_stats['unique_dx_codes']}

📁 Output Files:
  {train_stats['file']}
  {test_stats['file']}

🚀 Next Steps:
1. Create vector database from train split:
   > python create_vector_db.py --input {train_stats['file']} --output {CONFIG.train_vector_db_path}

2. Evaluate on test split:
   > python evaluate_vector_db.py --train-db {CONFIG.train_vector_db_path} --test-file {test_stats['file']}

3. Or create a full database for inference:
   > python create_vector_db.py --input {CONFIG.evidence_windows_file} --output {CONFIG.vector_db_path}
""")


class EvidenceWindowSplittingOrchestrator:
    """Service for orchestrating evidence window splitting"""
    
    def __init__(self):
        # Initialize services
        self.arg_parser = ArgumentParser()
        self.file_validator = InputFileValidator()
        self.window_loader = EvidenceWindowLoader()
        self.results_reporter = SplitResultsReporter()
        
        self.logger = logging.getLogger(__name__)
    
    def split_evidence_windows(self) -> bool:
        """Orchestrate the complete evidence window splitting process"""
        
        # Parse arguments
        args = self.arg_parser.parse_arguments()
        
        self.logger.info(f"=== Splitting Evidence Windows (Train: {args.train_ratio:.1%}, Test: {1-args.train_ratio:.1%}) ===")
        self.logger.info(f"📋 Input file: {args.input}")
        self.logger.info(f"📋 Output directory: {args.output_dir}")
        self.logger.info(f"📋 Random seed: {args.seed}")
        self.logger.info("")
        
        try:
            # Validate input
            if not self.file_validator.validate_input_file(args.input):
                return False
            
            # Load evidence windows
            windows_by_chart = self.window_loader.load_evidence_windows(args.input)
            
            # Split charts
            chart_splitter = ChartSplitter(args.train_ratio, args.seed)
            chart_ids = list(windows_by_chart.keys())
            chart_splits = chart_splitter.split_chart_ids(chart_ids)
            
            # Write split files
            file_writer = SplitFileWriter(args.output_dir)
            split_stats = file_writer.write_split_files(windows_by_chart, chart_splits)
            
            # Report results
            self.results_reporter.report_split_results(split_stats)
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Evidence window splitting failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main entry point for evidence window splitting"""
    
    # Configure logging
    logging.basicConfig(level=CONFIG.LOG_LEVEL, format=CONFIG.LOG_FORMAT)
    
    orchestrator = EvidenceWindowSplittingOrchestrator()
    success = orchestrator.split_evidence_windows()
    
    if not success:
        exit(1)


if __name__ == "__main__":
    main()
