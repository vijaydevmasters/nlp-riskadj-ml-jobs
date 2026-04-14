"""
Evidence Paragraphs Splitting Services

Service-oriented architecture for splitting evidence paragraphs by charts for evaluation.
UPDATED: Renamed from split_evidence_sentences.py to match new data format
UPDATED: Integrated with config.py computed properties
"""

import argparse
import logging
import os
import random
from pathlib import Path
from typing import Dict, List, Set

from config import CONFIG
from shared_utilities import JSONLReader, JSONLWriter


class ArgumentParser:
    """Service for parsing command line arguments"""
    
    def parse_arguments(self):
        """Parse and validate command line arguments"""
        parser = argparse.ArgumentParser(description='Split evidence paragraphs by charts for evaluation')
        
        parser.add_argument('--input', '-i', 
                           default=CONFIG.evidence_paragraphs_file,  # Use computed property
                           help=f'Input evidence paragraphs file (default: {CONFIG.evidence_paragraphs_file})')
        parser.add_argument('--output-dir', '-o',
                           default=CONFIG.OUTPUT_DIR,
                           help=f'Output directory for split files (default: {CONFIG.OUTPUT_DIR})')
        parser.add_argument('--train-ratio', type=float, default=CONFIG.TRAIN_RATIO,
                           help=f'Training split ratio (default: {CONFIG.TRAIN_RATIO})')
        parser.add_argument('--seed', type=int, default=42,
                           help='Random seed for reproducible splits (default: 42)')
        
        return parser.parse_args()


class InputFileValidator:
    """Service for validating input evidence paragraphs file"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def validate_input_file(self, evidence_file: str) -> bool:
        """Validate input evidence paragraphs file"""
        if not os.path.exists(evidence_file):
            self.logger.error(f"❌ Evidence paragraphs file not found: {evidence_file}")
            self.logger.info("Run parallel_training_pipeline.py with COLLECT_EVIDENCE_PARAGRAPHS=True first")
            return False
        
        file_size = os.path.getsize(evidence_file)
        if file_size == 0:
            self.logger.error(f"❌ Evidence paragraphs file is empty: {evidence_file}")
            return False
        
        self.logger.info(f"✅ Input file validated: {evidence_file}")
        self.logger.info(f"   File size: {file_size / 1024 / 1024:.1f} MB")
        
        return True


class EvidenceParagraphLoader:
    """Service for loading evidence paragraphs from JSONL file"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def load_evidence_paragraphs(self, evidence_file: str) -> Dict[str, List[Dict]]:
        """Load evidence paragraphs and group by chart ID"""
        
        self.logger.info("1. Loading and grouping evidence paragraphs by chart...")
        evidence_by_chart = {}
        total_paragraphs = 0
        
        reader = JSONLReader(evidence_file)
        for record in reader.read_records():
            chart_id = record['chart_id']
            
            if chart_id not in evidence_by_chart:
                evidence_by_chart[chart_id] = []
            
            evidence_by_chart[chart_id].append(record)
            total_paragraphs += 1
        
        if not evidence_by_chart:
            raise ValueError("No valid evidence paragraphs found")
        
        self.logger.info(f"   ✅ Loaded {total_paragraphs:,} evidence paragraphs from {len(evidence_by_chart)} charts")
        
        return evidence_by_chart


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
    
    def write_split_files(self, evidence_by_chart: Dict[str, List[Dict]], 
                         chart_splits: Dict[str, Set[str]]) -> Dict[str, Dict]:
        """Write train/test split files"""
        
        self.logger.info("3. Writing split files...")
        split_stats = {}
        
        # Define output files using config properties
        output_files = {
            'train': (chart_splits['train_chart_ids'], CONFIG.train_evidence_paragraphs_file),
            'test': (chart_splits['test_chart_ids'], CONFIG.test_evidence_paragraphs_file)
        }
        
        for split_name, (chart_ids, output_file) in output_files.items():
            stats = self._write_single_split_file(
                output_file, evidence_by_chart, chart_ids, split_name
            )
            split_stats[split_name] = stats
        
        return split_stats
    
    def _write_single_split_file(self, output_file: str, evidence_by_chart: Dict, 
                                chart_ids: Set[str], split_name: str) -> Dict:
        """Write single split file"""
        
        paragraph_count = 0
        unique_dx_codes = set()
        
        writer = JSONLWriter(output_file)
        
        for chart_id in chart_ids:
            if chart_id in evidence_by_chart:
                for record in evidence_by_chart[chart_id]:
                    writer.write_record(record)
                    paragraph_count += 1
                    unique_dx_codes.add(record.get('dx_code', 'unknown'))
        
        stats = {
            'charts': len(chart_ids),
            'paragraphs': paragraph_count,
            'unique_dx_codes': len(unique_dx_codes),
            'file': output_file
        }
        
        self.logger.info(f"   ✅ {os.path.basename(output_file)}: {paragraph_count:,} paragraphs")
        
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
✅ Evidence Paragraph Splitting Complete!

📊 Split Summary:
  Train: {train_stats['paragraphs']:,} paragraphs from {train_stats['charts']} charts
  Test:  {test_stats['paragraphs']:,} paragraphs from {test_stats['charts']} charts
  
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
   > python create_vector_db.py --input {CONFIG.evidence_paragraphs_file} --output {CONFIG.vector_db_path}
""")


class EvidenceParagraphSplittingOrchestrator:
    """Service for orchestrating evidence paragraph splitting"""
    
    def __init__(self):
        # Initialize services
        self.arg_parser = ArgumentParser()
        self.file_validator = InputFileValidator()
        self.paragraph_loader = EvidenceParagraphLoader()
        self.results_reporter = SplitResultsReporter()
        
        self.logger = logging.getLogger(__name__)
    
    def split_evidence_paragraphs(self) -> bool:
        """Orchestrate the complete evidence paragraph splitting process"""
        
        # Parse arguments
        args = self.arg_parser.parse_arguments()
        
        self.logger.info(f"=== Splitting Evidence Paragraphs (Train: {args.train_ratio:.1%}, Test: {1-args.train_ratio:.1%}) ===")
        self.logger.info(f"📋 Input file: {args.input}")
        self.logger.info(f"📋 Output directory: {args.output_dir}")
        self.logger.info(f"📋 Random seed: {args.seed}")
        self.logger.info("")
        
        try:
            # Validate input
            if not self.file_validator.validate_input_file(args.input):
                return False
            
            # Load evidence paragraphs
            evidence_by_chart = self.paragraph_loader.load_evidence_paragraphs(args.input)
            
            # Split charts
            chart_splitter = ChartSplitter(args.train_ratio, args.seed)
            chart_ids = list(evidence_by_chart.keys())
            chart_splits = chart_splitter.split_chart_ids(chart_ids)
            
            # Write split files
            file_writer = SplitFileWriter(args.output_dir)
            split_stats = file_writer.write_split_files(evidence_by_chart, chart_splits)
            
            # Report results
            self.results_reporter.report_split_results(split_stats)
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Evidence paragraph splitting failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


class EvidenceParagraphSplittingPipeline:
    """Main evidence paragraph splitting pipeline orchestrator"""
    
    def __init__(self):
        self.orchestrator = EvidenceParagraphSplittingOrchestrator()
    
    def run(self) -> bool:
        """Run the evidence paragraph splitting pipeline"""
        
        # Configure logging
        logging.basicConfig(level=CONFIG.LOG_LEVEL, format=CONFIG.LOG_FORMAT)
        
        # Validate configuration first
        if not CONFIG.validate_config():
            logging.error("❌ Invalid configuration. Please check config.py")
            return False
        
        return self.orchestrator.split_evidence_paragraphs()


def main():
    """Main entry point for evidence paragraph splitting"""
    
    pipeline = EvidenceParagraphSplittingPipeline()
    success = pipeline.run()
    
    if not success:
        exit(1)


if __name__ == "__main__":
    main()
