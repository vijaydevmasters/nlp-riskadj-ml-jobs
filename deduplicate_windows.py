"""
Deduplicate Evidence Windows File

Removes duplicate windows based on window_text while preserving all metadata.
Keeps the first occurrence of each unique window text.
"""

import json
import logging
from pathlib import Path
from typing import Set

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def deduplicate_evidence_windows(input_file: str, output_file: str = None):
    """
    Deduplicate evidence windows based on window_text.
    
    Args:
        input_file: Path to evidence_windows.jsonl
        output_file: Path to output file (default: evidence_windows_deduped.jsonl)
    """
    
    if output_file is None:
        input_path = Path(input_file)
        output_file = str(input_path.parent / f"{input_path.stem}_deduped{input_path.suffix}")
    
    logger.info(f"Reading windows from: {input_file}")
    logger.info(f"Output will be saved to: {output_file}")
    
    seen_texts: Set[str] = set()
    total_read = 0
    duplicates_found = 0
    unique_windows = 0
    
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        for line in infile:
            if not line.strip():
                continue
            
            total_read += 1
            record = json.loads(line)
            
            # Use window_text as deduplication key
            window_text = record.get('window_text', '').strip()
            
            if not window_text:
                logger.warning(f"Empty window_text found at line {total_read}")
                continue
            
            # Check if we've seen this text before
            if window_text in seen_texts:
                duplicates_found += 1
                if duplicates_found <= 10:  # Log first 10 duplicates
                    logger.debug(f"Duplicate found: {window_text[:100]}...")
                continue
            
            # New unique window
            seen_texts.add(window_text)
            unique_windows += 1
            
            # Write to output
            outfile.write(json.dumps(record) + '\n')
            
            # Progress logging
            if total_read % 50000 == 0:
                logger.info(f"Processed {total_read:,} windows - "
                          f"Unique: {unique_windows:,}, Duplicates: {duplicates_found:,}")
    
    # Final statistics
    logger.info("")
    logger.info("=" * 80)
    logger.info("DEDUPLICATION SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total windows read: {total_read:,}")
    logger.info(f"Unique windows kept: {unique_windows:,}")
    logger.info(f"Duplicate windows removed: {duplicates_found:,}")
    logger.info(f"Deduplication rate: {duplicates_found / total_read * 100:.2f}%")
    logger.info(f"Output file: {output_file}")
    logger.info("=" * 80)
    
    return {
        'total_read': total_read,
        'unique_windows': unique_windows,
        'duplicates_removed': duplicates_found,
        'output_file': output_file
    }


def analyze_duplicates(input_file: str, sample_size: int = 100):
    """
    Analyze duplicate patterns without creating output file.
    
    Args:
        input_file: Path to evidence_windows.jsonl
        sample_size: Number of duplicate examples to show
    """
    
    logger.info(f"Analyzing duplicates in: {input_file}")
    
    text_to_records = {}
    total_read = 0
    
    with open(input_file, 'r', encoding='utf-8') as infile:
        for line in infile:
            if not line.strip():
                continue
            
            total_read += 1
            record = json.loads(line)
            
            window_text = record.get('window_text', '').strip()
            
            if window_text not in text_to_records:
                text_to_records[window_text] = []
            
            text_to_records[window_text].append({
                'chart_id': record.get('chart_id'),
                'evidence_id': record.get('evidence_id'),
                'dx_code': record.get('dx_code'),
                'window_type': record.get('window_type'),
            })
            
            if total_read % 50000 == 0:
                logger.info(f"Analyzed {total_read:,} windows...")
    
    # Find duplicates
    duplicates = {text: records for text, records in text_to_records.items() if len(records) > 1}
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("DUPLICATE ANALYSIS")
    logger.info("=" * 80)
    logger.info(f"Total windows: {total_read:,}")
    logger.info(f"Unique window texts: {len(text_to_records):,}")
    logger.info(f"Window texts with duplicates: {len(duplicates):,}")
    logger.info(f"Total duplicate instances: {sum(len(v) - 1 for v in duplicates.values()):,}")
    logger.info("")
    
    # Show most duplicated texts
    sorted_duplicates = sorted(duplicates.items(), key=lambda x: len(x[1]), reverse=True)
    
    logger.info(f"Top {min(sample_size, len(sorted_duplicates))} most duplicated window texts:")
    logger.info("")
    
    for i, (text, records) in enumerate(sorted_duplicates[:sample_size], 1):
        logger.info(f"{i}. Occurrences: {len(records)}")
        logger.info(f"   Text: {text[:150]}...")
        logger.info(f"   First few instances:")
        for rec in records[:3]:
            logger.info(f"      - Chart: {rec['chart_id']}, Evidence: {rec['evidence_id']}, "
                       f"Type: {rec['window_type']}, Code: {rec['dx_code']}")
        logger.info("")
    
    logger.info("=" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Deduplicate evidence windows file")
    parser.add_argument('--input', '-i', required=True, help='Input evidence_windows.jsonl file')
    parser.add_argument('--output', '-o', help='Output deduplicated file (optional)')
    parser.add_argument('--analyze-only', '-a', action='store_true', 
                       help='Only analyze duplicates, do not create output file')
    parser.add_argument('--sample-size', '-s', type=int, default=20,
                       help='Number of duplicate examples to show in analysis')
    
    args = parser.parse_args()
    
    if args.analyze_only:
        analyze_duplicates(args.input, args.sample_size)
    else:
        deduplicate_evidence_windows(args.input, args.output)
