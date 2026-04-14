"""
Updated Chart Worker Services with Page-Level BIO Tagging

Uses page-level BIO tagging while maintaining paragraph-level evidence matching
and evidence window creation.
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

from config import CONFIG
from page_level_bio_tagger import PageLevelBIOTagger, PageLevelBIOExample
from gcs_loader import GCSHOCRLoader
from hocr_parser import HOCRParser, Paragraph
from statistics import MLStatistics


@dataclass
class Evidence:
    """Evidence record - recreated from dict in worker process"""
    text: str
    dx_code: str
    dx_description: str
    page_number: int
    chart_id: str
    evidence_id: str


def create_evidence_windows_from_page_example(page_example: PageLevelBIOExample, 
                                             window_size: int = 21, 
                                             create_multiple: bool = True) -> List[Dict]:
    """
    Create evidence windows from page-level example using evidence span metadata
    """
    if not page_example.has_evidence:
        return []
    
    evidence_window_records = []
    
    for span_idx, evidence_span in enumerate(page_example.evidence_spans):
        # Extract evidence span information
        start_word_idx = evidence_span['page_start_word_idx']
        end_word_idx = evidence_span['page_end_word_idx']
        
        # Create windows using existing logic but on page-level tokens
        windows = create_evidence_windows(
            tokens=page_example.tokens,
            start_word_idx=start_word_idx,
            end_word_idx=end_word_idx,
            window_size=window_size,
            create_multiple=create_multiple
        )
        
        # Create a record for each window
        for window_idx, window in enumerate(windows):
            evidence_window_record = {
                'chart_id': page_example.chart_id,
                'page_number': page_example.page_number,
                'para_id': evidence_span['paragraph_id'],  # Original paragraph
                'window_text': window['text'],
                'evidence_text': evidence_span['evidence_text'],
                'dx_code': evidence_span['dx_code'],
                'dx_description': evidence_span['dx_description'],
                'evidence_id': evidence_span['evidence_id'],
                # Window metadata
                'window_type': window['type'],
                'window_index': window_idx,
                'evidence_position': window['evidence_position'],
                'window_word_count': len(window['text'].split()),
                'original_page_token_count': page_example.token_count,
                'evidence_span_index': span_idx,
                # Page-level metadata
                'paragraph_count_in_page': page_example.paragraph_count
            }
            evidence_window_records.append(evidence_window_record)
    
    return evidence_window_records


def create_evidence_windows(tokens: List[str], start_word_idx: int, end_word_idx: int,
                           window_size: int = 21, create_multiple: bool = True) -> List[Dict]:
    """
    Create multiple training windows around evidence (unchanged logic)
    """
    
    if start_word_idx == -1 or end_word_idx == -1:
        # Evidence position not found, return full text as fallback
        return [{
            'text': ' '.join(tokens),
            'type': 'full_text_fallback',
            'start_idx': 0,
            'end_idx': len(tokens),
            'evidence_position': 'unknown'
        }]
    
    evidence_word_count = end_word_idx - start_word_idx
    windows = []
    
    if create_multiple:
        # Window 1: Evidence at END (context before)
        window1_start = max(0, end_word_idx - window_size)
        window1_end = end_word_idx
        if window1_end - window1_start >= CONFIG.MIN_WINDOW_SIZE:
            windows.append({
                'text': ' '.join(tokens[window1_start:window1_end]),
                'type': 'evidence_at_end',
                'start_idx': window1_start,
                'end_idx': window1_end,
                'evidence_position': 'end'
            })
        
        # Window 2: Evidence in CENTER (balanced context)
        context_words = (window_size - evidence_word_count) // 2
        window2_start = max(0, start_word_idx - context_words)
        window2_end = min(len(tokens), end_word_idx + context_words)
        if window2_end - window2_start >= CONFIG.MIN_WINDOW_SIZE:
            windows.append({
                'text': ' '.join(tokens[window2_start:window2_end]),
                'type': 'evidence_centered',
                'start_idx': window2_start,
                'end_idx': window2_end,
                'evidence_position': 'center'
            })
        
        # Window 3: Evidence at START (context after)
        window3_start = start_word_idx
        window3_end = min(len(tokens), start_word_idx + window_size)
        if window3_end - window3_start >= CONFIG.MIN_WINDOW_SIZE:
            windows.append({
                'text': ' '.join(tokens[window3_start:window3_end]),
                'type': 'evidence_at_start',
                'start_idx': window3_start,
                'end_idx': window3_end,
                'evidence_position': 'start'
            })
    else:
        # Single centered window
        context_words = (window_size - evidence_word_count) // 2
        window_start = max(0, start_word_idx - context_words)
        window_end = min(len(tokens), end_word_idx + context_words)
        windows.append({
            'text': ' '.join(tokens[window_start:window_end]),
            'type': 'single_window',
            'start_idx': window_start,
            'end_idx': window_end,
            'evidence_position': 'center'
        })
    
    # Remove duplicates (can happen with short pages)
    unique_windows = []
    seen_texts = set()
    for w in windows:
        if w['text'] not in seen_texts:
            seen_texts.add(w['text'])
            unique_windows.append(w)
    
    return unique_windows


class PageLevelChartProcessor:
    """Processes individual charts using page-level BIO tagging"""
    
    def __init__(self, debug_mode: bool = False):
        self.parser = HOCRParser()
        self.bio_tagger = PageLevelBIOTagger(
            debug_mode=debug_mode,
            case_sensitive=CONFIG.CASE_SENSITIVE_MATCHING,
            fuzzy_threshold=CONFIG.FUZZY_MATCH_THRESHOLD
        )
        self.debug_mode = debug_mode
        self.logger = logging.getLogger(__name__)
    
    def process_chart(self, chart_id: str, hocr_content: str, 
                     evidence_list: List[Evidence]) -> Tuple[List[Dict], Dict, List[Dict]]:
        """
        Process single chart using page-level BIO tagging.
        
        Returns:
            - List of page-level BIO training examples (as dicts for serialization)
            - Statistics dictionary
            - List of evidence window records
        """
        
        stats = {
            'total_evidence': len(evidence_list),
            'matched_evidence': 0,
            'pages_processed': 0,
            'evidence_windows_created': 0,
            'total_evidence_spans': 0
        }
        
        evidence_window_records = []
        
        if self.debug_mode:
            print(f"\n{'='*80}")
            print(f"Processing Chart: {chart_id}")
            print(f"Evidence records: {len(evidence_list)}")
            print(f"Window size: {CONFIG.EVIDENCE_WINDOW_SIZE}")
            print(f"Create multiple windows: {CONFIG.CREATE_MULTIPLE_WINDOWS}")
            print(f"{'='*80}\n")
        
        if not evidence_list:
            self.logger.warning(f"No evidence for chart {chart_id}")
            return [], stats, evidence_window_records
        
        # Extract paragraphs from hOCR
        pages_structure = self.parser.extract_paragraphs_from_hocr(hocr_content, chart_id)
        
        if not pages_structure:
            self.logger.warning(f"No paragraphs extracted for chart {chart_id}")
            return [], stats, evidence_window_records
        
        # Process each page as a single example
        all_training_examples = []
        
        for page_number, page_structure in pages_structure.items():
            # Get evidence for this page
            page_evidence = [ev for ev in evidence_list if ev.page_number == page_number]
            
            if not page_structure.paragraphs:
                continue
            
            stats['pages_processed'] += 1
            
            if self.debug_mode and page_evidence:
                print(f"Processing page {page_number}:")
                print(f"  Paragraphs: {len(page_structure.paragraphs)}")
                print(f"  Evidence: {len(page_evidence)} items")
            
            # Process page with page-level BIO tagging
            page_example = self.bio_tagger.process_page(
                page_structure, page_evidence, chart_id
            )
            
            if page_example:
                # Convert to serializable format
                serializable_example = self._page_example_to_dict(page_example)
                all_training_examples.append(serializable_example)
                
                # Track evidence spans
                stats['total_evidence_spans'] += len(page_example.evidence_spans)
                
                # Create evidence windows from page-level example
                page_windows = create_evidence_windows_from_page_example(
                    page_example,
                    window_size=CONFIG.EVIDENCE_WINDOW_SIZE,
                    create_multiple=CONFIG.CREATE_MULTIPLE_WINDOWS
                )
                
                evidence_window_records.extend(page_windows)
                stats['evidence_windows_created'] += len(page_windows)
        
        # Calculate matched evidence
        matched_evidence_ids = set()
        for example_dict in all_training_examples:
            if example_dict['has_evidence']:
                for span in example_dict['evidence_spans']:
                    matched_evidence_ids.add(span['evidence_id'])
        
        stats['matched_evidence'] = len(matched_evidence_ids)
        stats['coverage_rate'] = stats['matched_evidence'] / stats['total_evidence'] if stats['total_evidence'] > 0 else 0
        
        if self.debug_mode:
            print(f"\n{'='*50}")
            print(f"RESULTS for {chart_id}:")
            print(f"  Page-level examples: {len(all_training_examples)}")
            print(f"  Total evidence spans: {stats['total_evidence_spans']}")
            print(f"  Evidence windows created: {stats['evidence_windows_created']}")
            print(f"  Coverage: {stats['matched_evidence']}/{stats['total_evidence']} "
                  f"({stats['coverage_rate']*100:.1f}%)")
            print(f"{'='*50}\n")
        
        return all_training_examples, stats, evidence_window_records
    
    def _page_example_to_dict(self, page_example: PageLevelBIOExample) -> Dict:
        """Convert PageLevelBIOExample to serializable dictionary"""
        return {
            'chart_id': page_example.chart_id,
            'page_number': page_example.page_number,
            'tokens': page_example.tokens,
            'bio_labels': page_example.bio_labels,
            'input_text': page_example.input_text,
            'evidence_spans': page_example.evidence_spans,
            'has_evidence': page_example.has_evidence,
            'token_count': page_example.token_count,
            'paragraph_boundaries': page_example.paragraph_boundaries,
            'paragraph_count': page_example.paragraph_count
        }


class PageLevelChartBatchProcessor:
    """Processes batches of charts in parallel workers with page-level processing"""
    
    def __init__(self, worker_id: int, debug_mode: bool = False):
        self.worker_id = worker_id
        self.chart_processor = PageLevelChartProcessor(debug_mode)
        self.ml_stats = MLStatistics()
        self.logger = logging.getLogger(__name__)
    
    def process_batch(self, chart_batch: List[str], gcs_bucket_name: str, 
                     batch_evidence_map: Dict[str, List[Dict]], 
                     output_file: str) -> Dict:
        """Process batch of charts and save results with page-level processing"""
        
        # Initialize GCS loader
        gcs_loader = GCSHOCRLoader(gcs_bucket_name)
        
        # Track statistics
        stats = {
            'charts_processed': 0,
            'training_examples': 0,
            'evidence_examples': 0,
            'negative_examples': 0,
            'failed_charts': 0,
            'evidence_windows_created': 0,
            'total_evidence_spans': 0,
            'pages_processed': 0
        }
        
        # Prepare evidence windows output file
        windows_dir = os.path.join(CONFIG.TEMP_DIR, "parallel_workers")
        os.makedirs(windows_dir, exist_ok=True)
        evidence_windows_file = os.path.join(windows_dir, f"evidence_windows_worker_{self.worker_id}.jsonl")
        
        # Process each chart
        with open(output_file, 'w') as f, open(evidence_windows_file, 'w') as ewf:
            for chart_id in chart_batch:
                try:
                    # Load hOCR content
                    hocr_content = gcs_loader.get_hocr_content(chart_id)
                    if not hocr_content:
                        self.logger.error(f"No hOCR content for {chart_id}")
                        stats['failed_charts'] += 1
                        continue
                    
                    # Get evidence dicts
                    evidence_dicts = batch_evidence_map.get(chart_id, [])
                    if not evidence_dicts:
                        self.logger.info(f"No evidence for {chart_id}, skipping")
                        continue
                    
                    # Reconstruct Evidence objects
                    evidence_list = [
                        Evidence(**ev_dict) for ev_dict in evidence_dicts
                    ]
                    
                    # Process chart with page-level processing
                    page_examples, chart_stats, evidence_window_records = self.chart_processor.process_chart(
                        chart_id, hocr_content, evidence_list
                    )
                    
                    # Update statistics
                    stats['charts_processed'] += 1
                    stats['training_examples'] += len(page_examples)
                    stats['evidence_windows_created'] += chart_stats['evidence_windows_created']
                    stats['total_evidence_spans'] += chart_stats['total_evidence_spans']
                    stats['pages_processed'] += chart_stats['pages_processed']
                    
                    for example in page_examples:
                        if example['has_evidence']:
                            stats['evidence_examples'] += 1
                        else:
                            stats['negative_examples'] += 1
                    
                    # Update ML statistics (adapted for page-level)
                    self._update_ml_statistics_page_level(page_examples, evidence_list, chart_id, chart_stats)
                    
                    # Serialize page-level training examples
                    for example in page_examples:
                        f.write(json.dumps(example) + '\n')
                    
                    # Write evidence window records
                    for record in evidence_window_records:
                        ewf.write(json.dumps(record) + '\n')
                
                except Exception as e:
                    self.logger.error(f"Failed to process {chart_id}: {e}")
                    import traceback
                    traceback.print_exc()
                    stats['failed_charts'] += 1
                
                finally:
                    # Clean up downloaded file
                    gcs_loader.delete_hocr_file(chart_id)
        
        # Add ML statistics
        stats['ml_statistics'] = self.ml_stats.get_worker_serializable_stats()
        
        self.logger.info(f"Worker {self.worker_id}: Created {stats['evidence_windows_created']} evidence windows from {stats['total_evidence_spans']} evidence spans")
        
        return stats
    
    def _update_ml_statistics_page_level(self, page_examples: List[Dict], 
                                        evidence_list: List[Evidence], chart_id: str,
                                        chart_stats: Dict):
        """Update ML statistics for page-level examples"""
        
        # Track evidence coverage
        for evidence in evidence_list:
            self.ml_stats.record_evidence_seen(evidence.evidence_id)
        
        # Collect matched evidence IDs from all page examples
        matched_evidence_ids = set()
        for example in page_examples:
            if example['has_evidence']:
                for span in example['evidence_spans']:
                    matched_evidence_ids.add(span['evidence_id'])
        
        for evidence_id in matched_evidence_ids:
            self.ml_stats.record_evidence_mapped(evidence_id)
        
        # Track training examples (adapted for page-level)
        for example in page_examples:
            self.ml_stats.add_training_example(
                example['bio_labels'], 
                len(example['tokens']),
                # Use first evidence_id if available
                example['evidence_spans'][0]['evidence_id'] if example['evidence_spans'] else None
            )
            
            # Track unique dx_codes from this page
            for span in example['evidence_spans']:
                self.ml_stats.add_triplet_pair(span['dx_code'])
        
        self.ml_stats.increment_charts_processed()
        
        # Log coverage
        if evidence_list:
            coverage = chart_stats.get('coverage_rate', 0) * 100
            self.logger.info(f"Chart {chart_id}: Coverage = {coverage:.1f}% ({len(page_examples)} pages)")


# Module-level worker function for multiprocessing
def process_chart_batch_worker(chart_batch: List[str], 
                              gcs_bucket_name: str,
                              batch_evidence_map: Dict[str, List[Dict]], 
                              output_file: str,
                              worker_id: int) -> Dict:
    """Worker function for parallel processing with page-level BIO tagging"""
    
    # Configure logging
    logging.basicConfig(level=CONFIG.LOG_LEVEL, format=CONFIG.LOG_FORMAT)
    
    # Enable debug mode for small batches
    debug_mode = len(chart_batch) <= 2
    
    processor = PageLevelChartBatchProcessor(worker_id, debug_mode)
    return processor.process_batch(chart_batch, gcs_bucket_name, batch_evidence_map, output_file)
