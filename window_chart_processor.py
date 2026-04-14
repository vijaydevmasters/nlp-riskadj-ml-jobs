"""
Window Chart Processing Services

Processes charts to generate evidence windows only (no BIO tagging).
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from rapidfuzz import fuzz

from config import CONFIG
from gcs_loader import GCSHOCRLoader
from hocr_parser import HOCRParser
from window_statistics import WindowStatistics


@dataclass
class Evidence:
    """Evidence record - recreated from dict in worker process"""
    text: str
    dx_code: str
    dx_description: str
    page_number: int
    chart_id: str
    evidence_id: str


class EvidenceWindowMatcher:
    """Service for matching evidence in text using fuzzy matching"""
    
    def __init__(self, fuzzy_threshold: float = None, case_sensitive: bool = False):
        self.fuzzy_threshold = fuzzy_threshold or CONFIG.FUZZY_MATCH_THRESHOLD
        self.case_sensitive = case_sensitive or CONFIG.CASE_SENSITIVE_MATCHING
        self.logger = logging.getLogger(__name__)
    
    def find_evidence_in_text(self, evidence_text: str, target_text: str) -> Tuple[bool, int, int]:
        """
        Find if evidence appears in target text using sliding window.
        
        Returns:
            - (True, start_pos, end_pos) if found
            - (False, -1, -1) if not found
        """
        
        evidence_cmp = evidence_text.lower() if not self.case_sensitive else evidence_text
        target_cmp = target_text.lower() if not self.case_sensitive else target_text
        
        evidence_len = len(evidence_cmp)
        target_len = len(target_cmp)
        
        if evidence_len > target_len:
            return False, -1, -1
        
        # Sliding window of exact evidence length
        best_score = 0
        best_pos = -1
        
        for i in range(target_len - evidence_len + 1):
            window = target_cmp[i:i + evidence_len]
            score = fuzz.ratio(evidence_cmp, window) / 100.0
            
            if score > best_score:
                best_score = score
                best_pos = i
            
            # Early exit if we found a match
            if score >= self.fuzzy_threshold:
                return True, i, i + evidence_len
        
        return False, -1, -1
    
    def find_evidence_word_positions(self, evidence_text: str, paragraph_words: List[str], 
                                   paragraph_text: str) -> Tuple[bool, int, int]:
        """
        Find evidence position in terms of word indices.
        
        Returns:
            - (True, start_word_idx, end_word_idx) if found
            - (False, -1, -1) if not found
        """
        found, char_start, char_end = self.find_evidence_in_text(evidence_text, paragraph_text)
        
        if not found:
            return False, -1, -1
        
        # Map character positions to word indices
        current_char_pos = 0
        start_word_idx = -1
        end_word_idx = -1
        
        for i, word in enumerate(paragraph_words):
            word_start = paragraph_text.find(word, current_char_pos)
            if word_start == -1:
                continue
                
            word_end = word_start + len(word)
            
            # Check if this word is part of the evidence
            if start_word_idx == -1 and word_end > char_start:
                start_word_idx = i
            
            if word_start < char_end:
                end_word_idx = i + 1
            
            current_char_pos = word_end
        
        return True, start_word_idx, end_word_idx


class EvidenceWindowCreator:
    """Service for creating evidence windows around matched text"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def create_evidence_windows(self, tokens: List[str], start_word_idx: int, end_word_idx: int,
                               window_size: int = 21, create_multiple: bool = True) -> List[Dict]:
        """
        Create multiple training windows around evidence.
        
        Returns list of window dictionaries with text and metadata.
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
        
        # Remove duplicates (can happen with short paragraphs)
        unique_windows = []
        seen_texts = set()
        for w in windows:
            if w['text'] not in seen_texts:
                seen_texts.add(w['text'])
                unique_windows.append(w)
        
        return unique_windows


class WindowChartProcessor:
    """Processes individual charts for evidence windows only"""
    
    def __init__(self, worker_id: int = 0, debug_mode: bool = False):
        self.worker_id = worker_id
        self.debug_mode = debug_mode
        self.parser = HOCRParser()
        self.matcher = EvidenceWindowMatcher()
        self.window_creator = EvidenceWindowCreator()
        self.logger = logging.getLogger(__name__)
    
    def process_chart_for_windows(self, chart_id: str, hocr_content: str, 
                                 evidence_list: List[Evidence]) -> Tuple[List[Dict], Dict]:
        """
        Process single chart to create evidence windows only.
        
        Returns:
            - List of evidence window records
            - Statistics dictionary
        """
        
        stats = {
            'total_evidence': len(evidence_list),
            'matched_evidence': 0,
            'pages_processed': 0,
            'evidence_windows_created': 0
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
            return evidence_window_records, stats
        
        # Extract paragraphs from hOCR
        pages_structure = self.parser.extract_paragraphs_from_hocr(hocr_content, chart_id)
        
        if not pages_structure:
            self.logger.warning(f"No paragraphs extracted for chart {chart_id}")
            return evidence_window_records, stats
        
        # Process each page
        matched_evidence_ids = set()
        
        for page_number, page_structure in pages_structure.items():
            # Get evidence for this page
            page_evidence = [ev for ev in evidence_list if ev.page_number == page_number]
            
            if not page_evidence:
                continue
            
            stats['pages_processed'] += 1
            
            if self.debug_mode and page_evidence:
                print(f"Processing page {page_number}:")
                print(f"  Paragraphs: {len(page_structure.paragraphs)}")
                print(f"  Evidence: {len(page_evidence)} items")
            
            # Process each evidence item against each paragraph
            for evidence in page_evidence:
                for para in page_structure.paragraphs:
                    # Check if evidence appears in paragraph
                    found, start_word_idx, end_word_idx = self.matcher.find_evidence_word_positions(
                        evidence.text, [w.text for w in para.words], para.text
                    )
                    
                    if found:
                        matched_evidence_ids.add(evidence.evidence_id)
                        
                        # Create evidence windows
                        windows = self.window_creator.create_evidence_windows(
                            tokens=[w.text for w in para.words],
                            start_word_idx=start_word_idx,
                            end_word_idx=end_word_idx,
                            window_size=CONFIG.EVIDENCE_WINDOW_SIZE,
                            create_multiple=CONFIG.CREATE_MULTIPLE_WINDOWS
                        )
                        
                        # Create window records
                        for window_idx, window in enumerate(windows):
                            evidence_window_record = {
                                'chart_id': chart_id,
                                'page_number': page_number,
                                'para_id': para.para_id,
                                'window_text': window['text'],
                                'evidence_text': evidence.text,
                                'dx_code': evidence.dx_code,
                                'dx_description': evidence.dx_description,
                                'evidence_id': evidence.evidence_id,
                                # Window metadata
                                'window_type': window['type'],
                                'window_index': window_idx,
                                'evidence_position': window['evidence_position'],
                                'window_word_count': len(window['text'].split()),
                                'original_para_word_count': len([w.text for w in para.words])
                            }
                            evidence_window_records.append(evidence_window_record)
                            stats['evidence_windows_created'] += 1
        
        # Calculate matched evidence
        stats['matched_evidence'] = len(matched_evidence_ids)
        stats['coverage_rate'] = stats['matched_evidence'] / stats['total_evidence'] if stats['total_evidence'] > 0 else 0
        
        if self.debug_mode:
            print(f"\n{'='*50}")
            print(f"RESULTS for {chart_id}:")
            print(f"  Evidence windows created: {stats['evidence_windows_created']}")
            print(f"  Coverage: {stats['matched_evidence']}/{stats['total_evidence']} "
                  f"({stats['coverage_rate']*100:.1f}%)")
            print(f"{'='*50}\n")
        
        return evidence_window_records, stats
    
    def process_window_batch(self, chart_batch: List[str], gcs_bucket_name: str, 
                            batch_evidence_map: Dict[str, List[Dict]], 
                            output_file: str) -> Dict:
        """Process batch of charts for evidence windows"""
        
        # Initialize GCS loader
        gcs_loader = GCSHOCRLoader(gcs_bucket_name)
        
        # Track statistics
        stats = {
            'charts_processed': 0,
            'evidence_windows_created': 0,
            'failed_charts': 0,
            # Charts where hOCR file was found in GCS but none of the
            # evidence items could be fuzzy-matched to the hOCR text.
            'no_fuzzy_match_charts': []
        }
        
        # Process each chart
        with open(output_file, 'w') as f:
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
                    evidence_list = [Evidence(**ev_dict) for ev_dict in evidence_dicts]
                    
                    # Process chart for windows
                    evidence_window_records, chart_stats = self.process_chart_for_windows(
                        chart_id, hocr_content, evidence_list
                    )
                    
                    # Update statistics
                    stats['charts_processed'] += 1
                    stats['evidence_windows_created'] += chart_stats['evidence_windows_created']
                    
                    # Track charts with hOCR in GCS but zero fuzzy matches
                    if chart_stats['evidence_windows_created'] == 0:
                        stats['no_fuzzy_match_charts'].append(chart_id)
                        self.logger.debug(
                            f"Chart {chart_id}: hOCR found but 0 evidence windows "
                            f"(0/{chart_stats['total_evidence']} evidence items matched)"
                        )
                    
                    # Write evidence window records
                    for record in evidence_window_records:
                        f.write(json.dumps(record) + '\n')
                
                except Exception as e:
                    self.logger.error(f"Failed to process {chart_id}: {e}")
                    import traceback
                    traceback.print_exc()
                    stats['failed_charts'] += 1
                
                finally:
                    # Clean up downloaded file
                    gcs_loader.delete_hocr_file(chart_id)
        
        no_match_count = len(stats['no_fuzzy_match_charts'])
        self.logger.info(
            f"Worker {self.worker_id}: Created {stats['evidence_windows_created']} evidence windows "
            f"({no_match_count} charts had hOCR but no fuzzy matches)"
        )
        
        return stats
