"""
Page-Level BIO Tagging with Paragraph-Level Evidence Matching

Maintains existing paragraph-level evidence matching accuracy while creating
page-level training examples for BioClinical-ModernBERT's long context capabilities.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

from rapidfuzz import fuzz

from hocr_parser import PageStructure, Paragraph


@dataclass
class PageLevelBIOExample:
    """Page-level BIO training example with paragraph metadata"""
    chart_id: str
    page_number: int
    tokens: List[str]
    bio_labels: List[str]
    input_text: str
    
    # Evidence tracking
    evidence_spans: List[Dict]  # List of evidence spans with metadata
    has_evidence: bool = False
    token_count: int = 0
    
    # Paragraph metadata for analysis
    paragraph_boundaries: List[Dict] = None  # Start/end positions of each paragraph
    paragraph_count: int = 0


class PageLevelEvidenceMatcher:
    """Maintains paragraph-level matching but tracks page-level positions"""
    
    def __init__(self, fuzzy_threshold: float, case_sensitive: bool):
        self.fuzzy_threshold = fuzzy_threshold
        self.case_sensitive = case_sensitive
        self.logger = logging.getLogger(__name__)
    
    def find_evidence_in_paragraph(self, evidence_text: str, paragraph: Paragraph) -> Tuple[bool, int, int]:
        """Find evidence within a single paragraph (unchanged logic)"""
        evidence_cmp = evidence_text.lower() if not self.case_sensitive else evidence_text
        para_cmp = paragraph.text.lower() if not self.case_sensitive else paragraph.text
        
        evidence_len = len(evidence_cmp)
        para_len = len(para_cmp)
        
        if evidence_len > para_len:
            return False, -1, -1
        
        best_score = 0
        best_pos = -1
        
        for i in range(para_len - evidence_len + 1):
            window = para_cmp[i:i + evidence_len]
            score = fuzz.ratio(evidence_cmp, window) / 100.0
            
            if score > best_score:
                best_score = score
                best_pos = i
            
            if score >= self.fuzzy_threshold:
                return True, i, i + evidence_len
        
        return False, -1, -1
    
    def create_paragraph_bio_tags(self, tokens: List[str], evidence_text: str, 
                                 paragraph_text: str, evidence_pos: int) -> List[str]:
        """Create BIO tags for paragraph (unchanged logic)"""
        bio_tags = ['O'] * len(tokens)
        
        evidence_cmp = evidence_text.lower() if not self.case_sensitive else evidence_text
        para_cmp = paragraph_text.lower() if not self.case_sensitive else paragraph_text
        
        evidence_start = evidence_pos
        evidence_end = evidence_pos + len(evidence_cmp)
        
        current_pos = 0
        first_tagged = True
        
        for i, token in enumerate(tokens):
            token_cmp = token.lower() if not self.case_sensitive else token
            token_start = para_cmp.find(token_cmp, current_pos)
            
            if token_start != -1:
                token_end = token_start + len(token)
                
                if token_start < evidence_end and token_end > evidence_start:
                    bio_tags[i] = 'B-EVIDENCE' if first_tagged else 'I-EVIDENCE'
                    first_tagged = False
                
                current_pos = token_end
        
        return bio_tags


class PageLevelBIOTagger:
    """Page-level BIO tagger that preserves paragraph-level evidence matching"""
    
    def __init__(self, debug_mode: bool = False, case_sensitive: bool = False,
                 fuzzy_threshold: float = 0.9):
        self.debug_mode = debug_mode
        self.fuzzy_threshold = fuzzy_threshold
        self.case_sensitive = case_sensitive
        self.matcher = PageLevelEvidenceMatcher(fuzzy_threshold, case_sensitive)
        self.logger = logging.getLogger(__name__)
    
    def process_page(self, page_structure: PageStructure, page_evidence: List, 
                     chart_id: str) -> Optional[PageLevelBIOExample]:
        """
        Process entire page using paragraph-level matching but creating page-level example
        """
        
        if self.debug_mode:
            self.logger.info(f"Processing page {page_structure.page_number} with "
                           f"{len(page_evidence)} evidence items and "
                           f"{len(page_structure.paragraphs)} paragraphs")
        
        if not page_structure.paragraphs:
            return None
        
        # Step 1: Process each paragraph individually for evidence matching
        paragraph_results = []
        for para in page_structure.paragraphs:
            para_result = self._process_single_paragraph(para, page_evidence)
            paragraph_results.append(para_result)
        
        # Step 2: Combine paragraphs into page-level sequence
        page_example = self._combine_paragraphs_to_page(
            paragraph_results, page_structure, chart_id
        )
        
        if self.debug_mode and page_example:
            evidence_count = len(page_example.evidence_spans)
            self.logger.info(f"Created page-level example: {page_example.token_count} tokens, "
                           f"{evidence_count} evidence spans, {page_example.paragraph_count} paragraphs")
        
        return page_example
    
    def _process_single_paragraph(self, paragraph: Paragraph, page_evidence: List) -> Dict:
        """Process single paragraph with evidence matching (preserves existing logic)"""
        tokens = [word.text for word in paragraph.words]
        bio_labels = ['O'] * len(tokens)
        matched_evidence = []
        
        # Apply existing paragraph-level evidence matching
        for evidence in page_evidence:
            found, char_start, char_end = self.matcher.find_evidence_in_paragraph(
                evidence.text, paragraph
            )
            
            if found:
                # Create BIO tags for this evidence
                evidence_bio_tags = self.matcher.create_paragraph_bio_tags(
                    tokens, evidence.text, paragraph.text, char_start
                )
                
                # Merge with existing BIO labels (handle multiple evidence in same paragraph)
                for i, label in enumerate(evidence_bio_tags):
                    if label != 'O':
                        if bio_labels[i] == 'O':
                            bio_labels[i] = label
                        elif bio_labels[i] == 'I-EVIDENCE' and label == 'B-EVIDENCE':
                            # Keep existing I-EVIDENCE to maintain sequence
                            pass
                
                # Track evidence metadata
                matched_evidence.append({
                    'evidence_text': evidence.text,
                    'dx_code': evidence.dx_code,
                    'dx_description': evidence.dx_description,
                    'evidence_id': evidence.evidence_id,
                    'char_start': char_start,
                    'char_end': char_end,
                    'paragraph_id': paragraph.para_id
                })
        
        return {
            'paragraph': paragraph,
            'tokens': tokens,
            'bio_labels': bio_labels,
            'matched_evidence': matched_evidence,
            'has_evidence': len(matched_evidence) > 0
        }
    
    def _combine_paragraphs_to_page(self, paragraph_results: List[Dict], 
                                   page_structure: PageStructure, chart_id: str) -> Optional[PageLevelBIOExample]:
        """Combine paragraph results into single page-level example"""
        
        if not paragraph_results:
            return None
        
        page_tokens = []
        page_bio_labels = []
        paragraph_boundaries = []
        all_evidence_spans = []
        page_has_evidence = False
        
        for para_idx, para_result in enumerate(paragraph_results):
            # Track paragraph boundary
            para_start = len(page_tokens)
            
            # Add paragraph separator if not first paragraph
            if para_idx > 0:
                page_tokens.append("[SEP]")
                page_bio_labels.append("O")
            
            # Add paragraph tokens and labels
            para_tokens = para_result['tokens']
            para_bio_labels = para_result['bio_labels']
            
            page_tokens.extend(para_tokens)
            page_bio_labels.extend(para_bio_labels)
            
            para_end = len(page_tokens)
            
            # Record paragraph boundary
            paragraph_boundaries.append({
                'paragraph_id': para_result['paragraph'].para_id,
                'start_token_idx': para_start,
                'end_token_idx': para_end,
                'original_token_count': len(para_tokens),
                'has_evidence': para_result['has_evidence']
            })
            
            # Convert paragraph-level evidence spans to page-level positions
            for evidence in para_result['matched_evidence']:
                # Calculate word-level positions within paragraph
                word_start_idx, word_end_idx = self._find_evidence_word_positions(
                    evidence['evidence_text'], para_tokens, para_result['paragraph'].text
                )
                
                if word_start_idx != -1:
                    # Convert to page-level positions
                    page_word_start = para_start + word_start_idx
                    page_word_end = para_start + word_end_idx
                    
                    all_evidence_spans.append({
                        'evidence_text': evidence['evidence_text'],
                        'dx_code': evidence['dx_code'],
                        'dx_description': evidence['dx_description'],
                        'evidence_id': evidence['evidence_id'],
                        'page_start_word_idx': page_word_start,
                        'page_end_word_idx': page_word_end,
                        'paragraph_id': evidence['paragraph_id'],
                        'original_para_start': word_start_idx,
                        'original_para_end': word_end_idx
                    })
                    
                    page_has_evidence = True
        
        # Create page text
        page_text = self._reconstruct_page_text(page_tokens)
        
        return PageLevelBIOExample(
            chart_id=chart_id,
            page_number=page_structure.page_number,
            tokens=page_tokens,
            bio_labels=page_bio_labels,
            input_text=page_text,
            evidence_spans=all_evidence_spans,
            has_evidence=page_has_evidence,
            token_count=len(page_tokens),
            paragraph_boundaries=paragraph_boundaries,
            paragraph_count=len(paragraph_results)
        )
    
    def _find_evidence_word_positions(self, evidence_text: str, tokens: List[str], 
                                     paragraph_text: str) -> Tuple[int, int]:
        """Find word-level positions of evidence within paragraph tokens"""
        # Use same logic as original but return word indices
        found, char_start, char_end = self.matcher.find_evidence_in_paragraph(
            evidence_text, type('MockParagraph', (), {'text': paragraph_text})()
        )
        
        if not found:
            return -1, -1
        
        # Map character positions to word indices
        current_char_pos = 0
        start_word_idx = -1
        end_word_idx = -1
        
        for i, token in enumerate(tokens):
            token_start = paragraph_text.find(token, current_char_pos)
            if token_start == -1:
                continue
                
            token_end = token_start + len(token)
            
            # Check if this token is part of the evidence
            if start_word_idx == -1 and token_end > char_start:
                start_word_idx = i
            
            if token_start < char_end:
                end_word_idx = i + 1
            
            current_char_pos = token_end
        
        return start_word_idx, end_word_idx
    
    def _reconstruct_page_text(self, tokens: List[str]) -> str:
        """Reconstruct readable page text from tokens"""
        # Simple reconstruction - could be improved with better spacing logic
        text_parts = []
        for token in tokens:
            if token == "[SEP]":
                text_parts.append("\n\n")  # Paragraph separator
            else:
                text_parts.append(token)
        
        return " ".join(text_parts).replace(" \n\n ", "\n\n")
