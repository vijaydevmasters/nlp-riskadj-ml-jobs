"""
BIO Tagging Services

Paragraph-level BIO tagging with fuzzy text matching and evidence position extraction.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

from rapidfuzz import fuzz

from hocr_parser import PageStructure, Paragraph


@dataclass
class BIOExample:
    """BIO training example"""
    chart_id: str
    page_number: int
    para_id: str
    para_idx: int
    tokens: List[str]
    bio_labels: List[str]
    input_text: str
    evidence_dx_code: Optional[str] = None
    evidence_dx_description: Optional[str] = None
    evidence_text: Optional[str] = None
    evidence_id: Optional[str] = None
    has_evidence: bool = False
    token_count: int = 0
    # New fields for window creation
    evidence_start_word_idx: int = -1
    evidence_end_word_idx: int = -1


class EvidenceMatcher:
    """Matches evidence using sliding window with fuzz.ratio"""
    
    def __init__(self, fuzzy_threshold: float, case_sensitive: bool):
        self.fuzzy_threshold = fuzzy_threshold
        self.case_sensitive = case_sensitive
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
    
    def find_evidence_word_positions(self, evidence_text: str, paragraph: Paragraph) -> Tuple[bool, int, int]:
        """
        Find evidence position in terms of word indices.
        
        Returns:
            - (True, start_word_idx, end_word_idx) if found
            - (False, -1, -1) if not found
        """
        found, char_start, char_end = self.find_evidence_in_text(evidence_text, paragraph.text)
        
        if not found:
            return False, -1, -1
        
        # Map character positions to word indices
        words = [w.text for w in paragraph.words]
        current_char_pos = 0
        start_word_idx = -1
        end_word_idx = -1
        
        for i, word in enumerate(words):
            word_start = paragraph.text.find(word, current_char_pos)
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
    
    def create_bio_tags_from_position(self, tokens: List[str], evidence_text: str, 
                                     paragraph_text: str, evidence_pos: int) -> List[str]:
        """
        Create BIO tags given the position where evidence was found.
        """
        
        bio_tags = ['O'] * len(tokens)
        
        evidence_cmp = evidence_text.lower() if not self.case_sensitive else evidence_text
        para_cmp = paragraph_text.lower() if not self.case_sensitive else paragraph_text
        
        evidence_start = evidence_pos
        evidence_end = evidence_pos + len(evidence_cmp)
        
        # Map character positions to tokens
        current_pos = 0
        first_tagged = True
        
        for i, token in enumerate(tokens):
            token_cmp = token.lower() if not self.case_sensitive else token
            token_start = para_cmp.find(token_cmp, current_pos)
            
            if token_start != -1:
                token_end = token_start + len(token)
                
                # Check if token overlaps with evidence span
                if token_start < evidence_end and token_end > evidence_start:
                    bio_tags[i] = 'B-EVIDENCE' if first_tagged else 'I-EVIDENCE'
                    first_tagged = False
                
                current_pos = token_end
        
        return bio_tags


class EvidenceCentricBIOTagger:
    """Paragraph-level BIO tagging with evidence position tracking"""
    
    def __init__(self, debug_mode: bool = False, case_sensitive: bool = False,
                 fuzzy_threshold: float = 0.9):
        self.debug_mode = debug_mode
        self.fuzzy_threshold = fuzzy_threshold
        self.case_sensitive = case_sensitive
        self.matcher = EvidenceMatcher(fuzzy_threshold, case_sensitive)
        self.logger = logging.getLogger(__name__)
    
    def process_page(self, page_structure: PageStructure, page_evidence: List, 
                     chart_id: str) -> List[BIOExample]:
        """
        Process page using paragraph-level matching with word position tracking.
        """
        
        if self.debug_mode:
            self.logger.info(f"Processing page {page_structure.page_number} with "
                           f"{len(page_evidence)} evidence items and "
                           f"{len(page_structure.paragraphs)} paragraphs")
        
        training_examples = []
        matched_paragraph_ids = set()
        
        # Process each evidence item
        for evidence in page_evidence:
            paragraph_matches = 0
            
            # Check each paragraph
            for para in page_structure.paragraphs:
                found, char_start, char_end = self.matcher.find_evidence_in_text(evidence.text, para.text)
                
                if found:
                    # Extract tokens from paragraph words
                    tokens = [word.text for word in para.words]
                    
                    # Create BIO tags based on where evidence was found
                    bio_labels = self.matcher.create_bio_tags_from_position(
                        tokens, evidence.text, para.text, char_start
                    )
                    
                    # Find word positions for window creation
                    _, word_start_idx, word_end_idx = self.matcher.find_evidence_word_positions(
                        evidence.text, para
                    )
                    
                    # Create positive example with word positions
                    example = BIOExample(
                        chart_id=chart_id,
                        page_number=para.page_number,
                        para_id=para.para_id,
                        para_idx=self._get_para_idx(para),
                        tokens=tokens,
                        bio_labels=bio_labels,
                        input_text=para.text,
                        evidence_dx_code=evidence.dx_code,
                        evidence_dx_description=evidence.dx_description,
                        evidence_text=evidence.text,
                        evidence_id=evidence.evidence_id,
                        has_evidence=True,
                        token_count=len(tokens),
                        evidence_start_word_idx=word_start_idx,
                        evidence_end_word_idx=word_end_idx
                    )
                    
                    training_examples.append(example)
                    matched_paragraph_ids.add(para.para_id)
                    paragraph_matches += 1
            
            if self.debug_mode:
                if paragraph_matches > 0:
                    self.logger.info(f"Evidence (DX: {evidence.dx_code}) matched in "
                                   f"{paragraph_matches} paragraph(s)")
                else:
                    self.logger.warning(f"Evidence (DX: {evidence.dx_code}) not matched in any paragraph")
        
        # Create negative examples for unmatched paragraphs
        for para in page_structure.paragraphs:
            if para.para_id not in matched_paragraph_ids:
                tokens = [word.text for word in para.words]
                
                example = BIOExample(
                    chart_id=chart_id,
                    page_number=para.page_number,
                    para_id=para.para_id,
                    para_idx=self._get_para_idx(para),
                    tokens=tokens,
                    bio_labels=['O'] * len(tokens),
                    input_text=para.text,
                    evidence_dx_code=None,
                    evidence_dx_description=None,
                    evidence_text=None,
                    evidence_id=None,
                    has_evidence=False,
                    token_count=len(tokens),
                    evidence_start_word_idx=-1,
                    evidence_end_word_idx=-1
                )
                
                training_examples.append(example)
        
        if self.debug_mode:
            positive_count = sum(1 for ex in training_examples if ex.has_evidence)
            self.logger.info(f"Created {len(training_examples)} examples "
                           f"({positive_count} positive, {len(training_examples) - positive_count} negative)")
        
        return training_examples
    
    def _get_para_idx(self, paragraph: Paragraph) -> int:
        """Extract paragraph index from para_id"""
        try:
            if 'para_' in paragraph.para_id:
                return int(paragraph.para_id.split('para_')[-1])
            elif 'par_' in paragraph.para_id:
                parts = paragraph.para_id.split('_')
                return int(parts[-1])
            else:
                return 0
        except:
            return 0
