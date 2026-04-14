"""
LangGraph Full Pipeline Evaluation Script (Through Node 5: LLM-as-Judge)

Evaluates the LangGraph pipeline through Node 5 (LLM-as-Judge validation + Hybrid Search)
against ground truth evidence with focus on RECALL.

Pipeline Stages Evaluated:
1. Node 1: Parse hOCR into pages/paragraphs
2. Node 2: Classify paragraphs into 3 buckets (DIAGNOSIS, SUPPORT, OTHER)
3. Node 3: MEAT/TAMPER Correlation (match support paragraphs to diagnoses)
4. Node 4: Extract overlapping spans + Hybrid Search from PostgreSQL
5. Node 5: LLM-as-Judge Validation (validates spans against CMS-HCC/RxHCC codes)

Ground Truth: Paragraphs that contain evidence text (matched via fuzzy matching)
Predictions: Paragraphs that have at least one VALIDATED span after Node 5

Metrics Focus: Recall (TP / (TP + FN)) - How many ground truth paragraphs have validated evidence?

Note: Diagnoses that are NOT CMS-HCC or RxHCC codes will be filtered out at Node 5.
This evaluation measures end-to-end pipeline recall, not just classification recall.

Key Features:
- Page count threshold filtering (e.g., only charts with <= 15 pages)
- Fuzzy matching with cascading thresholds for ground truth matching
- Full pipeline execution through Node 5
- Per-chart and overall recall metrics
- Detailed logging of missed evidence (False Negatives)
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional, Any
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from rapidfuzz import fuzz
from tqdm import tqdm
import unicodedata
import re

from config import CONFIG
from csv_loader import EvidenceDataLoader, Evidence
from gcs_loader import GCSHOCRLoader, get_validated_chart_list
from hocr_parser import HOCRParser, Paragraph, PageStructure

# Import LangGraph components for full pipeline (Nodes 1-5)
from inference_langgraph import (
    get_gemini_client,
    _get_page_context,
    _classify_paragraph_three_buckets,
    _correlate_diagnosis_with_meat_tamper,
    _create_windows_with_overlap,
    _validate_span_with_llm,
    ParagraphCategory,
    ClassifiedParagraph,
    SupportParagraph,
    EvidenceSpan
)
from code_mapper_postgres import CodeMapperPostgres


# ============================================================================
# Data Classes for Evaluation Results
# ============================================================================

@dataclass
class ParagraphEvaluation:
    """Evaluation result for a single paragraph"""
    para_id: str
    page_number: int
    text_preview: str  # First 100 chars
    is_ground_truth: bool  # Contains evidence
    is_predicted: bool  # Classified as DIAGNOSIS
    bucket: str  # "diagnosis", "support", or "other"
    matched_evidence_ids: List[str] = field(default_factory=list)
    classification_reasoning: str = ""


@dataclass
class ChartMetrics:
    """Metrics for a single chart"""
    chart_id: str
    num_pages: int
    total_paragraphs: int
    total_evidence: int
    matched_evidence: int  # Evidence found in paragraphs
    
    # Classification counts by bucket (Node 2)
    diagnosis_count: int = 0
    support_count: int = 0
    other_count: int = 0
    
    # Node 3: MEAT/TAMPER correlation
    diagnoses_with_support: int = 0
    diagnoses_without_support: int = 0
    
    # Node 4: Span extraction
    total_spans: int = 0
    
    # Node 5: LLM-as-Judge validation
    validated_spans: int = 0
    rejected_spans: int = 0
    unique_validated_para_ids: int = 0  # Unique paragraphs with at least one validated span
    
    # PARAGRAPH-LEVEL Recall metrics (based on validated paragraphs after Node 5)
    para_true_positives: int = 0  # Ground truth paragraphs with at least one validated span
    para_false_negatives: int = 0  # Ground truth paragraphs with NO validated spans
    para_recall: float = 0.0
    
    # SPAN MATCH Recall metrics (evidence text matched to validated span on same page)
    span_match_true_positives: int = 0  # Ground truth evidence that found a matching span (text match on same page)
    span_match_false_negatives: int = 0  # Ground truth evidence that found NO matching span
    span_match_recall: float = 0.0
    
    # EVIDENCE-LEVEL Recall metrics (text match + DX code match)
    evidence_true_positives: int = 0  # Ground truth evidence where text matched AND DX code matched
    evidence_false_negatives: int = 0  # Ground truth evidence where text matched but DX code mismatched, or no text match
    evidence_recall: float = 0.0
    
    # Legacy aliases for backward compatibility
    @property
    def true_positives(self) -> int:
        return self.para_true_positives
    
    @property
    def false_negatives(self) -> int:
        return self.para_false_negatives
    
    @property
    def recall(self) -> float:
        return self.para_recall
    
    # Details
    paragraph_evaluations: List[ParagraphEvaluation] = field(default_factory=list)
    missed_evidence: List[Dict[str, Any]] = field(default_factory=list)  # Paragraph-level FN details
    missed_evidence_codes: List[Dict[str, Any]] = field(default_factory=list)  # Evidence-level FN details
    
    def calculate_metrics(self):
        """Calculate recall from TP/FN for both paragraph and evidence levels"""
        # Paragraph-level Recall = TP / (TP + FN)
        if self.para_true_positives + self.para_false_negatives > 0:
            self.para_recall = self.para_true_positives / (self.para_true_positives + self.para_false_negatives)
        else:
            self.para_recall = 0.0
        
        # Span Match Recall = TP / (TP + FN)
        if self.span_match_true_positives + self.span_match_false_negatives > 0:
            self.span_match_recall = self.span_match_true_positives / (self.span_match_true_positives + self.span_match_false_negatives)
        else:
            self.span_match_recall = 0.0
        
        # Evidence-level Recall (DX code match) = TP / (TP + FN)
        if self.evidence_true_positives + self.evidence_false_negatives > 0:
            self.evidence_recall = self.evidence_true_positives / (self.evidence_true_positives + self.evidence_false_negatives)
        else:
            self.evidence_recall = 0.0


@dataclass
class OverallMetrics:
    """Aggregated metrics across all charts"""
    total_charts: int = 0
    total_pages: int = 0
    total_paragraphs: int = 0
    total_evidence: int = 0
    matched_evidence: int = 0
    
    # Page filter info
    max_pages_threshold: Optional[int] = None
    charts_filtered_out: int = 0
    
    # Bucket counts (Node 2)
    total_diagnosis: int = 0
    total_support: int = 0
    total_other: int = 0
    
    # Node 3: MEAT/TAMPER correlation
    total_diagnoses_with_support: int = 0
    total_diagnoses_without_support: int = 0
    
    # Node 4: Spans
    total_spans: int = 0
    
    # Node 5: LLM-Judge validation
    total_validated_spans: int = 0
    total_rejected_spans: int = 0
    
    # PARAGRAPH-LEVEL aggregated recall metrics
    total_para_true_positives: int = 0
    total_para_false_negatives: int = 0
    para_recall: float = 0.0  # Cumulative paragraph-level recall
    
    # SPAN MATCH aggregated recall metrics
    total_span_match_true_positives: int = 0
    total_span_match_false_negatives: int = 0
    span_match_recall: float = 0.0  # Cumulative span match recall
    
    # EVIDENCE-LEVEL aggregated recall metrics (DX code match)
    total_evidence_true_positives: int = 0
    total_evidence_false_negatives: int = 0
    evidence_recall: float = 0.0  # Cumulative evidence-level recall
    
    # Legacy aliases
    @property
    def total_true_positives(self) -> int:
        return self.total_para_true_positives
    
    @property
    def total_false_negatives(self) -> int:
        return self.total_para_false_negatives
    
    @property
    def micro_recall(self) -> float:
        return self.para_recall
    
    # Per-chart metrics
    chart_metrics: List[ChartMetrics] = field(default_factory=list)
    
    def calculate_metrics(self):
        """Calculate cumulative recall from total TP/FN for paragraph, span match, and evidence levels"""
        # Paragraph-level cumulative recall
        if self.total_para_true_positives + self.total_para_false_negatives > 0:
            self.para_recall = self.total_para_true_positives / (self.total_para_true_positives + self.total_para_false_negatives)
        
        # Span Match cumulative recall
        if self.total_span_match_true_positives + self.total_span_match_false_negatives > 0:
            self.span_match_recall = self.total_span_match_true_positives / (self.total_span_match_true_positives + self.total_span_match_false_negatives)
        
        # Evidence-level cumulative recall (DX code match)
        if self.total_evidence_true_positives + self.total_evidence_false_negatives > 0:
            self.evidence_recall = self.total_evidence_true_positives / (self.total_evidence_true_positives + self.total_evidence_false_negatives)


# ============================================================================
# Evidence Matcher - Find which paragraphs contain evidence
# ============================================================================

class EvidenceParagraphMatcher:
    """Matches evidence text to paragraphs using fuzzy matching with cascading thresholds."""
    
    CASCADE_THRESHOLDS = [0.90, 0.85, 0.80, 0.75, 0.70]
    
    def __init__(
        self, 
        fuzzy_threshold: float = None,
        case_sensitive: bool = None,
        use_cascading: bool = True,
        min_threshold: float = 0.70
    ):
        self.fuzzy_threshold = fuzzy_threshold if fuzzy_threshold is not None else CONFIG.FUZZY_MATCH_THRESHOLD
        self.case_sensitive = case_sensitive if case_sensitive is not None else CONFIG.CASE_SENSITIVE_MATCHING
        self.use_cascading = use_cascading
        self.min_threshold = min_threshold
        self.logger = logging.getLogger(__name__)
        
        # Build cascade list
        if use_cascading:
            self.thresholds = [t for t in self.CASCADE_THRESHOLDS if t >= min_threshold and t <= self.fuzzy_threshold]
            if self.fuzzy_threshold not in self.thresholds:
                self.thresholds.insert(0, self.fuzzy_threshold)
            self.thresholds = sorted(self.thresholds, reverse=True)
        else:
            self.thresholds = [self.fuzzy_threshold]
    
    def normalize_text(self, text: str) -> str:
        """
        Normalize text to handle weird characters from OCR/encoding issues.
        
        Handles:
        - Unicode normalization (NFKD to decompose characters)
        - Remove non-ASCII characters that often appear in OCR (Â, », etc.)
        - Normalize whitespace
        - Remove control characters
        """
        if not text:
            return ""
        
        # Unicode normalization - decompose characters
        normalized = unicodedata.normalize('NFKD', text)
        
        # Replace common OCR artifacts
        # Â» is a common encoding issue for special chars
        ocr_replacements = {
            'Â»': '',
            'Â«': '',
            'Â': '',
            '»': '',
            '«': '',
            '\u00a0': ' ',  # Non-breaking space
            '\u2019': "'",  # Right single quotation
            '\u2018': "'",  # Left single quotation  
            '\u201c': '"',  # Left double quotation
            '\u201d': '"',  # Right double quotation
            '\u2013': '-',  # En dash
            '\u2014': '-',  # Em dash
            '\u2026': '...',  # Ellipsis
        }
        for old, new in ocr_replacements.items():
            normalized = normalized.replace(old, new)
        
        # Remove remaining non-ASCII characters
        normalized = ''.join(c for c in normalized if ord(c) < 128 or c.isalnum() or c.isspace())
        
        # Normalize whitespace (collapse multiple spaces, trim)
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        return normalized
    
    def get_best_match_score(self, evidence_text: str, paragraph_text: str) -> float:
        """Get the best fuzzy match score between evidence and paragraph."""
        evidence_cmp = evidence_text if self.case_sensitive else evidence_text.lower()
        para_cmp = paragraph_text if self.case_sensitive else paragraph_text.lower()
        
        evidence_len = len(evidence_cmp)
        para_len = len(para_cmp)
        
        if evidence_len > para_len:
            return 0.0
        
        best_score = 0.0
        for i in range(para_len - evidence_len + 1):
            window = para_cmp[i:i + evidence_len]
            score = fuzz.ratio(evidence_cmp, window) / 100.0
            best_score = max(best_score, score)
            
            if score >= 0.99:
                return score
        
        return best_score
    
    def match_evidence_to_paragraphs(
        self,
        evidence_list: List[Evidence],
        pages_structure: Dict[int, PageStructure],
        verbose: bool = False
    ) -> Tuple[Dict[Tuple[int, str], List[str]], Set[str], List[Dict[str, Any]]]:
        """
        Match all evidence to paragraphs using cascading thresholds.
        
        TRUE CASCADING APPROACH:
        1. Go to the evidence's page number
        2. For each paragraph on that page, calculate best fuzzy score
        3. Check against thresholds from HIGH to LOW
        4. Use the first threshold that matches
        5. Keep only the BEST matching paragraph per evidence
        
        Returns:
            Tuple of (para_evidence_map, matched_evidence_ids, unmatched_evidences)
            - para_evidence_map: Dict mapping (page_number, para_id) -> list of matched evidence_ids
            - matched_evidence_ids: Set of evidence IDs that were found
            - unmatched_evidences: List of dicts with details about evidences that weren't matched
        """
        para_evidence_map: Dict[Tuple[int, str], List[str]] = defaultdict(list)
        matched_evidence_ids: Set[str] = set()
        unmatched_evidences: List[Dict[str, Any]] = []
        
        available_pages = sorted(pages_structure.keys())
        threshold_stats: Dict[float, int] = defaultdict(int)
        
        if verbose:
            self.logger.info(f"\n{'='*80}")
            self.logger.info(f"🔍 CASCADING FUZZY MATCH - Evidence to Paragraphs")
            self.logger.info(f"{'='*80}")
            self.logger.info(f"Total evidence records: {len(evidence_list)}")
            self.logger.info(f"Cascading thresholds: {self.thresholds}")
            self.logger.info(f"Pages in hOCR: {available_pages}")
        
        for evidence in evidence_list:
            page_num = evidence.page_number
            
            if verbose:
                self.logger.info(f"\n{'─'*60}")
                self.logger.info(f"📄 Evidence [{evidence.evidence_id}] on page {page_num}:")
                self.logger.info(f"   Text: {evidence.text[:100]}{'...' if len(evidence.text) > 100 else ''}")
            
            # Step 1: Go directly to the evidence's page
            if page_num not in pages_structure:
                unmatched_evidences.append({
                    "evidence_id": evidence.evidence_id,
                    "page": page_num,
                    "reason": f"Page {page_num} not in hOCR (available: {available_pages})",
                    "text_preview": evidence.text[:100],
                    "best_score": 0.0
                })
                if verbose:
                    self.logger.warning(f"   ❌ Page {page_num} not in hOCR")
                continue
            
            page_structure = pages_structure[page_num]
            best_match = None  # (para_id, score, threshold_used, para_text_preview)
            
            if verbose:
                self.logger.info(f"   Searching {len(page_structure.paragraphs)} paragraphs on page {page_num}...")
            
            # Step 2: Find BEST matching paragraph on this page using cascading
            for para_idx, para in enumerate(page_structure.paragraphs):
                best_score = self.get_best_match_score(evidence.text, para.text)
                
                # Step 3: Check against cascading thresholds (HIGH to LOW)
                threshold_used = 0.0
                for threshold in self.thresholds:
                    if best_score >= threshold:
                        threshold_used = threshold
                        break  # Use the FIRST (highest) threshold that matches
                
                if verbose and best_score > 0.50:  # Show promising matches
                    status = "✅" if threshold_used > 0 else "⚠️"
                    self.logger.info(
                        f"      {status} Para {para.para_id}: score={best_score:.3f} "
                        f"{'→ threshold ' + str(threshold_used) if threshold_used > 0 else '→ below min threshold'}"
                    )
                
                # Step 4: Track the BEST match across all paragraphs
                if threshold_used > 0:
                    # This paragraph matched at some threshold
                    if best_match is None or best_score > best_match[1]:
                        best_match = (para.para_id, best_score, threshold_used, para.text[:80], False)  # False = not normalized
                elif best_match is None or (best_match[2] == 0 and best_score > best_match[1]):
                    # Track best score even if no threshold met (for debugging)
                    best_match = (para.para_id, best_score, 0.0, para.text[:80], False)
            
            # Step 5: If no match found, try with NORMALIZED text (removes weird chars like Â»)
            if best_match is None or best_match[2] == 0:
                normalized_evidence = self.normalize_text(evidence.text)
                
                if normalized_evidence != evidence.text:  # Only retry if normalization changed something
                    if verbose:
                        self.logger.info(f"   🔄 Retrying with normalized text: {normalized_evidence[:80]}...")
                    
                    for para_idx, para in enumerate(page_structure.paragraphs):
                        normalized_para = self.normalize_text(para.text)
                        best_score = self.get_best_match_score(normalized_evidence, normalized_para)
                        
                        threshold_used = 0.0
                        for threshold in self.thresholds:
                            if best_score >= threshold:
                                threshold_used = threshold
                                break
                        
                        if verbose and best_score > 0.50:
                            status = "✅" if threshold_used > 0 else "⚠️"
                            self.logger.info(
                                f"      {status} [NORM] Para {para.para_id}: score={best_score:.3f} "
                                f"{'→ threshold ' + str(threshold_used) if threshold_used > 0 else '→ below min threshold'}"
                            )
                        
                        if threshold_used > 0:
                            if best_match is None or best_match[2] == 0 or best_score > best_match[1]:
                                best_match = (para.para_id, best_score, threshold_used, para.text[:80], True)  # True = normalized
            
            # Step 6: Record the best match (if any)
            if best_match and best_match[2] > 0:
                para_id, score, threshold_used, para_preview, was_normalized = best_match
                para_key = (page_num, para_id)
                para_evidence_map[para_key].append(evidence.evidence_id)
                matched_evidence_ids.add(evidence.evidence_id)
                threshold_stats[threshold_used] += 1
                
                if verbose:
                    norm_indicator = " [NORMALIZED]" if was_normalized else ""
                    self.logger.info(
                        f"   ✅ MATCHED to [{para_id}] at threshold {threshold_used:.2f} (score={score:.3f}){norm_indicator}"
                    )
                    self.logger.info(f"      Para text: {para_preview}...")
            else:
                # No match found
                best_score = best_match[1] if best_match else 0.0
                best_para = best_match[0] if best_match else "none"
                min_threshold = self.thresholds[-1] if self.thresholds else 0.70
                
                unmatched_evidences.append({
                    "evidence_id": evidence.evidence_id,
                    "page": page_num,
                    "reason": f"Best score {best_score:.3f} < min threshold {min_threshold:.2f}",
                    "text_preview": evidence.text[:100],
                    "best_score": best_score,
                    "best_para": best_para
                })
                
                if verbose:
                    self.logger.warning(
                        f"   ❌ NO MATCH - best score {best_score:.3f} < min threshold {min_threshold:.2f}"
                    )
                    if best_match:
                        self.logger.warning(f"      Closest para: [{best_para}]")
        
        if verbose:
            self.logger.info(f"\n{'='*80}")
            self.logger.info(f"📊 MATCHING SUMMARY")
            self.logger.info(f"{'='*80}")
            self.logger.info(f"Total evidence: {len(evidence_list)}")
            self.logger.info(f"Matched: {len(matched_evidence_ids)} ({100*len(matched_evidence_ids)/len(evidence_list):.1f}%)")
            self.logger.info(f"Unmatched: {len(unmatched_evidences)} ({100*len(unmatched_evidences)/len(evidence_list):.1f}%)")
            
            if threshold_stats:
                self.logger.info(f"\n📈 Threshold Distribution:")
                for threshold in sorted(threshold_stats.keys(), reverse=True):
                    self.logger.info(f"   {threshold:.2f}: {threshold_stats[threshold]} evidences")
            
            if unmatched_evidences:
                self.logger.info(f"\n❌ Unmatched Evidences (showing first 5):")
                for ue in unmatched_evidences[:5]:
                    self.logger.info(f"   [{ue['evidence_id']}] Page {ue['page']}: {ue['reason']}")
                    self.logger.info(f"      Text: {ue['text_preview']}")
            
            self.logger.info(f"{'='*80}\n")
        
        return para_evidence_map, matched_evidence_ids, unmatched_evidences
    
    def match_dx_codes(
        self,
        ground_truth_dx_code: str,
        ground_truth_dx_desc: str,
        predicted_dx_code: str,
        predicted_dx_desc: str,
    ) -> Tuple[bool, float, str]:
        """
        Match ground truth DX code to predicted DX code using EXACT match only.
        
        Matching strategy:
        1. Exact code match (case-insensitive, ignoring dots/spaces)
        
        Note: Only exact DX code matching - NO fuzzy matching.
        
        Args:
            ground_truth_dx_code: Ground truth diagnosis code (e.g., "I48.0")
            ground_truth_dx_desc: Ground truth diagnosis description (not used for matching)
            predicted_dx_code: Predicted DX code from validated span
            predicted_dx_desc: Predicted DX description from validated span (not used for matching)
        
        Returns:
            Tuple of (is_match, best_score, match_type)
            - is_match: True if codes match exactly
            - best_score: 1.0 if match, 0.0 if not
            - match_type: "exact_code" or "no_match"
        """
        # Normalize codes for comparison (remove dots, spaces, case-insensitive)
        def normalize_code(code: str) -> str:
            if not code:
                return ""
            return code.upper().replace(".", "").replace(" ", "").strip()
        
        gt_code_norm = normalize_code(ground_truth_dx_code)
        pred_code_norm = normalize_code(predicted_dx_code)
        
        # EXACT code match only - no fuzzy matching
        if gt_code_norm and pred_code_norm and gt_code_norm == pred_code_norm:
            return True, 1.0, "exact_code"
        
        # No match
        return False, 0.0, "no_match"
    
    def calculate_evidence_level_recall(
        self,
        evidence_list: List[Evidence],
        validated_spans: List,  # List of EvidenceSpan with is_valid=True
        para_evidence_map: Dict[Tuple[int, str], List[str]],
        verbose: bool = False
    ) -> Tuple[int, int, int, int, List[Dict[str, Any]]]:
        """
        Calculate evidence-level recall by:
        1. Filter validated spans to SAME PAGE as ground truth evidence
        2. Using cascading fuzzy match to match ground truth evidence TEXT to validated span TEXT
        3. If text matched → Span Match TP
        4. If text matched AND DX codes match → Evidence TP
        
        Args:
            evidence_list: List of ground truth Evidence objects
            validated_spans: List of validated EvidenceSpan objects (is_valid=True)
            para_evidence_map: Mapping of (page, para_id) -> list of evidence_ids
            verbose: Print detailed matching info
        
        Returns:
            Tuple of (span_match_tp, span_match_fn, evidence_tp, evidence_fn, missed_evidence_codes)
            - span_match_tp: Evidence that found a text match on same page (regardless of DX code)
            - span_match_fn: Evidence that found NO text match on same page
            - evidence_tp: Evidence that found text match AND DX code match
            - evidence_fn: Evidence that had no text match OR text matched but DX code mismatched
        """
        # Build a map of evidence_id -> Evidence for quick lookup
        evidence_by_id: Dict[str, Evidence] = {e.evidence_id: e for e in evidence_list}
        
        # Build a map of page_number -> list of validated spans for efficient page filtering
        spans_by_page: Dict[int, List] = defaultdict(list)
        for span in validated_spans:
            spans_by_page[span.page_number].append(span)
        
        span_match_tp = 0
        span_match_fn = 0
        evidence_tp = 0
        evidence_fn = 0
        missed_evidence_codes: List[Dict[str, Any]] = []
        matched_evidence_codes: List[Dict[str, Any]] = []
        
        if verbose:
            self.logger.info(f"\n{'='*80}")
            self.logger.info(f"🔬 EVIDENCE-LEVEL RECALL (Page-Filtered, Text Match → DX Code Check)")
            self.logger.info(f"{'='*80}")
            self.logger.info(f"Step 1: Filter spans to SAME PAGE as ground truth evidence")
            self.logger.info(f"Step 2: Cascading fuzzy match ground truth TEXT to validated span TEXT")
            self.logger.info(f"Step 3: If text matched → Span Match TP")
            self.logger.info(f"Step 4: If text matched AND DX code matched → Evidence TP")
            self.logger.info(f"Thresholds: {self.thresholds}")
        
        # For each ground truth evidence that was matched to a paragraph
        for para_key, evidence_ids in para_evidence_map.items():
            page_num, para_id = para_key
            
            # Get validated spans ONLY from this page
            page_spans = spans_by_page.get(page_num, [])
            
            for evidence_id in evidence_ids:
                evidence = evidence_by_id.get(evidence_id)
                if not evidence:
                    continue
                
                gt_text = evidence.text
                gt_dx_code = evidence.dx_code
                gt_dx_desc = evidence.dx_description
                
                if verbose:
                    self.logger.info(f"\n  📄 Evidence [{evidence_id}] on page {page_num}:")
                    self.logger.info(f"     GT Text: {gt_text}")
                    self.logger.info(f"     GT DX: {gt_dx_code} - {gt_dx_desc}")
                    self.logger.info(f"     Validated spans on page {page_num}: {len(page_spans)}")
                
                # ================================================================
                # Step 1 & 2: Find validated span on SAME PAGE whose TEXT matches
                # ================================================================
                best_text_match = None  # (span, text_score, threshold_used, normalized)
                
                for span in page_spans:  # Only spans from same page
                    # Calculate text similarity using sliding window
                    text_score = self.get_best_match_score(gt_text, span.span_text)
                    
                    # Check against cascading thresholds (HIGH to LOW)
                    threshold_used = 0.0
                    for threshold in self.thresholds:
                        if text_score >= threshold:
                            threshold_used = threshold
                            break
                    
                    if threshold_used > 0:
                        if best_text_match is None or text_score > best_text_match[1]:
                            best_text_match = (span, text_score, threshold_used, False)
                    elif best_text_match is None or (best_text_match[2] == 0 and text_score > best_text_match[1]):
                        best_text_match = (span, text_score, 0.0, False)
                
                # Try with normalized text if no match found
                if best_text_match is None or best_text_match[2] == 0:
                    normalized_gt_text = self.normalize_text(gt_text)
                    
                    if normalized_gt_text != gt_text:
                        for span in page_spans:  # Only spans from same page
                            normalized_span_text = self.normalize_text(span.span_text)
                            text_score = self.get_best_match_score(normalized_gt_text, normalized_span_text)
                            
                            threshold_used = 0.0
                            for threshold in self.thresholds:
                                if text_score >= threshold:
                                    threshold_used = threshold
                                    break
                            
                            if threshold_used > 0:
                                if best_text_match is None or best_text_match[2] == 0 or text_score > best_text_match[1]:
                                    best_text_match = (span, text_score, threshold_used, True)
                
                # ================================================================
                # Step 3: Check if text matched (Span Match)
                # Step 4: If text matched, check if ANY predicted DX code matches
                # ================================================================
                if best_text_match and best_text_match[2] > 0:
                    # TEXT MATCHED → Span Match TP
                    span_match_tp += 1
                    span, text_score, threshold_used, was_normalized = best_text_match
                    
                    # Multi-output: check against ALL matched DX codes
                    dx_match_found = False
                    best_dx_match = None  # (is_match, dx_score, match_type, matched_code)
                    
                    # Get all matched codes (multi-output support)
                    matched_codes = getattr(span, 'matched_dx_codes', None) or []
                    
                    # Also include the backward-compatible single code if no matched_codes
                    if not matched_codes and span.final_dx_code:
                        matched_codes = [{
                            "dx_code": span.final_dx_code,
                            "dx_description": span.final_dx_description,
                            "confidence": span.final_confidence
                        }]
                    
                    for matched_code in matched_codes:
                        pred_dx_code = matched_code.get("dx_code", "")
                        pred_dx_desc = matched_code.get("dx_description", "")
                        
                        dx_match, dx_score, dx_match_type = self.match_dx_codes(
                            ground_truth_dx_code=gt_dx_code,
                            ground_truth_dx_desc=gt_dx_desc,
                            predicted_dx_code=pred_dx_code,
                            predicted_dx_desc=pred_dx_desc
                        )
                        
                        if dx_match:
                            dx_match_found = True
                            best_dx_match = (True, dx_score, dx_match_type, pred_dx_code)
                            break
                        elif best_dx_match is None or dx_score > best_dx_match[1]:
                            best_dx_match = (False, dx_score, dx_match_type, pred_dx_code)
                    
                    if dx_match_found:
                        # TP: Text matched AND at least one DX code matched
                        evidence_tp += 1
                        matched_evidence_codes.append({
                            "evidence_id": evidence_id,
                            "page": page_num,
                            "para_id": para_id,
                            "gt_dx_code": gt_dx_code,
                            "gt_dx_desc": gt_dx_desc,
                            "gt_text_preview": gt_text[:100],
                            "matched_span_id": span.span_id,
                            "matched_span_text": span.span_text[:100],
                            "matched_dx_code": best_dx_match[3] if best_dx_match else span.final_dx_code,
                            "all_predicted_codes": [c.get("dx_code", "") for c in matched_codes],
                            "text_match_score": text_score,
                            "text_match_threshold": threshold_used,
                            "was_normalized": was_normalized
                        })
                        
                        if verbose:
                            norm_str = " [NORMALIZED]" if was_normalized else ""
                            self.logger.info(
                                f"     ✅ SPAN MATCH + DX MATCH (TP): Text matched (score={text_score:.3f}@{threshold_used}){norm_str}"
                            )
                            self.logger.info(
                                f"           Matched Span Text: {span.span_text}"
                            )
                            pred_codes_str = ", ".join([c.get("dx_code", "") for c in matched_codes])
                            self.logger.info(
                                f"           All predicted DX codes: [{pred_codes_str}]"
                            )
                            self.logger.info(
                                f"           DX matched: {gt_dx_code} → {best_dx_match[3] if best_dx_match else span.final_dx_code}"
                            )
                    else:
                        # Text matched BUT DX code did NOT match
                        evidence_fn += 1
                        missed_evidence_codes.append({
                            "evidence_id": evidence_id,
                            "page": page_num,
                            "para_id": para_id,
                            "gt_dx_code": gt_dx_code,
                            "gt_dx_desc": gt_dx_desc,
                            "gt_text_preview": gt_text[:100],
                            "matched_span_id": span.span_id,
                            "matched_span_text": span.span_text[:100],
                            "all_predicted_codes": [c.get("dx_code", "") for c in matched_codes],
                            "text_match_score": text_score,
                            "was_normalized": was_normalized,
                            "failure_reason": f"Text matched but DX mismatch: expected {gt_dx_code}, got [{', '.join([c.get('dx_code', '') for c in matched_codes])}]"
                        })
                        
                        if verbose:
                            norm_str = " [NORMALIZED]" if was_normalized else ""
                            self.logger.warning(
                                f"     ⚠️ SPAN MATCH but DX MISMATCH: Text matched (score={text_score:.3f}@{threshold_used}){norm_str}"
                            )
                            self.logger.warning(
                                f"           Matched Span Text: {span.span_text}"
                            )
                            pred_codes_str = ", ".join([c.get("dx_code", "") for c in matched_codes])
                            self.logger.warning(
                                f"           Expected DX: {gt_dx_code} | Predicted: [{pred_codes_str}]"
                            )
                else:
                    # NO TEXT MATCH → Span Match FN (and also Evidence FN)
                    span_match_fn += 1
                    evidence_fn += 1
                    best_score = best_text_match[1] if best_text_match else 0.0
                    best_span_id = best_text_match[0].span_id if best_text_match else "none"
                    min_threshold = self.thresholds[-1] if self.thresholds else 0.70
                    
                    missed_evidence_codes.append({
                        "evidence_id": evidence_id,
                        "page": page_num,
                        "para_id": para_id,
                        "gt_dx_code": gt_dx_code,
                        "gt_dx_desc": gt_dx_desc,
                        "gt_text_preview": gt_text[:100],
                        "best_text_score": best_score,
                        "best_span_id": best_span_id,
                        "num_page_spans": len(page_spans),
                        "failure_reason": f"No text match on page {page_num} (best score={best_score:.3f} < {min_threshold}, {len(page_spans)} spans on page)"
                    })
                    
                    if verbose:
                        self.logger.warning(
                            f"     ❌ NO SPAN MATCH: No text match found on page {page_num}"
                        )
                        self.logger.warning(
                            f"           Best score={best_score:.3f} < min threshold={min_threshold}"
                        )
                        self.logger.warning(
                            f"           Validated spans on this page: {len(page_spans)}"
                        )
                        if best_text_match:
                            self.logger.warning(f"           Closest span: {best_span_id}")
        
        if verbose:
            total_evidence = span_match_tp + span_match_fn
            self.logger.info(f"\n{'─'*60}")
            self.logger.info(f"📊 EVIDENCE RECALL SUMMARY (Page-Filtered)")
            self.logger.info(f"{'─'*60}")
            self.logger.info(f"   Ground truth evidence (matched to paragraphs): {total_evidence}")
            self.logger.info(f"")
            self.logger.info(f"   🔍 SPAN MATCH (text match on same page):")
            self.logger.info(f"      TP (found matching span): {span_match_tp}")
            self.logger.info(f"      FN (no matching span):    {span_match_fn}")
            if total_evidence > 0:
                self.logger.info(f"      Span Match Recall: {span_match_tp/total_evidence:.4f} ({100*span_match_tp/total_evidence:.1f}%)")
            self.logger.info(f"")
            self.logger.info(f"   🎯 EVIDENCE DX MATCH (text + DX code match):")
            self.logger.info(f"      TP (span + DX matched): {evidence_tp}")
            self.logger.info(f"      FN (no match or DX mismatch): {evidence_fn}")
            if total_evidence > 0:
                self.logger.info(f"      Evidence DX Recall: {evidence_tp/total_evidence:.4f} ({100*evidence_tp/total_evidence:.1f}%)")
            self.logger.info(f"{'='*80}\n")
        
        return span_match_tp, span_match_fn, evidence_tp, evidence_fn, missed_evidence_codes


# ============================================================================
# LangGraph Full Pipeline Runner (Nodes 1-5)
# ============================================================================

class LangGraphPipelineRunner:
    """
    Runs the full LangGraph pipeline through Node 5 (LLM-as-Judge validation).
    
    Pipeline stages:
    - Node 2: 3-bucket classification (DIAGNOSIS, SUPPORT, OTHER)
    - Node 3: MEAT/TAMPER correlation
    - Node 4: Span extraction + Hybrid search
    - Node 5: LLM-as-Judge validation (filters non-HCC diagnoses)
    """
    
    def __init__(self, max_workers: int = 10):
        self.max_workers = max_workers
        self.logger = logging.getLogger(__name__)
        self.client = None
        self.mapper = None
    
    def _ensure_client(self):
        """Lazy initialization of Gemini client."""
        if self.client is None:
            self.client = get_gemini_client()
    
    def _ensure_mapper(self):
        """Lazy initialization of CloudSQL mapper."""
        if self.mapper is None:
            self.mapper = CodeMapperPostgres(
                lora_checkpoint_path=getattr(CONFIG, 'LORA_CHECKPOINT_PATH', None),
                instance_connection_name=CONFIG.PG_INSTANCE_CONNECTION_NAME,
                pg_database=CONFIG.PG_DATABASE,
                pg_user=CONFIG.PG_USER,
                pg_schema=CONFIG.PG_SCHEMA
            )
            if not self.mapper.initialize():
                raise RuntimeError("Failed to initialize CloudSQL mapper")
    
    def close(self):
        """Clean up resources."""
        if self.mapper:
            self.mapper.close()
            self.mapper = None
    
    def run_pipeline(
        self,
        pages_structure: Dict[int, PageStructure]
    ) -> Dict[str, Any]:
        """
        Run full pipeline through Node 5.
        
        Returns:
            Dict containing:
            - diagnosis_paragraphs: List[ClassifiedParagraph] (after Node 2)
            - support_paragraphs: List[SupportParagraph] (after Node 2)
            - other_paragraphs: List[ClassifiedParagraph] (after Node 2)
            - correlated_diagnoses: List[ClassifiedParagraph] (after Node 3)
            - evidence_spans: List[EvidenceSpan] (after Node 4)
            - validated_spans: List[EvidenceSpan] (after Node 5, is_valid=True only)
            - all_validated_spans: List[EvidenceSpan] (after Node 5, all spans with validation info)
            - validated_para_keys: Set[Tuple[int, str]] (paragraphs with at least one validated span)
        """
        self._ensure_client()
        self._ensure_mapper()
        
        result = {
            "diagnosis_paragraphs": [],
            "support_paragraphs": [],
            "other_paragraphs": [],
            "correlated_diagnoses": [],
            "evidence_spans": [],
            "validated_spans": [],
            "all_validated_spans": [],
            "validated_para_keys": set()
        }
        
        # ==================================================================
        # Node 2: 3-bucket classification
        # ==================================================================
        self.logger.info(f"  [Node 2] Classifying paragraphs into 3 buckets...")
        
        all_paragraphs = []
        for page_no, page_struct in pages_structure.items():
            for para_idx, para in enumerate(page_struct.paragraphs):
                all_paragraphs.append((
                    page_no, para_idx, para, 
                    page_struct.page_width, page_struct.page_height
                ))
        
        def classify_single(item):
            page_no, para_idx, para, pw, ph = item
            prev_page_text, curr_page_text = _get_page_context(pages_structure, page_no)
            
            classification = _classify_paragraph_three_buckets(
                client=self.client,
                paragraph_text=para.text,
                previous_page_text=prev_page_text,
                current_page_text=curr_page_text,
                page_number=page_no
            )
            
            return {
                "page_no": page_no,
                "para_idx": para_idx,
                "para": para,
                "pw": pw,
                "ph": ph,
                "classification": classification
            }
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(classify_single, item): idx 
                      for idx, item in enumerate(all_paragraphs)}
            
            classification_results = [None] * len(all_paragraphs)
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    classification_results[idx] = future.result()
                except Exception as e:
                    self.logger.error(f"Classification failed for paragraph {idx}: {e}")
                    page_no, para_idx, para, pw, ph = all_paragraphs[idx]
                    classification_results[idx] = {
                        "page_no": page_no,
                        "para_idx": para_idx,
                        "para": para,
                        "pw": pw,
                        "ph": ph,
                        "classification": {
                            "bucket": "other", 
                            "is_diagnosis": False,
                            "is_support": False,
                            "is_dual": False,
                            "reasoning": "Classification failed", 
                            "meat_tamper_criteria": [], 
                            "support_source_type": ""
                        }
                    }
        
        # Process into buckets (with dual-classification support)
        diagnosis_paragraphs = []
        support_paragraphs = []
        other_paragraphs = []
        dual_count = 0
        
        for res in classification_results:
            if res is None:
                continue
            
            classification = res["classification"]
            bucket = classification["bucket"]
            is_dual = classification.get("is_dual", False)
            is_support = classification.get("is_support", False)
            
            if is_dual:
                dual_count += 1
            
            if bucket == "diagnosis":
                # Create diagnosis paragraph
                diag_para = ClassifiedParagraph(
                    paragraph=res["para"],
                    page_number=res["page_no"],
                    para_idx=res["para_idx"],
                    category=ParagraphCategory.DIAGNOSIS,
                    text=res["para"].text,
                    page_width=res["pw"],
                    page_height=res["ph"],
                    classification_reasoning=classification["reasoning"]
                )
                diagnosis_paragraphs.append(diag_para)
                
                # If dual-classified (BOTH diagnosis AND support), also add to support bucket
                if is_dual or is_support:
                    support_paragraphs.append(SupportParagraph(
                        paragraph=res["para"],
                        page_number=res["page_no"],
                        para_idx=res["para_idx"],
                        text=res["para"].text,
                        page_width=res["pw"],
                        page_height=res["ph"],
                        meat_tamper_criteria=classification.get("meat_tamper_criteria", []),
                        support_source_type=classification.get("support_source_type", ""),
                        classification_reasoning=classification["reasoning"] + " [DUAL: Also contains diagnosis]"
                    ))
                    
            elif bucket == "support":
                support_paragraphs.append(SupportParagraph(
                    paragraph=res["para"],
                    page_number=res["page_no"],
                    para_idx=res["para_idx"],
                    text=res["para"].text,
                    page_width=res["pw"],
                    page_height=res["ph"],
                    meat_tamper_criteria=classification.get("meat_tamper_criteria", []),
                    support_source_type=classification.get("support_source_type", ""),
                    classification_reasoning=classification["reasoning"]
                ))
            else:
                other_paragraphs.append(ClassifiedParagraph(
                    paragraph=res["para"],
                    page_number=res["page_no"],
                    para_idx=res["para_idx"],
                    category=ParagraphCategory.OTHER,
                    text=res["para"].text,
                    page_width=res["pw"],
                    page_height=res["ph"],
                    classification_reasoning=classification["reasoning"]
                ))
        
        result["diagnosis_paragraphs"] = diagnosis_paragraphs
        result["support_paragraphs"] = support_paragraphs
        result["other_paragraphs"] = other_paragraphs
        
        self.logger.info(f"     DIAGNOSIS: {len(diagnosis_paragraphs)} (incl. {dual_count} dual-classified)")
        self.logger.info(f"     SUPPORT: {len(support_paragraphs)} (incl. {dual_count} from dual)")
        self.logger.info(f"     OTHER: {len(other_paragraphs)}")
        
        if not diagnosis_paragraphs:
            self.logger.warning("  No diagnosis paragraphs found, skipping remaining nodes")
            return result
        
        # ==================================================================
        # Node 3: MEAT/TAMPER correlation
        # ==================================================================
        self.logger.info(f"  [Node 3] Correlating diagnoses with MEAT/TAMPER support...")
        
        def correlate_single(cp: ClassifiedParagraph):
            corr_result = _correlate_diagnosis_with_meat_tamper(
                client=self.client,
                diagnosis_text=cp.text,
                support_paragraphs=support_paragraphs
            )
            return cp, corr_result
        
        diagnoses_with_support = 0
        diagnoses_without_support = 0
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(correlate_single, cp) for cp in diagnosis_paragraphs]
            
            for future in as_completed(futures):
                try:
                    cp, corr_result = future.result()
                    cp.has_meat_tamper_support = corr_result["has_support"]
                    cp.meat_tamper_criteria_met = corr_result["criteria_met"] if corr_result["criteria_met"] else None
                    cp.support_confidence = corr_result["confidence"]
                    
                    # Build evidence details
                    if corr_result.get("evidence_details") and corr_result["has_support"]:
                        cp.meat_tamper_evidence = {}
                        for criterion, details in corr_result["evidence_details"].items():
                            if isinstance(details, dict):
                                cp.meat_tamper_evidence[criterion] = {
                                    "clinical_reasoning": details.get("clinical_reasoning", details.get("explanation", ""))
                                }
                    else:
                        cp.meat_tamper_evidence = None
                    
                    if corr_result["has_support"]:
                        diagnoses_with_support += 1
                    else:
                        diagnoses_without_support += 1
                        
                except Exception as e:
                    self.logger.error(f"MEAT/TAMPER correlation failed: {e}")
                    diagnoses_without_support += 1
        
        result["correlated_diagnoses"] = diagnosis_paragraphs
        self.logger.info(f"     With support: {diagnoses_with_support}, Without: {diagnoses_without_support}")
        
        # ==================================================================
        # Node 4: Extract spans + Hybrid search
        # ==================================================================
        self.logger.info(f"  [Node 4] Extracting spans and performing hybrid search...")
        
        evidence_spans = []
        span_idx = 0
        
        for cp in diagnosis_paragraphs:
            windows = _create_windows_with_overlap(
                paragraph=cp.paragraph,
                page_width=cp.page_width,
                page_height=cp.page_height,
                window_size=CONFIG.INFERENCE_WINDOW_SIZE,
                overlap=CONFIG.INFERENCE_OVERLAP
            )
            
            for window in windows:
                # Perform hybrid search
                try:
                    retrievals = self.mapper.search_similar_codes(
                        text=window["window_text"],
                        top_k=5,
                        use_hybrid=True
                    )
                except Exception as e:
                    self.logger.warning(f"Hybrid search failed: {e}")
                    retrievals = []
                
                span = EvidenceSpan(
                    span_id=f"span_{span_idx}",
                    span_text=window["window_text"],
                    page_number=cp.page_number,
                    para_id=cp.paragraph.para_id,
                    start_word_idx=window["start_word_idx"],
                    end_word_idx=window["end_word_idx"],
                    coordinates=window["coordinates"],
                    word_bboxes=window["word_bboxes"],
                    retrievals=retrievals,
                    is_risk_adjustable=cp.has_meat_tamper_support,
                    has_meat_tamper_support=cp.has_meat_tamper_support,
                    meat_tamper_criteria_met=cp.meat_tamper_criteria_met,
                    meat_tamper_evidence=cp.meat_tamper_evidence,
                    no_support_reason="" if cp.has_meat_tamper_support else "No MEAT/TAMPER documentation found",
                    data_prep_confidence=cp.support_confidence if cp.support_confidence > 0 else 1.0
                )
                
                evidence_spans.append(span)
                span_idx += 1
        
        result["evidence_spans"] = evidence_spans
        self.logger.info(f"     Total spans: {len(evidence_spans)}")
        
        if not evidence_spans:
            self.logger.warning("  No spans extracted, skipping Node 5")
            return result
        
        # ==================================================================
        # Node 5: LLM-as-Judge validation (HCC filtering happens here!)
        # ==================================================================
        self.logger.info(f"  [Node 5] LLM-as-Judge validation (CMS-HCC/RxHCC filtering)...")
        
        def validate_single(span: EvidenceSpan) -> EvidenceSpan:
            if not span.retrievals:
                span.is_valid = False
                span.judge_reasoning = "No retrievals to validate"
                span.matched_dx_codes = []
                return span
            
            # Multi-output: _validate_span_with_llm now returns
            # (is_valid, matched_codes, reasoning, input_tokens, output_tokens, cached_tokens)
            is_valid, matched_codes, reasoning, *_token_counts = _validate_span_with_llm(
                client=self.client,
                span_text=span.span_text,
                retrievals=span.retrievals
            )
            
            span.is_valid = is_valid
            span.matched_dx_codes = matched_codes  # List of all matched codes
            span.judge_reasoning = reasoning
            
            # Backward compatibility: populate single-code fields from first match
            if matched_codes:
                first_match = matched_codes[0]
                span.final_dx_code = first_match.get('dx_code', '')
                span.final_dx_description = first_match.get('dx_description', '')
                span.final_confidence = first_match.get('confidence', 0.0)
            else:
                span.final_dx_code = ""
                span.final_dx_description = ""
                span.final_confidence = 0.0
            
            return span
        
        validated_spans = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(validate_single, span): idx 
                      for idx, span in enumerate(evidence_spans)}
            
            span_results = [None] * len(evidence_spans)
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    span_results[idx] = future.result()
                except Exception as e:
                    self.logger.error(f"Validation failed for span {idx}: {e}")
                    evidence_spans[idx].is_valid = False
                    evidence_spans[idx].judge_reasoning = f"Error: {str(e)}"
                    span_results[idx] = evidence_spans[idx]
            
            validated_spans = [s for s in span_results if s is not None]
        
        # Collect validated spans and their paragraph keys
        valid_only = [s for s in validated_spans if s.is_valid]
        validated_para_keys = set()
        for span in valid_only:
            validated_para_keys.add((span.page_number, span.para_id))
        
        result["all_validated_spans"] = validated_spans
        result["validated_spans"] = valid_only
        result["validated_para_keys"] = validated_para_keys
        
        self.logger.info(f"     Validated: {len(valid_only)}, Rejected: {len(validated_spans) - len(valid_only)}")
        self.logger.info(f"     Unique paragraphs with validated spans: {len(validated_para_keys)}")
        
        return result


# ============================================================================
# Main Evaluator Class
# ============================================================================

class LangGraphEvaluator:
    """
    Evaluates the LangGraph full pipeline (through Node 5) against ground truth.
    
    Runs the complete pipeline:
    - Node 2: 3-bucket classification
    - Node 3: MEAT/TAMPER correlation  
    - Node 4: Span extraction + Hybrid search
    - Node 5: LLM-as-Judge validation (CMS-HCC/RxHCC filtering)
    
    Recall is measured based on validated paragraphs after Node 5.
    """
    
    def __init__(
        self,
        fuzzy_threshold: float = None,
        case_sensitive: bool = None,
        use_cascading_threshold: bool = True,
        min_fuzzy_threshold: float = 0.70,
        max_parallel_workers: int = 10,
    ):
        self.logger = logging.getLogger(__name__)
        
        self.matcher = EvidenceParagraphMatcher(
            fuzzy_threshold=fuzzy_threshold,
            case_sensitive=case_sensitive,
            use_cascading=use_cascading_threshold,
            min_threshold=min_fuzzy_threshold
        )
        
        self.pipeline_runner = LangGraphPipelineRunner(max_workers=max_parallel_workers)
        self.parser = HOCRParser()
    
    def close(self):
        """Clean up resources."""
        self.pipeline_runner.close()
    
    def evaluate_chart(
        self,
        chart_id: str,
        hocr_content: str,
        evidence_list: List[Evidence],
        verbose: bool = False
    ) -> ChartMetrics:
        """
        Evaluate a single chart through the full pipeline (Nodes 2-5).
        
        Recall is based on paragraphs that have at least one VALIDATED span after Node 5.
        This means diagnoses that are NOT CMS-HCC or RxHCC will be filtered out.
        """
        
        # Parse hOCR
        pages_structure = self.parser.parse_hocr(hocr_content)
        num_pages = len(pages_structure)
        
        # Count paragraphs
        total_paragraphs = sum(len(ps.paragraphs) for ps in pages_structure.values())
        
        # Match evidence to paragraphs (ground truth)
        para_evidence_map, matched_evidence_ids, unmatched_evidences = self.matcher.match_evidence_to_paragraphs(
            evidence_list, pages_structure, verbose=verbose
        )
        
        # Ground truth paragraph keys (page_num, para_id)
        ground_truth_para_keys: Set[Tuple[int, str]] = set(para_evidence_map.keys())
        
        # Run full pipeline through Node 5
        self.logger.info(f"  Running full LangGraph pipeline (Nodes 2-5)...")
        pipeline_result = self.pipeline_runner.run_pipeline(pages_structure)
        
        # Extract results from pipeline
        diagnosis_paras = pipeline_result["diagnosis_paragraphs"]
        support_paras = pipeline_result["support_paragraphs"]
        other_paras = pipeline_result["other_paragraphs"]
        correlated_diagnoses = pipeline_result["correlated_diagnoses"]
        evidence_spans = pipeline_result["evidence_spans"]
        validated_spans = pipeline_result["validated_spans"]  # Only is_valid=True spans
        validated_para_keys = pipeline_result["validated_para_keys"]
        
        # Node 3 stats
        diagnoses_with_support = sum(1 for cp in correlated_diagnoses if cp.has_meat_tamper_support)
        diagnoses_without_support = len(correlated_diagnoses) - diagnoses_with_support
        
        # Node 5 stats
        all_spans = pipeline_result["all_validated_spans"]
        validated_count = len(validated_spans)
        rejected_count = len(all_spans) - validated_count
        
        # Calculate recall metrics based on VALIDATED paragraphs (after Node 5)
        # TP = ground truth paragraphs that have at least one validated span
        # FN = ground truth paragraphs with NO validated spans (missed after full pipeline)
        true_positives = len(ground_truth_para_keys & validated_para_keys)
        false_negatives = len(ground_truth_para_keys - validated_para_keys)
        
        # Build a map of para_key -> classification info for debugging
        classification_map: Dict[Tuple[int, str], Tuple[str, str]] = {}
        for dp in diagnosis_paras:
            key = (dp.page_number, dp.paragraph.para_id)
            classification_map[key] = ("diagnosis", dp.classification_reasoning)
        for sp in support_paras:
            key = (sp.page_number, sp.paragraph.para_id)
            classification_map[key] = ("support", sp.classification_reasoning)
        for op in other_paras:
            key = (op.page_number, op.paragraph.para_id)
            classification_map[key] = ("other", op.classification_reasoning)
        
        # Determine why each missed paragraph failed (FALSE NEGATIVES)
        missed_evidence = []
        for para_key in (ground_truth_para_keys - validated_para_keys):
            page_num, para_id = para_key
            evidence_ids = para_evidence_map.get(para_key, [])
            bucket, reasoning = classification_map.get(para_key, ("unknown", ""))
            
            # Get paragraph text
            para_text = ""
            if page_num in pages_structure:
                for p in pages_structure[page_num].paragraphs:
                    if p.para_id == para_id:
                        para_text = p.text[:200]
                        break
            
            # Determine failure reason with detailed LLM reasoning
            if bucket != "diagnosis":
                failure_reason = f"Not classified as DIAGNOSIS (was: {bucket})"
                llm_reasoning = reasoning
            else:
                # Was classified as diagnosis, so check if spans were rejected at Node 5
                para_spans = [s for s in all_spans if s.page_number == page_num and s.para_id == para_id]
                if not para_spans:
                    failure_reason = "No spans extracted"
                    llm_reasoning = "Pipeline did not extract any spans from this paragraph"
                else:
                    # Check why spans were rejected
                    rejected_spans = [s for s in para_spans if not s.is_valid]
                    if rejected_spans:
                        # Collect all rejection reasons
                        all_rejection_reasons = [s.judge_reasoning for s in rejected_spans]
                        failure_reason = f"LLM-Judge rejected all {len(para_spans)} span(s)"
                        llm_reasoning = " | ".join(all_rejection_reasons[:3])  # Show up to 3 reasons
                    else:
                        failure_reason = "Unknown - no validated spans"
                        llm_reasoning = "No spans marked as valid, but no rejection reasons found"
            
            missed_evidence.append({
                "page": page_num,
                "para_id": para_id,
                "evidence_ids": evidence_ids,
                "num_evidences": len(evidence_ids),
                "classified_as": bucket,
                "failure_reason": failure_reason,
                "classification_reasoning": reasoning,
                "llm_reasoning": llm_reasoning,
                "text_preview": para_text
            })
        
        # =====================================================================
        # EVIDENCE-LEVEL RECALL: Match validated span DX codes to ground truth
        # (Page-filtered: only match spans on same page as evidence)
        # =====================================================================
        self.logger.info(f"  Calculating evidence-level recall (page-filtered, DX code matching)...")
        span_match_tp, span_match_fn, evidence_tp, evidence_fn, missed_evidence_codes = self.matcher.calculate_evidence_level_recall(
            evidence_list=evidence_list,
            validated_spans=validated_spans,
            para_evidence_map=para_evidence_map,
            verbose=verbose
        )
        
        # Build metrics
        metrics = ChartMetrics(
            chart_id=chart_id,
            num_pages=num_pages,
            total_paragraphs=total_paragraphs,
            total_evidence=len(evidence_list),
            matched_evidence=len(matched_evidence_ids),
            diagnosis_count=len(diagnosis_paras),
            support_count=len(support_paras),
            other_count=len(other_paras),
            diagnoses_with_support=diagnoses_with_support,
            diagnoses_without_support=diagnoses_without_support,
            total_spans=len(evidence_spans),
            validated_spans=validated_count,
            rejected_spans=rejected_count,
            unique_validated_para_ids=len(validated_para_keys),
            # Paragraph-level recall
            para_true_positives=true_positives,
            para_false_negatives=false_negatives,
            # Span Match recall (evidence found matching span on same page)
            span_match_true_positives=span_match_tp,
            span_match_false_negatives=span_match_fn,
            # Evidence-level DX code recall
            evidence_true_positives=evidence_tp,
            evidence_false_negatives=evidence_fn,
            # Details
            missed_evidence=missed_evidence,
            missed_evidence_codes=missed_evidence_codes
        )
        metrics.calculate_metrics()
        
        return metrics
    
    def evaluate_charts(
        self,
        chart_ids: List[str],
        evidence_loader: EvidenceDataLoader,
        gcs_loader: GCSHOCRLoader,
        max_pages: Optional[int] = None,
        verbose: bool = True,
    ) -> OverallMetrics:
        """
        Evaluate multiple charts with optional page count filtering.
        
        Args:
            chart_ids: List of chart IDs to evaluate
            evidence_loader: Evidence data loader
            gcs_loader: GCS hOCR loader
            max_pages: Maximum number of pages allowed per chart (None = no limit)
            verbose: Print per-chart metrics
        
        Returns:
            OverallMetrics with aggregated results
        """
        overall = OverallMetrics(max_pages_threshold=max_pages)
        
        charts_to_process = []
        charts_filtered_out = 0
        
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"PRE-FILTERING CHARTS BY PAGE COUNT")
        self.logger.info(f"{'='*80}")
        
        if max_pages:
            self.logger.info(f"Page threshold: <= {max_pages} pages")
        else:
            self.logger.info(f"Page threshold: None (all charts included)")
        
        # Pre-filter charts by page count if threshold specified
        for chart_id in tqdm(chart_ids, desc="Checking page counts"):
            # Get hOCR content
            hocr_content = gcs_loader.get_hocr_content(chart_id)
            if not hocr_content:
                self.logger.warning(f"  Skipping {chart_id}: Failed to load hOCR content")
                continue
            
            # Quick page count check
            pages_structure = self.parser.parse_hocr(hocr_content)
            num_pages = len(pages_structure)
            
            if max_pages and num_pages > max_pages:
                charts_filtered_out += 1
                self.logger.debug(f"  Filtered out {chart_id}: {num_pages} pages > {max_pages}")
                continue
            
            charts_to_process.append((chart_id, hocr_content, num_pages))
        
        overall.charts_filtered_out = charts_filtered_out
        
        self.logger.info(f"\n  Charts available: {len(chart_ids)}")
        self.logger.info(f"  Charts filtered out: {charts_filtered_out}")
        self.logger.info(f"  Charts to evaluate: {len(charts_to_process)}")
        
        if not charts_to_process:
            self.logger.error("No charts remaining after filtering!")
            return overall
        
        # Evaluate each chart
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"EVALUATING {len(charts_to_process)} CHARTS (Full Pipeline through Node 5)")
        self.logger.info(f"{'='*80}\n")
        
        try:
            for idx, (chart_id, hocr_content, num_pages) in enumerate(charts_to_process, 1):
                self.logger.info(f"\n[{idx}/{len(charts_to_process)}] Chart: {chart_id} ({num_pages} pages)")
                self.logger.info("-" * 60)
                
                # Get evidence for chart
                evidence_list = evidence_loader.get_evidence_for_chart(chart_id)
                if not evidence_list:
                    self.logger.warning(f"  No evidence found for chart {chart_id}")
                    continue
                
                self.logger.info(f"  Evidence records: {len(evidence_list)}")
                
                # Evaluate chart
                metrics = self.evaluate_chart(chart_id, hocr_content, evidence_list, verbose=verbose)
                overall.chart_metrics.append(metrics)
                
                # Aggregate
                overall.total_charts += 1
                overall.total_pages += metrics.num_pages
                overall.total_paragraphs += metrics.total_paragraphs
                overall.total_evidence += metrics.total_evidence
                overall.matched_evidence += metrics.matched_evidence
                overall.total_diagnosis += metrics.diagnosis_count
                overall.total_support += metrics.support_count
                overall.total_other += metrics.other_count
                overall.total_diagnoses_with_support += metrics.diagnoses_with_support
                overall.total_diagnoses_without_support += metrics.diagnoses_without_support
                overall.total_spans += metrics.total_spans
                overall.total_validated_spans += metrics.validated_spans
                overall.total_rejected_spans += metrics.rejected_spans
                # Paragraph-level recall aggregation
                overall.total_para_true_positives += metrics.para_true_positives
                overall.total_para_false_negatives += metrics.para_false_negatives
                # Span Match recall aggregation
                overall.total_span_match_true_positives += metrics.span_match_true_positives
                overall.total_span_match_false_negatives += metrics.span_match_false_negatives
                # Evidence-level DX recall aggregation
                overall.total_evidence_true_positives += metrics.evidence_true_positives
                overall.total_evidence_false_negatives += metrics.evidence_false_negatives
                
                # Print per-chart metrics with cumulative recall
                if verbose:
                    self._print_chart_metrics(
                        metrics, idx, len(charts_to_process), 
                        overall.total_para_true_positives, overall.total_para_false_negatives,
                        overall.total_span_match_true_positives, overall.total_span_match_false_negatives,
                        overall.total_evidence_true_positives, overall.total_evidence_false_negatives
                    )
        finally:
            # Clean up resources
            self.close()
        
        # Calculate overall metrics
        overall.calculate_metrics()
        
        return overall
    
    def _print_chart_metrics(
        self, metrics: ChartMetrics, chart_num: int, total_charts: int, 
        cumulative_para_tp: int, cumulative_para_fn: int,
        cumulative_span_tp: int, cumulative_span_fn: int,
        cumulative_ev_tp: int, cumulative_ev_fn: int
    ):
        """Print metrics for a single chart with cumulative recall (paragraph, span match, and evidence DX level)."""
        ground_truth_para_count = metrics.para_true_positives + metrics.para_false_negatives
        ground_truth_evidence_count = metrics.span_match_true_positives + metrics.span_match_false_negatives
        
        # Calculate cumulative recalls
        cumulative_para_recall = cumulative_para_tp / (cumulative_para_tp + cumulative_para_fn) if (cumulative_para_tp + cumulative_para_fn) > 0 else 0.0
        cumulative_span_recall = cumulative_span_tp / (cumulative_span_tp + cumulative_span_fn) if (cumulative_span_tp + cumulative_span_fn) > 0 else 0.0
        cumulative_ev_recall = cumulative_ev_tp / (cumulative_ev_tp + cumulative_ev_fn) if (cumulative_ev_tp + cumulative_ev_fn) > 0 else 0.0
        
        # Clear chart header
        self.logger.info(f"\n")
        self.logger.info(f"{'#'*80}")
        self.logger.info(f"#  CHART {chart_num}/{total_charts}: {metrics.chart_id}")
        self.logger.info(f"{'#'*80}")
        
        self.logger.info(f"\n  📋 CHART SUMMARY:")
        self.logger.info(f"     Pages: {metrics.num_pages} | Paragraphs: {metrics.total_paragraphs}")
        self.logger.info(f"     Evidence: {metrics.total_evidence} total, {metrics.matched_evidence} matched to paragraphs")
        self.logger.info(f"     Ground truth paragraphs: {ground_truth_para_count} | Ground truth evidence: {ground_truth_evidence_count}")
        
        self.logger.info(f"\n  🔧 PIPELINE RESULTS:")
        self.logger.info(f"     [Node 2] Classification: DIAGNOSIS={metrics.diagnosis_count}, SUPPORT={metrics.support_count}, OTHER={metrics.other_count}")
        self.logger.info(f"     [Node 3] MEAT/TAMPER: {metrics.diagnoses_with_support} with support, {metrics.diagnoses_without_support} without")
        self.logger.info(f"     [Node 4] Spans extracted: {metrics.total_spans}")
        self.logger.info(f"     [Node 5] Validated: {metrics.validated_spans}, Rejected: {metrics.rejected_spans}")
        self.logger.info(f"     Unique paragraphs with validated spans: {metrics.unique_validated_para_ids}")
        
        self.logger.info(f"\n  {'─'*70}")
        self.logger.info(f"  📊 RECALL METRICS (this chart | cumulative after {chart_num} charts)")
        self.logger.info(f"  {'─'*70}")
        
        # Paragraph-level recall
        self.logger.info(f"\n     📄 PARAGRAPH RECALL (GT paragraphs with validated spans):")
        self.logger.info(f"        This chart: TP={metrics.para_true_positives}, FN={metrics.para_false_negatives}, Recall={metrics.para_recall:.4f} ({metrics.para_recall*100:.1f}%)")
        self.logger.info(f"        Cumulative: TP={cumulative_para_tp}, FN={cumulative_para_fn}, Recall={cumulative_para_recall:.4f} ({cumulative_para_recall*100:.1f}%)")
        
        # Span Match recall (NEW)
        self.logger.info(f"\n     🔍 SPAN MATCH RECALL (GT evidence found matching span on SAME page):")
        self.logger.info(f"        This chart: TP={metrics.span_match_true_positives}, FN={metrics.span_match_false_negatives}, Recall={metrics.span_match_recall:.4f} ({metrics.span_match_recall*100:.1f}%)")
        self.logger.info(f"        Cumulative: TP={cumulative_span_tp}, FN={cumulative_span_fn}, Recall={cumulative_span_recall:.4f} ({cumulative_span_recall*100:.1f}%)")
        
        # Evidence DX recall
        self.logger.info(f"\n     🎯 EVIDENCE DX RECALL (span matched + DX code matched):")
        self.logger.info(f"        This chart: TP={metrics.evidence_true_positives}, FN={metrics.evidence_false_negatives}, Recall={metrics.evidence_recall:.4f} ({metrics.evidence_recall*100:.1f}%)")
        self.logger.info(f"        Cumulative: TP={cumulative_ev_tp}, FN={cumulative_ev_fn}, Recall={cumulative_ev_recall:.4f} ({cumulative_ev_recall*100:.1f}%)")
        
        # Show missed evidence (paragraph-level) if any
        if metrics.missed_evidence:
            self.logger.info(f"\n  {'─'*70}")
            self.logger.info(f"  ❌ PARAGRAPH-LEVEL FALSE NEGATIVES: {len(metrics.missed_evidence)}")
            display_count = min(3, len(metrics.missed_evidence))
            self.logger.info(f"     Showing first {display_count}:")
            for me in metrics.missed_evidence[:display_count]:
                num_ev = me.get('num_evidences', len(me.get('evidence_ids', [])))
                failure_reason = me.get('failure_reason', 'unknown')
                llm_reasoning = me.get('llm_reasoning', me.get('classification_reasoning', 'N/A'))
                self.logger.info(f"\n     📄 Page {me['page']}, {me['para_id']} ({num_ev} evidence(s)):")
                self.logger.info(f"        Failure Stage: {failure_reason}")
                self.logger.info(f"        LLM Reasoning: {llm_reasoning[:150]}...")
        
        # Show missed evidence codes (evidence-level) if any
        if metrics.missed_evidence_codes:
            self.logger.info(f"\n  {'─'*70}")
            self.logger.info(f"  ❌ EVIDENCE-LEVEL FALSE NEGATIVES: {len(metrics.missed_evidence_codes)}")
            display_count = min(3, len(metrics.missed_evidence_codes))
            self.logger.info(f"     Showing first {display_count}:")
            for me in metrics.missed_evidence_codes[:display_count]:
                gt_code = me.get('gt_dx_code', 'N/A')
                gt_desc = me.get('gt_dx_desc', '')[:50]
                all_predicted = me.get('all_predicted_codes', [])
                pred_str = ", ".join(all_predicted[:3]) if all_predicted else "none"
                failure = me.get('failure_reason', 'unknown')
                self.logger.info(f"\n     🔬 [{me.get('evidence_id', 'N/A')}] Page {me.get('page', '?')}:")
                self.logger.info(f"        Expected DX: {gt_code} ({gt_desc})")
                self.logger.info(f"        Predicted DX codes: [{pred_str}]")
                self.logger.info(f"        Reason: {failure}")
        
        self.logger.info(f"\n{'#'*80}")


# ============================================================================
# Output Functions
# ============================================================================

def print_overall_metrics(overall: OverallMetrics):
    """Print overall aggregated metrics."""
    print(f"\n{'='*80}")
    print(f"OVERALL EVALUATION RESULTS - LANGGRAPH FULL PIPELINE (Through Node 5)")
    print(f"{'='*80}")
    
    print(f"\nFilter Configuration:")
    if overall.max_pages_threshold:
        print(f"  Page threshold: <= {overall.max_pages_threshold} pages")
        print(f"  Charts filtered out: {overall.charts_filtered_out}")
    else:
        print(f"  Page threshold: None (all charts included)")
    
    print(f"\nSummary:")
    print(f"  Total charts evaluated: {overall.total_charts}")
    print(f"  Total pages: {overall.total_pages:,}")
    print(f"  Total paragraphs: {overall.total_paragraphs:,}")
    print(f"  Total evidence records: {overall.total_evidence:,}")
    print(f"  Evidence matched to paragraphs: {overall.matched_evidence:,}", end="")
    if overall.total_evidence > 0:
        print(f" ({100*overall.matched_evidence/overall.total_evidence:.1f}%)")
    else:
        print()
    
    print(f"\n📁 [Node 2] Classification Bucket Counts:")
    print(f"  DIAGNOSIS: {overall.total_diagnosis:,}")
    print(f"  SUPPORT:   {overall.total_support:,}")
    print(f"  OTHER:     {overall.total_other:,}")
    
    print(f"\n🔗 [Node 3] MEAT/TAMPER Correlation:")
    print(f"  Diagnoses with MEAT/TAMPER support: {overall.total_diagnoses_with_support:,}")
    print(f"  Diagnoses without support:          {overall.total_diagnoses_without_support:,}")
    
    print(f"\n📦 [Node 4] Span Extraction:")
    print(f"  Total spans extracted: {overall.total_spans:,}")
    
    print(f"\n✅ [Node 5] LLM-as-Judge Validation (CMS-HCC/RxHCC filtering):")
    print(f"  Validated spans:  {overall.total_validated_spans:,}")
    print(f"  Rejected spans:   {overall.total_rejected_spans:,}")
    if overall.total_spans > 0:
        print(f"  Validation rate:  {100*overall.total_validated_spans/overall.total_spans:.1f}%")
    
    # =========================================================================
    # PARAGRAPH-LEVEL RECALL
    # =========================================================================
    ground_truth_para = overall.total_para_true_positives + overall.total_para_false_negatives
    print(f"\n{'─'*80}")
    print(f"📄 PARAGRAPH-LEVEL RECALL")
    print(f"{'─'*80}")
    print(f"  Ground truth paragraphs (unique paras containing evidence): {ground_truth_para:,}")
    print(f"  True Positives (ground truth paras with validated spans):   {overall.total_para_true_positives:6d}")
    print(f"  False Negatives (ground truth paras without validated spans): {overall.total_para_false_negatives:6d}")
    print(f"\n  🎯 PARAGRAPH RECALL = {overall.total_para_true_positives} / ({overall.total_para_true_positives} + {overall.total_para_false_negatives})")
    print(f"  📈 PARAGRAPH RECALL: {overall.para_recall:.4f} ({overall.para_recall*100:.1f}%)")
    
    # =========================================================================
    # SPAN MATCH RECALL (NEW)
    # =========================================================================
    ground_truth_span = overall.total_span_match_true_positives + overall.total_span_match_false_negatives
    print(f"\n{'─'*80}")
    print(f"🔍 SPAN MATCH RECALL (Evidence found matching span on SAME page)")
    print(f"{'─'*80}")
    print(f"  Ground truth evidence (matched to paragraphs): {ground_truth_span:,}")
    print(f"  True Positives (evidence found matching validated span):    {overall.total_span_match_true_positives:6d}")
    print(f"  False Negatives (no matching span on same page):            {overall.total_span_match_false_negatives:6d}")
    print(f"\n  🎯 SPAN MATCH RECALL = {overall.total_span_match_true_positives} / ({overall.total_span_match_true_positives} + {overall.total_span_match_false_negatives})")
    print(f"  📈 SPAN MATCH RECALL: {overall.span_match_recall:.4f} ({overall.span_match_recall*100:.1f}%)")
    
    # =========================================================================
    # EVIDENCE DX RECALL
    # =========================================================================
    ground_truth_evidence = overall.total_evidence_true_positives + overall.total_evidence_false_negatives
    print(f"\n{'─'*80}")
    print(f"🎯 EVIDENCE DX RECALL (Span matched + DX code matched)")
    print(f"{'─'*80}")
    print(f"  Ground truth evidence (matched to paragraphs): {ground_truth_evidence:,}")
    print(f"  True Positives (span matched + DX code matched):   {overall.total_evidence_true_positives:6d}")
    print(f"  False Negatives (no span match OR DX mismatch):    {overall.total_evidence_false_negatives:6d}")
    print(f"\n  🎯 EVIDENCE DX RECALL = {overall.total_evidence_true_positives} / ({overall.total_evidence_true_positives} + {overall.total_evidence_false_negatives})")
    print(f"  📈 EVIDENCE DX RECALL: {overall.evidence_recall:.4f} ({overall.evidence_recall*100:.1f}%)")
    
    # Per-chart breakdown (showing cumulative progression for all three metrics)
    if overall.chart_metrics:
        print(f"\n{'─'*80}")
        print(f"Cumulative Recall Progression:")
        print(f"{'─'*80}")
        print(f"{'Chart ID':<25} {'Para':>8} {'Span Match':>12} {'Evidence DX':>12}")
        print(f"{'-'*25} {'-'*8} {'-'*12} {'-'*12}")
        
        running_para_tp = 0
        running_para_fn = 0
        running_span_tp = 0
        running_span_fn = 0
        running_ev_tp = 0
        running_ev_fn = 0
        
        for m in overall.chart_metrics:
            running_para_tp += m.para_true_positives
            running_para_fn += m.para_false_negatives
            running_span_tp += m.span_match_true_positives
            running_span_fn += m.span_match_false_negatives
            running_ev_tp += m.evidence_true_positives
            running_ev_fn += m.evidence_false_negatives
            
            para_recall = running_para_tp / (running_para_tp + running_para_fn) if (running_para_tp + running_para_fn) > 0 else 0.0
            span_recall = running_span_tp / (running_span_tp + running_span_fn) if (running_span_tp + running_span_fn) > 0 else 0.0
            ev_recall = running_ev_tp / (running_ev_tp + running_ev_fn) if (running_ev_tp + running_ev_fn) > 0 else 0.0
            
            print(f"  {m.chart_id:<23} {para_recall:>7.1%} {span_recall:>11.1%} {ev_recall:>11.1%}")
    
    print(f"\n{'='*80}")


def save_evaluation_results(overall: OverallMetrics, output_path: str):
    """Save evaluation results to JSON file."""
    results = {
        "config": {
            "max_pages_threshold": overall.max_pages_threshold,
            "charts_filtered_out": overall.charts_filtered_out,
            "pipeline_stages": ["Node 2: Classification", "Node 3: MEAT/TAMPER", "Node 4: Spans", "Node 5: LLM-Judge"]
        },
        "summary": {
            "total_charts": overall.total_charts,
            "total_pages": overall.total_pages,
            "total_paragraphs": overall.total_paragraphs,
            "total_evidence": overall.total_evidence,
            "matched_evidence": overall.matched_evidence,
        },
        "node2_classification": {
            "diagnosis": overall.total_diagnosis,
            "support": overall.total_support,
            "other": overall.total_other,
        },
        "node3_meat_tamper": {
            "diagnoses_with_support": overall.total_diagnoses_with_support,
            "diagnoses_without_support": overall.total_diagnoses_without_support,
        },
        "node4_spans": {
            "total_spans": overall.total_spans,
        },
        "node5_llm_judge": {
            "validated_spans": overall.total_validated_spans,
            "rejected_spans": overall.total_rejected_spans,
            "validation_rate": overall.total_validated_spans / overall.total_spans if overall.total_spans > 0 else 0,
        },
        "paragraph_level_recall": {
            "true_positives": overall.total_para_true_positives,
            "false_negatives": overall.total_para_false_negatives,
            "recall": overall.para_recall,
        },
        "span_match_recall": {
            "description": "Evidence found matching span on same page (text match only)",
            "true_positives": overall.total_span_match_true_positives,
            "false_negatives": overall.total_span_match_false_negatives,
            "recall": overall.span_match_recall,
        },
        "evidence_dx_recall": {
            "description": "Span matched + DX code matched exactly",
            "true_positives": overall.total_evidence_true_positives,
            "false_negatives": overall.total_evidence_false_negatives,
            "recall": overall.evidence_recall,
        },
        "per_chart": [
            {
                "chart_id": m.chart_id,
                "num_pages": m.num_pages,
                "total_paragraphs": m.total_paragraphs,
                "total_evidence": m.total_evidence,
                "matched_evidence": m.matched_evidence,
                "node2_classification": {
                    "diagnosis_count": m.diagnosis_count,
                    "support_count": m.support_count,
                    "other_count": m.other_count,
                },
                "node3_meat_tamper": {
                    "diagnoses_with_support": m.diagnoses_with_support,
                    "diagnoses_without_support": m.diagnoses_without_support,
                },
                "node4_spans": {
                    "total_spans": m.total_spans,
                },
                "node5_llm_judge": {
                    "validated_spans": m.validated_spans,
                    "rejected_spans": m.rejected_spans,
                    "unique_validated_para_ids": m.unique_validated_para_ids,
                },
                "paragraph_level_recall": {
                    "true_positives": m.para_true_positives,
                    "false_negatives": m.para_false_negatives,
                    "recall": m.para_recall,
                },
                "span_match_recall": {
                    "true_positives": m.span_match_true_positives,
                    "false_negatives": m.span_match_false_negatives,
                    "recall": m.span_match_recall,
                },
                "evidence_dx_recall": {
                    "true_positives": m.evidence_true_positives,
                    "false_negatives": m.evidence_false_negatives,
                    "recall": m.evidence_recall,
                },
                "missed_paragraphs": m.missed_evidence,
                "missed_evidence_codes": m.missed_evidence_codes,
            }
            for m in overall.chart_metrics
        ]
    }
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")


# ============================================================================
# Main Entry Point
# ============================================================================

def setup_logging(log_level: str = "INFO"):
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    # Suppress verbose logs from Google libraries
    logging.getLogger('google').setLevel(logging.ERROR)
    logging.getLogger('google.auth').setLevel(logging.ERROR)
    logging.getLogger('google.api_core').setLevel(logging.ERROR)
    logging.getLogger('google.cloud').setLevel(logging.ERROR)
    logging.getLogger('google_genai').setLevel(logging.ERROR)
    logging.getLogger('httpx').setLevel(logging.WARNING)


def run_evaluation(
    num_charts: int = 10,
    chart_ids: List[str] = None,
    max_pages: int = None,
    fuzzy_threshold: float = None,
    case_sensitive: bool = None,
    use_cascading_threshold: bool = True,
    min_fuzzy_threshold: float = 0.70,
    output_path: str = None,
    verbose: bool = True,
) -> OverallMetrics:
    """
    Run the LangGraph full pipeline evaluation (through Node 5).
    
    Pipeline stages evaluated:
    - Node 2: 3-bucket classification (DIAGNOSIS, SUPPORT, OTHER)
    - Node 3: MEAT/TAMPER correlation
    - Node 4: Span extraction + Hybrid search
    - Node 5: LLM-as-Judge validation (CMS-HCC/RxHCC filtering)
    
    Args:
        num_charts: Number of charts to evaluate (used only if chart_ids not provided)
        chart_ids: Specific chart IDs to evaluate (overrides num_charts)
        max_pages: Maximum pages per chart (None = no limit)
        fuzzy_threshold: Starting threshold for fuzzy matching
        case_sensitive: Case sensitive matching
        use_cascading_threshold: Try progressively lower thresholds
        min_fuzzy_threshold: Minimum threshold for cascading
        output_path: Path to save results JSON
        verbose: Print per-chart metrics
    
    Returns:
        OverallMetrics with all evaluation results
    """
    logger = logging.getLogger(__name__)
    
    logger.info(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           LANGGRAPH FULL PIPELINE EVALUATION (Through Node 5)                ║
║                           Focus: RECALL METRICS                              ║
║                                                                              ║
║   Pipeline: Node 2 (Classification) → Node 3 (MEAT/TAMPER) →                 ║
║             Node 4 (Spans + Hybrid Search) → Node 5 (LLM-as-Judge)           ║
║                                                                              ║
║   Note: Diagnoses not matching CMS-HCC/RxHCC codes are filtered at Node 5    ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
    
    # Step 1: Load evidence data
    logger.info("1. Loading evidence data...")
    evidence_loader = EvidenceDataLoader(cleaning_level='standard')
    
    if not evidence_loader.load_evidence_data():
        logger.error("Failed to load evidence data. Exiting.")
        return None
    
    # Step 2: Initialize GCS loader and determine charts
    logger.info("\n2. Determining charts to evaluate...")
    gcs_loader = GCSHOCRLoader(CONFIG.GCS_BUCKET_NAME)
    
    if chart_ids:
        logger.info(f"   Using {len(chart_ids)} chart IDs provided by user")
        selected_charts = chart_ids
    else:
        logger.info(f"   Auto-selecting {num_charts} charts with evidence...")
        selected_charts = get_validated_chart_list(
            evidence_loader,
            gcs_loader,
            target_count=num_charts
        )
    
    if not selected_charts:
        logger.error("No charts available for evaluation.")
        return None
    
    logger.info(f"   Selected {len(selected_charts)} charts for evaluation")
    if max_pages:
        logger.info(f"   Page filter: <= {max_pages} pages")
    
    # Step 3: Run evaluation
    logger.info("\n3. Running evaluation...")
    
    evaluator = LangGraphEvaluator(
        fuzzy_threshold=fuzzy_threshold,
        case_sensitive=case_sensitive,
        use_cascading_threshold=use_cascading_threshold,
        min_fuzzy_threshold=min_fuzzy_threshold,
    )
    
    overall_metrics = evaluator.evaluate_charts(
        chart_ids=selected_charts,
        evidence_loader=evidence_loader,
        gcs_loader=gcs_loader,
        max_pages=max_pages,
        verbose=verbose,
    )
    
    # Step 4: Print results
    print_overall_metrics(overall_metrics)
    
    # Step 5: Save results if output path provided
    if output_path:
        save_evaluation_results(overall_metrics, output_path)
    
    return overall_metrics


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description='Evaluate LangGraph full pipeline (through Node 5: LLM-as-Judge) against ground truth evidence. '
                    'Runs Nodes 2-5: Classification → MEAT/TAMPER → Spans + Hybrid Search → LLM-Judge validation. '
                    'Diagnoses not matching CMS-HCC/RxHCC codes are filtered at Node 5. Focus: RECALL metrics.'
    )
    
    # Chart selection
    parser.add_argument(
        '--num-charts', '-n',
        type=int,
        default=10,
        help='Number of charts to evaluate (default: 10)'
    )
    parser.add_argument(
        '--chart-ids', '-c',
        type=str,
        nargs='+',
        help='Specific chart IDs to evaluate'
    )
    
    # Page filtering
    parser.add_argument(
        '--max-pages', '-p',
        type=int,
        default=None,
        help='Maximum pages per chart (e.g., 15 to only include charts with <=15 pages)'
    )
    
    # Matching thresholds
    parser.add_argument(
        '--fuzzy-threshold',
        type=float,
        default=None,
        help='Fuzzy matching threshold (default: CONFIG.FUZZY_MATCH_THRESHOLD)'
    )
    parser.add_argument(
        '--no-cascading',
        action='store_true',
        help='Disable cascading threshold matching'
    )
    parser.add_argument(
        '--min-fuzzy-threshold',
        type=float,
        default=0.70,
        help='Minimum fuzzy threshold for cascading (default: 0.70)'
    )
    
    # Output
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Path to save results JSON'
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress per-chart output'
    )
    parser.add_argument(
        '--log-level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level (default: INFO)'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Run evaluation
    run_evaluation(
        num_charts=args.num_charts,
        chart_ids=args.chart_ids,
        max_pages=args.max_pages,
        fuzzy_threshold=args.fuzzy_threshold,
        use_cascading_threshold=not args.no_cascading,
        min_fuzzy_threshold=args.min_fuzzy_threshold,
        output_path=args.output,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
