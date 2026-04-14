"""
Window-Based Triplet Dataset Generation with DX Descriptions

Generates 4 combinations (W-W-W, W-W-D, W-D-W, W-D-D) using evidence windows
and dx_descriptions while preserving evidence-based semantic grouping.
"""

import json
import logging
import random
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set, Optional

import numpy as np
from tqdm import tqdm

from config import CONFIG
from filtration_tracker import FiltrationTracker


@dataclass
class WindowTripletExample:
    """Window-based triplet with combination type"""
    # Text fields
    anchor_text: str
    positive_text: str
    negative_text: str
    
    # DX codes
    anchor_dx_code: str
    positive_dx_code: str
    negative_dx_code: str
    
    # Evidence IDs (for tracking)
    anchor_evidence_id: str
    positive_evidence_id: str
    negative_evidence_id: str
    
    # Chart IDs
    anchor_chart_id: str
    positive_chart_id: str
    negative_chart_id: str
    
    # Combination and difficulty
    combination_type: str  # 'W-W-W', 'W-W-D', 'W-D-W', 'W-D-D'
    triplet_difficulty: str  # 'easy', 'medium', 'hard'


@dataclass
class WindowTripletStats:
    """Statistics for triplet generation"""
    total_triplets: int = 0
    unique_dx_codes: int = 0
    unique_evidence_ids: int = 0
    combination_counts: Dict[str, int] = field(default_factory=dict)
    difficulty_counts: Dict[str, int] = field(default_factory=dict)


class TripletIndexBuilder:
    """Index builder for evidence windows"""
    
    def __init__(self):
        self.dx_code_index = defaultdict(list)
        self.chart_index = defaultdict(lambda: defaultdict(list))
        self.evidence_index = defaultdict(lambda: defaultdict(list))
        self.evidence_dx_index = defaultdict(lambda: defaultdict(list))
        self.code_family_index = defaultdict(set)
        self.logger = logging.getLogger(__name__)
    
    def build_comprehensive_index(self, evidence_windows_file: str, 
                                   tracker: Optional[FiltrationTracker] = None) -> Tuple[Dict, Dict, Dict, Dict, Dict]:
        """Build indices for triplet generation with filtration tracking"""
        self.logger.info("   Building indices for triplet generation...")
        
        total_windows = 0
        unique_evidences = set()
        unique_charts = set()
        windows_without_evidence_id = 0
        windows_empty_text = 0
        
        with open(evidence_windows_file, 'r') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    
                    # Track window read
                    if tracker:
                        tracker.track_window_read()
                    
                    # Skip if no evidence_id
                    if not record.get('evidence_id'):
                        windows_without_evidence_id += 1
                        if tracker:
                            tracker.track_window_no_evidence_id()
                        continue
                    
                    # Skip if empty text
                    window_text = record.get('window_text', '').strip()
                    if not window_text:
                        windows_empty_text += 1
                        if tracker:
                            tracker.track_window_empty_text()
                        continue
                    
                    # Create window record with all metadata
                    window_record = {
                        'text': window_text,
                        'chart_id': record['chart_id'],
                        'window_type': record.get('window_type', 'unknown'),
                        'evidence_position': record.get('evidence_position', 'unknown'),
                        'evidence_text': record.get('evidence_text', ''),
                        'evidence_id': record.get('evidence_id', ''),
                        'dx_description': record.get('dx_description', ''),
                        'dx_code': record['dx_code'].upper(),  # Normalize to uppercase
                        'para_id': record.get('para_id', ''),
                        'page_number': record.get('page_number', 0)
                    }
                    
                    dx_code = record['dx_code'].upper()  # Normalize to uppercase
                    evidence_id = record['evidence_id']
                    
                    # Primary index by DX code
                    self.dx_code_index[dx_code].append(window_record)
                    
                    # Index by chart and DX code
                    self.chart_index[record['chart_id']][dx_code].append(window_record)
                    
                    # Index by evidence ID and DX code (CRITICAL for semantic grouping)
                    self.evidence_dx_index[evidence_id][dx_code].append(window_record)
                    
                    # Legacy index by evidence ID
                    self.evidence_index[evidence_id][dx_code].append(window_record)
                    unique_evidences.add(evidence_id)
                    
                    # Track code families
                    code_family = dx_code[:3] if len(dx_code) >= 3 else dx_code
                    self.code_family_index[code_family].add(dx_code)
                    
                    unique_charts.add(record['chart_id'])
                    total_windows += 1
                    
                    # Track successful index
                    if tracker:
                        tracker.track_window_indexed()
        
        # Detect multi-label evidence
        multilabel_evidence = set()
        for evidence_id, dx_dict in self.evidence_dx_index.items():
            if len(dx_dict) > 1:  # Multiple dx_codes for same evidence
                multilabel_evidence.add(evidence_id)
        
        # Calculate evidence stats for tracker
        if tracker:
            single_window_evidences = 0
            multi_window_evidences = 0
            for evidence_id, dx_dict in self.evidence_dx_index.items():
                total_windows_for_evidence = sum(len(windows) for windows in dx_dict.values())
                if total_windows_for_evidence < 2:
                    single_window_evidences += 1
                else:
                    multi_window_evidences += 1
            tracker.set_evidence_stats(
                total=len(unique_evidences),
                single_window=single_window_evidences,
                multiple_windows=multi_window_evidences
            )
            tracker.set_dx_code_count(len(self.dx_code_index))
        
        self.logger.info(f"   Indexed {total_windows:,} evidence windows")
        if windows_without_evidence_id > 0:
            self.logger.info(f"   Skipped {windows_without_evidence_id:,} windows without evidence_id")
        if windows_empty_text > 0:
            self.logger.info(f"   Skipped {windows_empty_text:,} windows with empty text")
        self.logger.info(f"   Unique diagnosis codes: {len(self.dx_code_index)}")
        self.logger.info(f"   Unique charts: {len(unique_charts)}")
        self.logger.info(f"   Unique evidence IDs: {len(unique_evidences)}")
        self.logger.info(f"   Multi-label evidence: {len(multilabel_evidence):,} instances")
        self.logger.info(f"   Code families: {len(self.code_family_index)}")
        
        return (self.dx_code_index, self.chart_index, 
                self.evidence_index, self.code_family_index,
                self.evidence_dx_index, multilabel_evidence)


class WindowNegativeSampler:
    """Sampler for negative windows and descriptions"""
    
    def __init__(self, hard_ratio: float = None, semi_hard_ratio: float = None,
                 evidence_dx_index: Dict = None, multilabel_evidence: set = None):
        self.hard_ratio = hard_ratio or CONFIG.HARD_NEGATIVE_RATIO
        self.semi_hard_ratio = semi_hard_ratio or CONFIG.SEMI_HARD_NEGATIVE_RATIO
        self.evidence_dx_index = evidence_dx_index or {}
        self.multilabel_evidence = multilabel_evidence or set()
        
        # Pre-compute sibling codes for multi-label evidence (performance optimization)
        self.sibling_codes_cache = {}
        for evidence_id in self.multilabel_evidence:
            self.sibling_codes_cache[evidence_id] = set(
                self.evidence_dx_index.get(evidence_id, {}).keys()
            )
        self.easy_ratio = 1.0 - self.hard_ratio - self.semi_hard_ratio
        self.logger = logging.getLogger(__name__)
        
        # Debug output (using print to ensure visibility)
        print(f"\n{'='*60}")
        print(f"WindowNegativeSampler Debug:")
        print(f"  Multi-label evidence count: {len(self.multilabel_evidence)}")
        print(f"  Sibling codes cache size: {len(self.sibling_codes_cache)}")
        if self.sibling_codes_cache:
            sample_eid = list(self.sibling_codes_cache.keys())[0]
            print(f"  Sample evidence: {sample_eid[:60]}...")
            print(f"  Sibling codes: {self.sibling_codes_cache[sample_eid]}")
        print(f"{'='*60}\n")
    
    def sample_negative_windows(self, anchor_evidence_id: str, anchor_code: str,
                               dx_code_index: Dict, code_family_index: Dict,
                               num_negatives: int = 3) -> List[Tuple[Dict, str]]:
        """Sample negative windows with difficulty labels"""
        negatives = []
        anchor_family = anchor_code[:3] if len(anchor_code) >= 3 else anchor_code
        
        # Calculate counts for each difficulty
        n_hard = max(1, int(num_negatives * self.hard_ratio))
        n_semi = max(1, int(num_negatives * self.semi_hard_ratio))
        n_easy = max(1, num_negatives - n_hard - n_semi)
        
        # Hard negatives - same family
        hard_negs = self._sample_from_family(
            anchor_evidence_id, anchor_code, anchor_family,
            code_family_index, dx_code_index, n_hard, 'hard'
        )
        negatives.extend(hard_negs)
        
        # Semi-hard negatives - random
        semi_negs = self._sample_semi_hard(
            anchor_evidence_id, anchor_code, dx_code_index, n_semi
        )
        negatives.extend(semi_negs)
        
        # Easy negatives - different families
        easy_negs = self._sample_easy(
            anchor_evidence_id, anchor_code, anchor_family,
            dx_code_index, n_easy
        )
        negatives.extend(easy_negs)
        
        return negatives[:num_negatives]
    
    def sample_negative_descriptions(self, anchor_code: str, dx_code_index: Dict,
                                    code_family_index: Dict, 
                                    num_negatives: int = 3) -> List[Tuple[str, str, str]]:
        """Sample negative descriptions from windows"""
        
        # Extract unique descriptions
        dx_descriptions = {}
        for code, windows in dx_code_index.items():
            if code != anchor_code and windows and 'dx_description' in windows[0]:
                desc = windows[0]['dx_description']
                if desc:
                    dx_descriptions[code] = desc
        
        if not dx_descriptions:
            return []
        
        negatives = []
        anchor_family = anchor_code[:3] if len(anchor_code) >= 3 else anchor_code
        
        # Calculate counts
        n_hard = max(1, int(num_negatives * self.hard_ratio))
        n_semi = max(1, int(num_negatives * self.semi_hard_ratio))
        n_easy = max(1, num_negatives - n_hard - n_semi)
        
        # Categorize codes by difficulty
        same_family_codes = [
            code for code in code_family_index.get(anchor_family, set())
            if code != anchor_code and code in dx_descriptions
        ]
        
        different_family_codes = [
            code for code in dx_descriptions.keys()
            if code[:3] != anchor_family
        ]
        
        # Sample hard negatives
        for _ in range(min(n_hard, len(same_family_codes))):
            if same_family_codes:
                code = random.choice(same_family_codes)
                negatives.append((dx_descriptions[code], code, 'hard'))
                same_family_codes.remove(code)
        
        # Sample semi-hard negatives
        semi_candidates = same_family_codes + different_family_codes
        for _ in range(min(n_semi, len(semi_candidates))):
            if semi_candidates:
                code = random.choice(semi_candidates)
                negatives.append((dx_descriptions[code], code, 'medium'))
                semi_candidates.remove(code)
        
        # Sample easy negatives
        for _ in range(min(n_easy, len(different_family_codes))):
            if different_family_codes:
                code = random.choice(different_family_codes)
                negatives.append((dx_descriptions[code], code, 'easy'))
                different_family_codes.remove(code)
        
        return negatives[:num_negatives]
    
    def _sample_from_family(self, anchor_evidence_id, anchor_code, anchor_family,
                           code_family_index, dx_code_index, n_samples, difficulty):
        """Sample windows from same ICD family, excluding multi-label siblings"""
        negatives = []
        
        # Get sibling codes to exclude (pre-computed for performance)
        sibling_codes = self.sibling_codes_cache.get(anchor_evidence_id, set())
        
        # Filter same-family codes: exclude anchor AND sibling codes
        same_family_codes = [
            code for code in code_family_index.get(anchor_family, set())
            if code != anchor_code 
            and code in dx_code_index
            and code not in sibling_codes  # ← FIX: Exclude siblings BEFORE sampling
        ]
        
        for _ in range(n_samples):
            if not same_family_codes:
                break
            neg_code = random.choice(same_family_codes)
            
            # Filter candidates: exclude same evidence_id
            candidates = [
                w for w in dx_code_index[neg_code]
                if w.get('evidence_id') != anchor_evidence_id
            ]
            if candidates:
                negatives.append((random.choice(candidates), difficulty))
        
        return negatives
    
    def _sample_semi_hard(self, anchor_evidence_id, anchor_code, dx_code_index, n_samples):
        """Sample semi-hard negatives"""
        negatives = []
        
        # Get sibling codes to exclude
        sibling_codes = self.sibling_codes_cache.get(anchor_evidence_id, set())
        
        # Exclude anchor code AND sibling codes from pool
        all_codes = [
            c for c in dx_code_index.keys() 
            if c != anchor_code
            and c not in sibling_codes  # ← FIX: Exclude siblings BEFORE sampling
        ]
        
        for _ in range(n_samples):
            if not all_codes:
                break
            neg_code = random.choice(all_codes)
            candidates = [
                w for w in dx_code_index[neg_code]
                if w.get('evidence_id') != anchor_evidence_id
            ]
            if candidates:
                negatives.append((random.choice(candidates), 'medium'))
        
        return negatives
    
    def _sample_easy(self, anchor_evidence_id, anchor_code, anchor_family,
                    dx_code_index, n_samples):
        """Sample easy negatives from different families"""
        negatives = []
        
        # Get sibling codes to exclude
        sibling_codes = self.sibling_codes_cache.get(anchor_evidence_id, set())
        
        # Exclude different family codes that are also siblings
        different_codes = [
            c for c in dx_code_index.keys()
            if c[:3] != anchor_family 
            and c != anchor_code
            and c not in sibling_codes  # ← FIX: Exclude siblings BEFORE sampling
        ]
        
        for _ in range(n_samples):
            if not different_codes:
                break
            neg_code = random.choice(different_codes)
            candidates = [
                w for w in dx_code_index[neg_code]
                if w.get('evidence_id') != anchor_evidence_id
            ]
            if candidates:
                negatives.append((random.choice(candidates), 'easy'))
        
        return negatives


class WindowTripletGenerator:
    """Generator with sqrt balancing and evidence-based semantic grouping"""
    
    def __init__(self, max_triplets_per_evidence: int = None, max_triplets_per_code: int = None,
                 negatives_per_pair: int = None,
                 evidence_dx_index: Dict = None, multilabel_evidence: set = None,
                 tracker: Optional[FiltrationTracker] = None):
        self.max_triplets_per_evidence = max_triplets_per_evidence or CONFIG.MAX_TRIPLETS_PER_EVIDENCE
        self.max_triplets_per_code = max_triplets_per_code or CONFIG.MAX_TRIPLETS_PER_CODE
        self.min_triplets_per_code = 10  # Minimum triplets per code for sqrt balancing
        self.negatives_per_pair = negatives_per_pair or 3
        self.combination_weights = CONFIG.TRIPLET_COMBINATION_WEIGHTS
        self.evidence_dx_index = evidence_dx_index or {}
        self.multilabel_evidence = multilabel_evidence or set()
        self.tracker = tracker  # Filtration tracker
        self.sampler = WindowNegativeSampler(
            evidence_dx_index=evidence_dx_index,
            multilabel_evidence=multilabel_evidence
        )
        self.stats = WindowTripletStats()
        self.logger = logging.getLogger(__name__)
        self.seen_texts = set()  # Track unique window texts globally
    
    def generate_window_triplets(self, dx_code_index: Dict, code_family_index: Dict,
                                evidence_dx_index: Dict, multilabel_evidence: set = None) -> List[WindowTripletExample]:
        """Generate triplets with sqrt class balancing"""
        
        # Reset seen texts for new generation
        self.seen_texts = set()
        
        # Store multi-label info if not already set
        if multilabel_evidence is not None:
            self.multilabel_evidence = multilabel_evidence
            self.sampler.multilabel_evidence = multilabel_evidence
        
        # Analyze distribution
        code_evidence_map = self._analyze_distribution(evidence_dx_index)
        
        # Calculate sqrt-based budgets
        code_budgets = self._calculate_sqrt_budgets(code_evidence_map)
        
        # NEW: Track budget and evidence distribution
        if self.tracker:
            evidences_per_code = {code: len(evidences) for code, evidences in code_evidence_map.items()}
            self.tracker.set_budget_info(code_budgets, evidences_per_code)
        
        # Track usage
        code_usage = defaultdict(int)
        all_triplets = []
        
        self.logger.info("Generating window-based triplets with sqrt balancing...")
        
        # FIX: Process by DX code first (not evidence) to scope deduplication correctly
        # Group evidences by dx_code
        dx_code_to_evidences = defaultdict(list)
        for evidence_id, dx_dict in evidence_dx_index.items():
            for dx_code, windows in dx_dict.items():
                dx_code_to_evidences[dx_code].append((evidence_id, windows))
        
        # Generate by DX code (reset deduplication per code)
        for dx_code, evidence_list in tqdm(dx_code_to_evidences.items(), desc="Processing DX codes"):
            # Reset deduplication for this DX code (fix over-deduplication bug)
            self.seen_texts = set()
            
            for evidence_id, windows in evidence_list:
                
                # Track this evidence-dx combination
                if self.tracker:
                    self.tracker.track_evidence_dx_combination()
                    # Track window count distribution
                    self.tracker.track_window_count(len(windows))
                
                # Deduplicate windows by text (global deduplication)
                original_window_count = len(windows)
                windows = self._deduplicate_windows(windows)
                deduplicated_count = original_window_count - len(windows)
                
                if self.tracker and deduplicated_count > 0:
                    self.tracker.track_window_deduplicated(deduplicated_count)
                
                if not windows:  # All windows were duplicates
                    continue
                
                # Check budget
                if code_usage[dx_code] >= code_budgets[dx_code]:
                    if self.tracker:
                        self.tracker.track_evidence_dx_budget_exhausted()
                    continue
                
                # Calculate quota for this evidence
                remaining_budget = code_budgets[dx_code] - code_usage[dx_code]
                evidence_quota = self._calculate_evidence_quota(
                    dx_code, windows, remaining_budget, code_evidence_map[dx_code]
                )
                
                # NEW: Track quota assignment
                if self.tracker:
                    self.tracker.track_quota_assigned(evidence_quota)
                
                if evidence_quota <= 0:
                    if self.tracker:
                        self.tracker.track_evidence_dx_zero_quota()
                    continue
                
                # Get description
                dx_description = windows[0].get('dx_description', '') if windows else ''
                
                # Generate triplets
                evidence_triplets = self._generate_for_evidence_with_quota(
                    evidence_id, dx_code, windows, dx_description,
                    dx_code_index, code_family_index, evidence_quota
                )
                
                all_triplets.extend(evidence_triplets)
                code_usage[dx_code] += len(evidence_triplets)
        
        # Track final triplet count
        if self.tracker:
            self.tracker.track_final_triplets(len(all_triplets))
            
            # NEW: Track per-code budget utilization
            for dx_code, budget in code_budgets.items():
                generated = code_usage.get(dx_code, 0)
                self.tracker.track_code_generation(dx_code, budget, generated)
                
                # Track waste reasons
                if generated == 0:
                    self.tracker.track_budget_waste('zero_generated_codes', budget)
                elif generated < budget:
                    wasted = budget - generated
                    # Categorize waste
                    if dx_code in code_evidence_map:
                        evidence_count = len(code_evidence_map[dx_code])
                        if evidence_count == 1:
                            self.tracker.track_budget_waste('single_evidence_constraint', wasted)
                        else:
                            self.tracker.track_budget_waste('other_constraints', wasted)
        
        # Log statistics
        self._log_generation_stats(code_usage, code_budgets)
        
        # Update stats
        self._update_stats(all_triplets)
        
        # Final shuffle
        random.shuffle(all_triplets)
        
        return all_triplets
    
    def _analyze_distribution(self, evidence_dx_index: Dict) -> Dict:
        """Analyze evidence distribution per dx_code"""
        
        code_evidence_map = defaultdict(list)
        
        for evidence_id, dx_dict in evidence_dx_index.items():
            for dx_code, windows in dx_dict.items():
                code_evidence_map[dx_code].append({
                    'evidence_id': evidence_id,
                    'window_count': len(windows),
                    'has_description': bool(windows[0].get('dx_description', '') if windows else False)
                })
        
        return dict(code_evidence_map)
    
    def _calculate_sqrt_budgets(self, code_evidence_map: Dict) -> Dict:
        """Calculate per-code budgets using sqrt strategy"""
        
        budgets = {}
        budget_constraints = {
            'codes_hit_min': 0,
            'codes_hit_max': 0,
            'unconstrained_codes': 0,
            'theoretical_budget': 0,
            'actual_budget': 0,
            'lost_to_min_cap': 0,
            'lost_to_max_cap': 0
        }
        
        for dx_code, evidences in code_evidence_map.items():
            evidence_count = len(evidences)
            
            # Square root scaling
            base = int(math.sqrt(evidence_count) * 90)  # Scaling factor (increased from 30)
            budget_constraints['theoretical_budget'] += base
            
            # Apply min/max constraints
            if base < self.min_triplets_per_code:
                budget = self.min_triplets_per_code
                budget_constraints['codes_hit_min'] += 1
                budget_constraints['lost_to_min_cap'] += (self.min_triplets_per_code - base)
            elif base > self.max_triplets_per_code:
                budget = self.max_triplets_per_code
                budget_constraints['codes_hit_max'] += 1
                budget_constraints['lost_to_max_cap'] += (base - self.max_triplets_per_code)
            else:
                budget = base
                budget_constraints['unconstrained_codes'] += 1
            
            budgets[dx_code] = budget
            budget_constraints['actual_budget'] += budget
        
        total_budget = sum(budgets.values())
        self.logger.info(f"Total triplet budget: {total_budget:,} triplets")
        self.logger.info(f"  Theoretical (sqrt*90): {budget_constraints['theoretical_budget']:,}")
        self.logger.info(f"  Codes hit MIN limit: {budget_constraints['codes_hit_min']:,}")
        self.logger.info(f"  Codes hit MAX limit: {budget_constraints['codes_hit_max']:,}")
        self.logger.info(f"  Unconstrained codes: {budget_constraints['unconstrained_codes']:,}")
        
        # Store budget constraints for tracking
        if self.tracker:
            self.tracker.set_budget_constraints(budget_constraints)
        
        # Log distribution
        sorted_budgets = sorted(budgets.items(), key=lambda x: x[1], reverse=True)
        self.logger.info("Top 10 code budgets:")
        for code, budget in sorted_budgets[:10]:
            evidence_count = len(code_evidence_map[code])
            self.logger.info(f"  {code}: {budget} triplets (from {evidence_count} evidences)")
        
        return budgets
    
    def _deduplicate_windows(self, windows: List) -> List:
        """Remove windows with duplicate text (keep first occurrence)"""
        deduplicated = []
        
        for window in windows:
            text_key = window['text'].strip()
            if text_key not in self.seen_texts:
                self.seen_texts.add(text_key)
                deduplicated.append(window)
        
        return deduplicated
    
    def _calculate_evidence_quota(self, dx_code: str, windows: List, 
                                  remaining_budget: int, code_evidences: List) -> int:
        """Calculate quota for this evidence"""
        
        total_windows = sum(e['window_count'] for e in code_evidences)
        this_windows = len(windows)
        
        if total_windows == 0:
            return 0
        
        # Proportional share based on window count
        window_ratio = this_windows / total_windows
        quota = int(remaining_budget * window_ratio)
        
        # Ensure minimum if we have pairs
        if len(windows) >= 2:
            quota = max(quota, 3)
        
        return min(quota, remaining_budget)
    
    def _generate_for_evidence_with_quota(self, evidence_id: str, dx_code: str,
                                          windows: List, dx_description: str,
                                          dx_code_index: Dict, code_family_index: Dict,
                                          quota: int) -> List[WindowTripletExample]:
        """Generate triplets for evidence within quota"""
        
        triplets = []
        
        has_description = bool(dx_description)
        
        # Distribute quota across combinations
        combo_quotas = {
            combo: int(quota * weight)
            for combo, weight in self.combination_weights.items()
        }
        
        # NEW: Track quota allocation per combination
        if self.tracker:
            for combo, combo_quota in combo_quotas.items():
                self.tracker.track_quota_allocated(combo, combo_quota)
        
        # Generate W-W-W (positives come from OTHER evidences, so single-window evidences can participate)
        if combo_quotas.get('W-W-W', 0) > 0:
            www_triplets = self._generate_www(
                evidence_id, dx_code, windows,
                dx_code_index, code_family_index,
                combo_quotas['W-W-W']
            )
            triplets.extend(www_triplets)
        
        # Generate W-W-D (positives come from OTHER evidences, so single-window evidences can participate)
        if has_description and combo_quotas.get('W-W-D', 0) > 0:
            wwd_triplets = self._generate_wwd(
                evidence_id, dx_code, windows, dx_description,
                dx_code_index, code_family_index,
                combo_quotas['W-W-D']
            )
            triplets.extend(wwd_triplets)
        
        # Generate W-D-W
        if has_description and combo_quotas.get('W-D-W', 0) > 0:
            wdw_triplets = self._generate_wdw(
                evidence_id, dx_code, windows, dx_description,
                dx_code_index, code_family_index,
                combo_quotas['W-D-W']
            )
            triplets.extend(wdw_triplets)
        
        # Generate W-D-D
        if has_description and combo_quotas.get('W-D-D', 0) > 0:
            wdd_triplets = self._generate_wdd(
                evidence_id, dx_code, windows, dx_description,
                dx_code_index, code_family_index,
                combo_quotas['W-D-D']
            )
            triplets.extend(wdd_triplets)
        
        # Trim to quota to ensure fair distribution across evidences
        return triplets[:quota]
    
    def _generate_www(self, evidence_id, dx_code, windows, 
                     dx_code_index, code_family_index, limit):
        """Generate W-W-W triplets (positive from DIFFERENT evidence)"""
        triplets = []
        
        # Get candidate positive windows from OTHER evidence with SAME dx_code
        positive_candidates = [
            w for w in dx_code_index.get(dx_code, [])
            if w.get('evidence_id') != evidence_id  # ← CRITICAL: Different evidence
        ]
        
        if not positive_candidates:
            # No other evidence for this dx_code, skip W-W-W generation
            # Track this filtration
            if self.tracker:
                self.tracker.track_www_no_cross_evidence()
            return triplets
        
        # Generate triplets using current windows as anchors
        # FIX: Allow multiple triplets per anchor by continuing until limit reached
        attempt_count = 0
        max_attempts = limit * 3  # Prevent infinite loops
        
        while len(triplets) < limit and attempt_count < max_attempts:
            # Cycle through anchors
            anchor_window = windows[attempt_count % len(windows)]
            attempt_count += 1
            
            # Track attempt
            if self.tracker:
                self.tracker.track_attempt('W-W-W')
            
            # Track candidate
            if self.tracker:
                self.tracker.track_www_candidate()
            
            # Sample positive from different evidence
            positive_window = random.choice(positive_candidates)
            
            # Skip if texts are identical (same text in different locations/charts)
            if anchor_window['text'].strip() == positive_window['text'].strip():
                if self.tracker:
                    self.tracker.track_www_same_text()
                continue
            
            # Sample negative
            neg_windows = self.sampler.sample_negative_windows(
                evidence_id, dx_code, dx_code_index, code_family_index, 1
            )
            
            for neg_window, difficulty in neg_windows:
                triplet = WindowTripletExample(
                    anchor_text=anchor_window['text'],
                    positive_text=positive_window['text'],
                    negative_text=neg_window['text'],
                    anchor_dx_code=dx_code,
                    positive_dx_code=dx_code,
                    negative_dx_code=neg_window.get('dx_code', 'unknown'),
                    anchor_evidence_id=evidence_id,
                    positive_evidence_id=positive_window.get('evidence_id', ''),
                    negative_evidence_id=neg_window.get('evidence_id', ''),
                    anchor_chart_id=anchor_window['chart_id'],
                    positive_chart_id=positive_window.get('chart_id', ''),
                    negative_chart_id=neg_window.get('chart_id', ''),
                    combination_type='W-W-W',
                    triplet_difficulty=difficulty
                )
                triplets.append(triplet)
                
                # Track successful generation
                if self.tracker:
                    self.tracker.track_www_generated()
                
                if len(triplets) >= limit:
                    return triplets
        
        return triplets
    
    def _generate_wwd(self, evidence_id, dx_code, windows, dx_description,
                     dx_code_index, code_family_index, limit):
        """Generate W-W-D triplets (positive window from DIFFERENT evidence)"""
        triplets = []
        
        # Get candidate positive windows from OTHER evidence with SAME dx_code
        positive_candidates = [
            w for w in dx_code_index.get(dx_code, [])
            if w.get('evidence_id') != evidence_id  # ← CRITICAL: Different evidence
        ]
        
        if not positive_candidates:
            # No other evidence for this dx_code, skip W-W-D generation
            if self.tracker:
                self.tracker.track_wwd_no_cross_evidence()
            return triplets
        
        # Generate triplets using current windows as anchors
        # FIX: Allow multiple triplets per anchor by continuing until limit reached
        attempt_count = 0
        max_attempts = limit * 3  # Prevent infinite loops
        
        while len(triplets) < limit and attempt_count < max_attempts:
            # Cycle through anchors
            anchor_window = windows[attempt_count % len(windows)]
            attempt_count += 1
            
            # Track attempt
            if self.tracker:
                self.tracker.track_attempt('W-W-D')
            
            # Track candidate
            if self.tracker:
                self.tracker.track_wwd_candidate()
            
            # Sample positive from different evidence
            positive_window = random.choice(positive_candidates)
            
            # Skip if texts are identical (same text in different locations/charts)
            if anchor_window['text'].strip() == positive_window['text'].strip():
                if self.tracker:
                    self.tracker.track_wwd_same_text()
                continue
            
            # Sample negative description
            neg_descriptions = self.sampler.sample_negative_descriptions(
                dx_code, dx_code_index, code_family_index, 1
            )
            
            for neg_desc, neg_code, difficulty in neg_descriptions:
                triplet = WindowTripletExample(
                    anchor_text=anchor_window['text'],
                    positive_text=positive_window['text'],
                    negative_text=neg_desc,
                    anchor_dx_code=dx_code,
                    positive_dx_code=dx_code,
                    negative_dx_code=neg_code,
                    anchor_evidence_id=evidence_id,
                    positive_evidence_id=positive_window.get('evidence_id', ''),
                    negative_evidence_id='',
                    anchor_chart_id=anchor_window['chart_id'],
                    positive_chart_id=positive_window.get('chart_id', ''),
                    negative_chart_id='',
                    combination_type='W-W-D',
                    triplet_difficulty=difficulty
                )
                triplets.append(triplet)
                
                # Track successful generation
                if self.tracker:
                    self.tracker.track_wwd_generated()
                
                if len(triplets) >= limit:
                    return triplets
        
        return triplets
    
    def _generate_wdw(self, evidence_id, dx_code, windows, dx_description,
                     dx_code_index, code_family_index, limit):
        """Generate W-D-W triplets"""
        triplets = []
        
        # FIX: Allow multiple triplets per anchor by cycling through windows
        attempt_count = 0
        max_attempts = limit * 3  # Prevent infinite loops
        
        while len(triplets) < limit and attempt_count < max_attempts:
            # Cycle through windows
            window = windows[attempt_count % len(windows)]
            attempt_count += 1
            
            # Skip if window text is identical to description (avoid duplicate text)
            if window['text'].strip() == dx_description.strip():
                if self.tracker:
                    self.tracker.track_wdw_anchor_equals_description()
                continue
            
            neg_windows = self.sampler.sample_negative_windows(
                evidence_id, dx_code, dx_code_index, code_family_index, 1
            )
            
            for neg_window, difficulty in neg_windows:
                triplet = WindowTripletExample(
                    anchor_text=window['text'],
                    positive_text=dx_description,
                    negative_text=neg_window['text'],
                    anchor_dx_code=dx_code,
                    positive_dx_code=dx_code,
                    negative_dx_code=neg_window.get('dx_code', 'unknown'),
                    anchor_evidence_id=evidence_id,
                    positive_evidence_id=evidence_id,
                    negative_evidence_id=neg_window.get('evidence_id', ''),
                    anchor_chart_id=window['chart_id'],
                    positive_chart_id='',
                    negative_chart_id=neg_window.get('chart_id', ''),
                    combination_type='W-D-W',
                    triplet_difficulty=difficulty
                )
                triplets.append(triplet)
                
                # Track successful generation
                if self.tracker:
                    self.tracker.track_wdw_generated()
                
                if len(triplets) >= limit:
                    return triplets
        
        return triplets
    
    def _generate_wdd(self, evidence_id, dx_code, windows, dx_description,
                     dx_code_index, code_family_index, limit):
        """Generate W-D-D triplets"""
        triplets = []
        
        # FIX: Allow multiple triplets per anchor by cycling through windows
        attempt_count = 0
        max_attempts = limit * 3  # Prevent infinite loops
        
        while len(triplets) < limit and attempt_count < max_attempts:
            # Cycle through windows
            window = windows[attempt_count % len(windows)]
            attempt_count += 1
            
            # Skip if window text is identical to description (avoid duplicate text)
            if window['text'].strip() == dx_description.strip():
                if self.tracker:
                    self.tracker.track_wdd_anchor_equals_description()
                continue
            
            neg_descriptions = self.sampler.sample_negative_descriptions(
                dx_code, dx_code_index, code_family_index, 1
            )
            
            for neg_desc, neg_code, difficulty in neg_descriptions:
                triplet = WindowTripletExample(
                    anchor_text=window['text'],
                    positive_text=dx_description,
                    negative_text=neg_desc,
                    anchor_dx_code=dx_code,
                    positive_dx_code=dx_code,
                    negative_dx_code=neg_code,
                    anchor_evidence_id=evidence_id,
                    positive_evidence_id=evidence_id,
                    negative_evidence_id='',
                    anchor_chart_id=window['chart_id'],
                    positive_chart_id='',
                    negative_chart_id='',
                    combination_type='W-D-D',
                    triplet_difficulty=difficulty
                )
                triplets.append(triplet)
                
                # Track successful generation
                if self.tracker:
                    self.tracker.track_wdd_generated()
                
                if len(triplets) >= limit:
                    return triplets
        
        return triplets
    
    def _update_stats(self, triplets: List[WindowTripletExample]):
        """Update generation statistics"""
        
        unique_dx_codes = set()
        unique_evidence_ids = set()
        
        for triplet in triplets:
            unique_dx_codes.add(triplet.anchor_dx_code)
            unique_dx_codes.add(triplet.negative_dx_code)
            unique_evidence_ids.add(triplet.anchor_evidence_id)
            
            # Update combination counts
            self.stats.combination_counts[triplet.combination_type] = \
                self.stats.combination_counts.get(triplet.combination_type, 0) + 1
            
            # Update difficulty counts
            self.stats.difficulty_counts[triplet.triplet_difficulty] = \
                self.stats.difficulty_counts.get(triplet.triplet_difficulty, 0) + 1
        
        self.stats.total_triplets = len(triplets)
        self.stats.unique_dx_codes = len(unique_dx_codes)
        self.stats.unique_evidence_ids = len(unique_evidence_ids)
    
    def _log_generation_stats(self, code_usage: Dict, code_budgets: Dict):
        """Log triplet generation statistics"""
        
        self.logger.info("\nTriplet Generation Summary:")
        self.logger.info(f"  Total triplets: {self.stats.total_triplets:,}")
        self.logger.info(f"  Unique DX codes: {self.stats.unique_dx_codes}")
        self.logger.info(f"  Unique evidence IDs: {self.stats.unique_evidence_ids}")
        self.logger.info(f"\n  Combination distribution:")
        for combo, count in self.stats.combination_counts.items():
            pct = 100 * count / max(self.stats.total_triplets, 1)
            self.logger.info(f"    {combo}: {count:,} ({pct:.1f}%)")
        self.logger.info(f"\n  Difficulty distribution:")
        for diff, count in self.stats.difficulty_counts.items():
            pct = 100 * count / max(self.stats.total_triplets, 1)
            self.logger.info(f"    {diff}: {count:,} ({pct:.1f}%)")
        
        # Log codes that hit their budget
        codes_at_budget = sum(1 for usage in code_usage.values() if usage >= code_budgets.get(usage, 0))
        if codes_at_budget > 0:
            self.logger.info(f"\n  Codes that reached budget limit: {codes_at_budget}")
        """Log generation statistics"""
        
        used_counts = list(code_usage.values())
        budget_counts = list(code_budgets.values())
        
        self.logger.info(f"""
Generation Statistics:
- Codes with triplets: {len([c for c in used_counts if c > 0])}
- Total triplets generated: {sum(used_counts):,}
- Mean per code: {np.mean(used_counts):.1f}
- Median per code: {np.median(used_counts):.1f}
- Budget utilization: {sum(used_counts) / sum(budget_counts) * 100:.1f}%
""")
        
        # Log combination distribution
        total = self.stats.total_triplets or 1
        self.logger.info("Combination Distribution:")
        for combo in ['W-W-W', 'W-W-D', 'W-D-W', 'W-D-D']:
            count = self.stats.combination_counts.get(combo, 0)
            pct = count / total * 100
            self.logger.info(f"  {combo}: {count:,} ({pct:.1f}%)")
        
        # Log difficulty distribution
        self.logger.info("Difficulty Distribution:")
        for diff in ['easy', 'medium', 'hard']:
            count = self.stats.difficulty_counts.get(diff, 0)
            pct = count / total * 100
            self.logger.info(f"  {diff}: {count:,} ({pct:.1f}%)")
