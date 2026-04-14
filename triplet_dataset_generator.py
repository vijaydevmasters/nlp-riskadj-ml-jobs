"""
Enhanced Triplet Dataset Generation Services

Service-oriented architecture for creating exhaustive triplet pairs for contrastive learning
in medical coding classification using evidence windows.
UPDATED: All triplet generation now groups by evidence_id for semantic correctness.
"""

import json
import logging
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Set
from itertools import combinations, product

import numpy as np
from tqdm import tqdm
from config import CONFIG


@dataclass
class TripletExample:
    """Triplet training example data model"""
    anchor_text: str
    anchor_dx_code: str
    anchor_chart_id: str
    anchor_window_type: str
    anchor_evidence_position: str
    anchor_evidence_id: str
    positive_text: str
    positive_dx_code: str
    positive_chart_id: str
    positive_window_type: str
    positive_evidence_position: str
    positive_evidence_id: str
    negative_text: str
    negative_dx_code: str
    negative_chart_id: str
    negative_window_type: str
    negative_evidence_position: str
    negative_evidence_id: str
    triplet_type: str  # 'easy', 'medium', 'hard', 'cross_window'


@dataclass
class TripletStats:
    """Enhanced triplet generation statistics"""
    total_triplets: int = 0
    unique_dx_codes: int = 0
    unique_evidence_ids: int = 0
    hard_negatives_used: int = 0
    semi_hard_negatives: int = 0
    easy_negatives: int = 0
    cross_chart_positives: int = 0
    same_chart_positives: int = 0
    cross_window_positives: int = 0
    same_window_positives: int = 0
    different_position_positives: int = 0
    same_evidence_positives: int = 0  # Added to track evidence-based pairing
    skipped_no_evidence_id: int = 0   # Track windows without evidence_id


class TripletIndexBuilder:
    """Enhanced index builder with evidence-centric indexing"""
    
    def __init__(self):
        self.dx_code_index = defaultdict(list)
        self.chart_index = defaultdict(lambda: defaultdict(list))
        self.evidence_index = defaultdict(lambda: defaultdict(list))
        self.evidence_dx_index = defaultdict(lambda: defaultdict(list))  # NEW: evidence_id -> dx_code -> windows
        self.window_type_stats = defaultdict(lambda: defaultdict(int))
        self.code_family_index = defaultdict(set)
        self.logger = logging.getLogger(__name__)
    
    def build_comprehensive_index(self, evidence_windows_file: str) -> Tuple[Dict, Dict, Dict, Dict, Dict]:
        """Build comprehensive indices for exhaustive triplet generation"""
        self.logger.info("   Building comprehensive indices for triplet generation...")
        
        total_windows = 0
        unique_evidences = set()
        unique_charts = set()
        windows_without_evidence_id = 0
        
        with open(evidence_windows_file, 'r') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    
                    # Skip if no evidence_id (can't create good triplets)
                    if not record.get('evidence_id'):
                        windows_without_evidence_id += 1
                        continue
                    
                    # Create window record with all metadata
                    window_record = {
                        'text': record['window_text'],
                        'chart_id': record['chart_id'],
                        'window_type': record.get('window_type', 'unknown'),
                        'evidence_position': record.get('evidence_position', 'unknown'),
                        'evidence_text': record.get('evidence_text', ''),
                        'evidence_id': record.get('evidence_id', ''),
                        'para_id': record.get('para_id', ''),
                        'page_number': record.get('page_number', 0)
                    }
                    
                    dx_code = record['dx_code']
                    evidence_id = record['evidence_id']
                    
                    # Primary index by DX code
                    self.dx_code_index[dx_code].append(window_record)
                    
                    # Index by chart and DX code
                    self.chart_index[record['chart_id']][dx_code].append(window_record)
                    
                    # Index by evidence ID and DX code (CRITICAL for good triplets)
                    self.evidence_dx_index[evidence_id][dx_code].append(window_record)
                    
                    # Legacy index by evidence ID
                    self.evidence_index[evidence_id][dx_code].append(window_record)
                    unique_evidences.add(evidence_id)
                    
                    # Track window type statistics
                    self.window_type_stats[dx_code][window_record['window_type']] += 1
                    
                    # Track code families
                    code_family = dx_code[:3] if len(dx_code) >= 3 else dx_code
                    self.code_family_index[code_family].add(dx_code)
                    
                    unique_charts.add(record['chart_id'])
                    total_windows += 1
        
        self.logger.info(f"   Indexed {total_windows:,} evidence windows")
        self.logger.info(f"   Skipped {windows_without_evidence_id:,} windows without evidence_id")
        self.logger.info(f"   Unique diagnosis codes: {len(self.dx_code_index)}")
        self.logger.info(f"   Unique charts: {len(unique_charts)}")
        self.logger.info(f"   Unique evidence IDs: {len(unique_evidences)}")
        self.logger.info(f"   Code families: {len(self.code_family_index)}")
        
        # Log distribution
        self._log_distribution_stats()
        
        return (self.dx_code_index, self.chart_index, 
                self.evidence_index, self.code_family_index,
                self.evidence_dx_index)  # Return new index
    
    def _log_distribution_stats(self):
        """Log detailed distribution statistics"""
        
        # Evidence-based statistics
        evidence_counts = defaultdict(int)
        for evidence_id, dx_dict in self.evidence_dx_index.items():
            for dx_code, windows in dx_dict.items():
                evidence_counts[dx_code] += len(windows)
        
        # DX code distribution
        code_counts = [(code, count) for code, count in evidence_counts.items()]
        code_counts.sort(key=lambda x: x[1], reverse=True)
        
        self.logger.info("   Top 10 DX codes by evidence-based window count:")
        for code, count in code_counts[:10]:
            unique_evidences = len([eid for eid, dx_dict in self.evidence_dx_index.items() 
                                   if code in dx_dict])
            self.logger.info(f"     {code}: {count} windows, {unique_evidences} unique evidences")
        
        # Calculate maximum possible GOOD triplets (evidence-based)
        max_triplets = self._estimate_max_good_triplets()
        self.logger.info(f"   Estimated maximum GOOD triplets (evidence-based): {max_triplets:,}")
    
    def _estimate_max_good_triplets(self) -> int:
        """Estimate maximum possible GOOD triplets using evidence grouping"""
        total = 0
        
        for evidence_id, dx_dict in self.evidence_dx_index.items():
            for dx_code, windows in dx_dict.items():
                n = len(windows)
                if n >= 2:
                    # n * (n-1) positive pairs from same evidence
                    # times estimated negatives
                    total += n * (n - 1) * 5
        
        return total


class EnhancedTripletSampler:
    """Enhanced sampler with evidence-aware negative sampling"""
    
    def __init__(self, hard_negative_ratio: float = 0.4,
                 semi_hard_ratio: float = 0.3,
                 cross_window_bonus: float = 0.2):
        self.hard_negative_ratio = hard_negative_ratio
        self.semi_hard_ratio = semi_hard_ratio
        self.easy_ratio = 1.0 - hard_negative_ratio - semi_hard_ratio
        self.cross_window_bonus = cross_window_bonus
        self.logger = logging.getLogger(__name__)
    
    def sample_positive_pairs_from_same_evidence(self, windows: List[Dict], 
                                                 max_pairs: Optional[int] = None) -> List[Tuple[Dict, Dict]]:
        """Generate positive pairs ONLY from windows with same evidence"""
        pairs = []
        
        # All these windows have the same evidence_id by construction
        for i, anchor in enumerate(windows):
            for j, positive in enumerate(windows):
                if i != j:  # Don't pair with itself
                    pairs.append((anchor, positive))
        
        # Prioritize cross-chart and cross-window pairs
        def pair_priority(pair):
            anchor, positive = pair
            score = 0
            if anchor['chart_id'] != positive['chart_id']:
                score += 2  # Cross-chart is good
            if anchor['window_type'] != positive['window_type']:
                score += 1  # Cross-window is good
            return -score  # Negative for descending sort
        
        pairs.sort(key=pair_priority)
        
        # Limit if needed
        if max_pairs and len(pairs) > max_pairs:
            pairs = pairs[:max_pairs]
        
        return pairs
    
    def sample_diverse_negatives_avoiding_evidence(self, anchor_evidence_id: str,
                                                   anchor_code: str,
                                                   code_family_index: Dict[str, Set[str]],
                                                   dx_code_index: Dict[str, List[Dict]],
                                                   num_negatives: int = 5) -> List[Dict]:
        """Sample negatives that have DIFFERENT evidence_id"""
        negatives = []
        all_codes = list(dx_code_index.keys())
        anchor_family = anchor_code[:3] if len(anchor_code) >= 3 else anchor_code
        
        # Calculate how many of each type
        n_hard = int(num_negatives * self.hard_negative_ratio)
        n_semi = int(num_negatives * self.semi_hard_ratio)
        n_easy = num_negatives - n_hard - n_semi
        
        # Sample hard negatives (same family, different evidence)
        hard_negatives = self._sample_hard_negatives_different_evidence(
            anchor_evidence_id, anchor_code, anchor_family, 
            code_family_index, dx_code_index, n_hard
        )
        negatives.extend(hard_negatives)
        
        # Sample semi-hard negatives
        semi_hard_negatives = self._sample_semi_hard_negatives_different_evidence(
            anchor_evidence_id, anchor_code, anchor_family, 
            all_codes, dx_code_index, n_semi
        )
        negatives.extend(semi_hard_negatives)
        
        # Sample easy negatives
        easy_negatives = self._sample_easy_negatives_different_evidence(
            anchor_evidence_id, anchor_code, anchor_family, 
            all_codes, dx_code_index, n_easy
        )
        negatives.extend(easy_negatives)
        
        return negatives
    
    def _sample_hard_negatives_different_evidence(self, anchor_evidence_id: str,
                                                  anchor_code: str, anchor_family: str,
                                                  code_family_index: Dict, dx_code_index: Dict,
                                                  num_samples: int) -> List[Dict]:
        """Sample hard negatives with different evidence_id"""
        negatives = []
        
        # Get codes from same family
        same_family_codes = [
            code for code in code_family_index.get(anchor_family, set())
            if code != anchor_code and code in dx_code_index
        ]
        
        if same_family_codes:
            attempts = 0
            while len(negatives) < num_samples and attempts < num_samples * 10:
                attempts += 1
                neg_code = random.choice(same_family_codes)
                neg_candidates = [
                    w for w in dx_code_index[neg_code]
                    if w.get('evidence_id') != anchor_evidence_id  # Different evidence!
                ]
                if neg_candidates:
                    neg_example = random.choice(neg_candidates)
                    negative = neg_example.copy()
                    negative['dx_code'] = neg_code
                    negative['difficulty'] = 'hard'
                    negatives.append(negative)
        
        return negatives[:num_samples]
    
    def _sample_semi_hard_negatives_different_evidence(self, anchor_evidence_id: str,
                                                       anchor_code: str, anchor_family: str,
                                                       all_codes: List[str], dx_code_index: Dict,
                                                       num_samples: int) -> List[Dict]:
        """Sample semi-hard negatives with different evidence_id"""
        negatives = []
        
        related_families = self._get_related_families(anchor_family)
        semi_hard_codes = [
            code for code in all_codes
            if code[:3] in related_families and code != anchor_code
        ]
        
        if semi_hard_codes:
            attempts = 0
            while len(negatives) < num_samples and attempts < num_samples * 10:
                attempts += 1
                neg_code = random.choice(semi_hard_codes)
                if neg_code in dx_code_index:
                    neg_candidates = [
                        w for w in dx_code_index[neg_code]
                        if w.get('evidence_id') != anchor_evidence_id
                    ]
                    if neg_candidates:
                        neg_example = random.choice(neg_candidates)
                        negative = neg_example.copy()
                        negative['dx_code'] = neg_code
                        negative['difficulty'] = 'semi_hard'
                        negatives.append(negative)
        
        return negatives[:num_samples]
    
    def _sample_easy_negatives_different_evidence(self, anchor_evidence_id: str,
                                                  anchor_code: str, anchor_family: str,
                                                  all_codes: List[str], dx_code_index: Dict,
                                                  num_samples: int) -> List[Dict]:
        """Sample easy negatives with different evidence_id"""
        negatives = []
        
        easy_codes = [
            code for code in all_codes
            if code[:3] != anchor_family and code != anchor_code
        ]
        
        if easy_codes:
            for _ in range(num_samples):
                neg_code = random.choice(easy_codes)
                if neg_code in dx_code_index:
                    neg_candidates = [
                        w for w in dx_code_index[neg_code]
                        if w.get('evidence_id') != anchor_evidence_id
                    ]
                    if neg_candidates:
                        neg_example = random.choice(neg_candidates)
                        negative = neg_example.copy()
                        negative['dx_code'] = neg_code
                        negative['difficulty'] = 'easy'
                        negatives.append(negative)
        
        return negatives
    
    def _get_related_families(self, family: str) -> Set[str]:
        """Get related ICD families based on medical domain knowledge"""
        related_map = {
            'I20': {'I21', 'I22', 'I23', 'I24', 'I25'},  # Cardiac
            'I21': {'I20', 'I22', 'I23', 'I24', 'I25'},
            'J44': {'J43', 'J45', 'J46', 'J47'},  # Respiratory
            'E11': {'E10', 'E12', 'E13', 'E14'},  # Diabetes
        }
        return related_map.get(family, set())


class ExhaustiveTripletGenerator:
    """Generator for exhaustive triplet creation with evidence-based grouping"""
    
    def __init__(self, max_triplets_per_evidence: int = 100,
                 max_triplets_per_code: int = 500,
                 negatives_per_pair: int = 5,
                 min_windows_per_evidence: int = 2):
        self.max_triplets_per_evidence = max_triplets_per_evidence
        self.max_triplets_per_code = max_triplets_per_code
        self.negatives_per_pair = negatives_per_pair
        self.min_windows_per_evidence = min_windows_per_evidence
        self.sampler = EnhancedTripletSampler()
        self.stats = TripletStats()
        self.logger = logging.getLogger(__name__)
    
    def generate_exhaustive_triplets(self, dx_code_index: Dict[str, List[Dict]],
                                    code_family_index: Dict[str, Set[str]],
                                    evidence_dx_index: Dict[str, Dict[str, List[Dict]]]) -> List[TripletExample]:
        """Generate exhaustive triplets using evidence-based grouping"""
        
        all_triplets = []
        
        # Track unique evidence IDs and DX codes used
        used_evidence_ids = set()
        used_dx_codes = set()
        
        self.logger.info(f"   Generating evidence-based triplets...")
        
        # Progress bar for generation
        total_evidence_dx_pairs = sum(
            len(dx_dict) for dx_dict in evidence_dx_index.values()
        )
        pbar = tqdm(total=total_evidence_dx_pairs, desc="Generating triplets")
        
        # Group by DX code to enforce per-code limits
        triplets_by_dx = defaultdict(list)
        
        # Iterate through evidence-based groups
        for evidence_id, dx_dict in evidence_dx_index.items():
            for dx_code, windows in dx_dict.items():
                pbar.update(1)
                
                # Skip if not enough windows for this evidence
                if len(windows) < self.min_windows_per_evidence:
                    continue
                
                used_evidence_ids.add(evidence_id)
                used_dx_codes.add(dx_code)
                
                # Generate triplets for this evidence-dx combination
                evidence_triplets = self._generate_triplets_for_evidence(
                    evidence_id, dx_code, windows, 
                    code_family_index, dx_code_index
                )
                
                # Add to DX code collection
                triplets_by_dx[dx_code].extend(evidence_triplets)
                
                # Update stats
                self.stats.same_evidence_positives += len(evidence_triplets)
        
        pbar.close()
        
        # Apply per-code limits and combine
        for dx_code, code_triplets in triplets_by_dx.items():
            if len(code_triplets) > self.max_triplets_per_code:
                # Shuffle and limit
                random.shuffle(code_triplets)
                code_triplets = code_triplets[:self.max_triplets_per_code]
            all_triplets.extend(code_triplets)
        
        # Update final statistics
        self.stats.total_triplets = len(all_triplets)
        self.stats.unique_dx_codes = len(used_dx_codes)
        self.stats.unique_evidence_ids = len(used_evidence_ids)
        
        self._log_generation_stats()
        
        return all_triplets
    
    def _generate_triplets_for_evidence(self, evidence_id: str, dx_code: str,
                                       windows: List[Dict],
                                       code_family_index: Dict,
                                       dx_code_index: Dict) -> List[TripletExample]:
        """Generate triplets for a specific evidence-dx combination"""
        triplets = []
        
        # Generate positive pairs from same evidence
        positive_pairs = self.sampler.sample_positive_pairs_from_same_evidence(
            windows, max_pairs=self.max_triplets_per_evidence
        )
        
        for anchor, positive in positive_pairs:
            # Sample negatives that have DIFFERENT evidence_id
            negatives = self.sampler.sample_diverse_negatives_avoiding_evidence(
                evidence_id, dx_code, code_family_index, 
                dx_code_index, self.negatives_per_pair
            )
            
            for negative in negatives:
                triplet = self._create_triplet_example(
                    anchor, positive, negative, dx_code, evidence_id
                )
                if triplet:
                    triplets.append(triplet)
                    self._update_pair_stats(anchor, positive, negative)
        
        return triplets
    
    def _create_triplet_example(self, anchor: Dict, positive: Dict, negative: Dict,
                               dx_code: str, evidence_id: str) -> Optional[TripletExample]:
        """Create a triplet example with full metadata"""
        
        # Verify evidence consistency
        if anchor.get('evidence_id') != evidence_id or positive.get('evidence_id') != evidence_id:
            self.logger.warning("Evidence ID mismatch in positive pair!")
            return None
        
        # Determine triplet difficulty
        if negative.get('difficulty') == 'hard':
            difficulty = 'hard'
        elif negative.get('difficulty') == 'semi_hard':
            difficulty = 'medium'
        else:
            difficulty = 'easy'
        
        # Check if cross-window
        if anchor['window_type'] != positive['window_type']:
            difficulty = 'cross_window'
        
        return TripletExample(
            anchor_text=anchor['text'],
            anchor_dx_code=dx_code,
            anchor_chart_id=anchor['chart_id'],
            anchor_window_type=anchor['window_type'],
            anchor_evidence_position=anchor['evidence_position'],
            anchor_evidence_id=evidence_id,
            positive_text=positive['text'],
            positive_dx_code=dx_code,
            positive_chart_id=positive['chart_id'],
            positive_window_type=positive['window_type'],
            positive_evidence_position=positive['evidence_position'],
            positive_evidence_id=evidence_id,
            negative_text=negative['text'],
            negative_dx_code=negative.get('dx_code', 'unknown'),
            negative_chart_id=negative['chart_id'],
            negative_window_type=negative.get('window_type', 'unknown'),
            negative_evidence_position=negative.get('evidence_position', 'unknown'),
            negative_evidence_id=negative.get('evidence_id', ''),
            triplet_type=difficulty
        )
    
    def _update_pair_stats(self, anchor: Dict, positive: Dict, negative: Dict):
        """Update detailed statistics"""
        
        if anchor['chart_id'] != positive['chart_id']:
            self.stats.cross_chart_positives += 1
        else:
            self.stats.same_chart_positives += 1
        
        if anchor['window_type'] != positive['window_type']:
            self.stats.cross_window_positives += 1
        else:
            self.stats.same_window_positives += 1
        
        if anchor['evidence_position'] != positive['evidence_position']:
            self.stats.different_position_positives += 1
        
        # Track negative difficulty
        if negative.get('difficulty') == 'hard':
            self.stats.hard_negatives_used += 1
        elif negative.get('difficulty') == 'semi_hard':
            self.stats.semi_hard_negatives += 1
        else:
            self.stats.easy_negatives += 1
    
    def _log_generation_stats(self):
        """Log comprehensive generation statistics"""
        self.logger.info(f"""
   Triplet Generation Complete:
   - Total triplets: {self.stats.total_triplets:,}
   - Unique DX codes: {self.stats.unique_dx_codes}
   - Unique evidence IDs used: {self.stats.unique_evidence_ids}
   - Same-evidence positives: {self.stats.same_evidence_positives:,} (100% - GOOD!)
   
   Positive Pair Distribution:
   - Cross-chart: {self.stats.cross_chart_positives:,} ({self.stats.cross_chart_positives/max(self.stats.total_triplets, 1)*100:.1f}%)
   - Same-chart: {self.stats.same_chart_positives:,}
   - Cross-window: {self.stats.cross_window_positives:,}
   - Different position: {self.stats.different_position_positives:,}
   
   Negative Distribution:
   - Hard negatives: {self.stats.hard_negatives_used:,} ({self.stats.hard_negatives_used/max(self.stats.total_triplets, 1)*100:.1f}%)
   - Semi-hard: {self.stats.semi_hard_negatives:,}
   - Easy: {self.stats.easy_negatives:,}
        """)


class TripletDatasetWriter:
    """Service for writing triplet datasets to files"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def write_triplet_splits_with_curriculum(self, triplets: List[TripletExample], 
                                            output_dir: str,
                                            train_ratio: float = 0.7, 
                                            val_ratio: float = 0.15) -> Dict:
        """Write train/val/test splits with curriculum learning organization"""
        
        # Organize by difficulty
        triplets_by_difficulty = defaultdict(list)
        for triplet in triplets:
            triplets_by_difficulty[triplet.triplet_type].append(triplet)
        
        self.logger.info("   Triplets by difficulty:")
        for difficulty, diff_triplets in triplets_by_difficulty.items():
            self.logger.info(f"     {difficulty}: {len(diff_triplets):,}")
        
        # Shuffle within each difficulty
        for difficulty in triplets_by_difficulty:
            random.shuffle(triplets_by_difficulty[difficulty])
        
        # Combine with curriculum order
        ordered_triplets = []
        for difficulty in ['easy', 'medium', 'hard', 'cross_window']:
            if difficulty in triplets_by_difficulty:
                ordered_triplets.extend(triplets_by_difficulty[difficulty])
        
        # Split into train/val/test
        total = len(ordered_triplets)
        train_size = int(train_ratio * total)
        val_size = int(val_ratio * total)
        
        train_triplets = ordered_triplets[:train_size]
        val_triplets = ordered_triplets[train_size:train_size + val_size]
        test_triplets = ordered_triplets[train_size + val_size:]
        
        # Shuffle train set
        random.shuffle(train_triplets)
        
        # Create output directory
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Write splits
        self._write_triplets_to_file(train_triplets, f"{output_dir}/train_triplets.jsonl")
        self._write_triplets_to_file(val_triplets, f"{output_dir}/val_triplets.jsonl")
        self._write_triplets_to_file(test_triplets, f"{output_dir}/test_triplets.jsonl")
        
        # Write curriculum splits
        self._write_curriculum_splits(train_triplets, output_dir)
        
        # Calculate statistics
        split_stats = {
            'train': self._calculate_split_stats(train_triplets),
            'val': self._calculate_split_stats(val_triplets),
            'test': self._calculate_split_stats(test_triplets),
            'total': total
        }
        
        return split_stats
    
    def _write_curriculum_splits(self, train_triplets: List[TripletExample], output_dir: str):
        """Write separate files for curriculum learning"""
        
        by_difficulty = defaultdict(list)
        for triplet in train_triplets:
            by_difficulty[triplet.triplet_type].append(triplet)
        
        for difficulty, diff_triplets in by_difficulty.items():
            if diff_triplets:
                filename = f"{output_dir}/train_triplets_{difficulty}.jsonl"
                self._write_triplets_to_file(diff_triplets, filename)
                self.logger.info(f"   Wrote {len(diff_triplets):,} {difficulty} triplets")
    
    def _write_triplets_to_file(self, triplets: List[TripletExample], output_file: str):
        """Write triplets to JSONL file"""
        
        with open(output_file, 'w') as f:
            for triplet in triplets:
                record = {
                    'anchor': {
                        'text': triplet.anchor_text,
                        'dx_code': triplet.anchor_dx_code,
                        'chart_id': triplet.anchor_chart_id,
                        'window_type': triplet.anchor_window_type,
                        'evidence_position': triplet.anchor_evidence_position,
                        'evidence_id': triplet.anchor_evidence_id
                    },
                    'positive': {
                        'text': triplet.positive_text,
                        'dx_code': triplet.positive_dx_code,
                        'chart_id': triplet.positive_chart_id,
                        'window_type': triplet.positive_window_type,
                        'evidence_position': triplet.positive_evidence_position,
                        'evidence_id': triplet.positive_evidence_id
                    },
                    'negative': {
                        'text': triplet.negative_text,
                        'dx_code': triplet.negative_dx_code,
                        'chart_id': triplet.negative_chart_id,
                        'window_type': triplet.negative_window_type,
                        'evidence_position': triplet.negative_evidence_position,
                        'evidence_id': triplet.negative_evidence_id
                    },
                    'triplet_type': triplet.triplet_type
                }
                f.write(json.dumps(record) + '\n')
        
        self.logger.info(f"   Wrote {len(triplets):,} triplets to {output_file}")
    
    def _calculate_split_stats(self, triplets: List[TripletExample]) -> Dict:
        """Calculate comprehensive statistics for a split"""
        
        if not triplets:
            return {'count': 0}
        
        unique_dx_codes = set()
        unique_evidence_ids = set()
        window_type_counts = defaultdict(int)
        difficulty_counts = defaultdict(int)
        position_diversity = defaultdict(int)
        
        for triplet in triplets:
            unique_dx_codes.add(triplet.anchor_dx_code)
            unique_dx_codes.add(triplet.negative_dx_code)
            unique_evidence_ids.add(triplet.anchor_evidence_id)
            
            window_type_counts[triplet.anchor_window_type] += 1
            difficulty_counts[triplet.triplet_type] += 1
            
            if triplet.anchor_evidence_position == triplet.positive_evidence_position:
                position_diversity['same_position'] += 1
            else:
                position_diversity['different_position'] += 1
        
        return {
            'count': len(triplets),
            'unique_dx_codes': len(unique_dx_codes),
            'unique_evidence_ids': len(unique_evidence_ids),
            'window_types': dict(window_type_counts),
            'difficulty_distribution': dict(difficulty_counts),
            'position_diversity': dict(position_diversity)
        }


class ExhaustiveTripletDatasetService:
    """Main service for exhaustive triplet dataset generation"""
    
    def __init__(self, max_triplets_per_evidence: int = 100,
                 max_triplets_per_code: int = 500,
                 negatives_per_pair: int = 5):
        self.index_builder = TripletIndexBuilder()
        self.generator = ExhaustiveTripletGenerator(
            max_triplets_per_evidence=max_triplets_per_evidence,
            max_triplets_per_code=max_triplets_per_code,
            negatives_per_pair=negatives_per_pair
        )
        self.writer = TripletDatasetWriter()
        self.logger = logging.getLogger(__name__)
    
    def generate_exhaustive_dataset(self, evidence_windows_file: str, output_dir: str,
                                   train_ratio: float = 0.7, 
                                   val_ratio: float = 0.15) -> Dict:
        """Generate exhaustive triplet dataset from evidence windows"""
        
        self.logger.info("=== Evidence-Based Triplet Dataset Generation ===")
        
        # Build comprehensive indices
        dx_code_index, chart_index, evidence_index, code_family_index, evidence_dx_index = \
            self.index_builder.build_comprehensive_index(evidence_windows_file)
        
        if not evidence_dx_index:
            self.logger.warning("No evidence windows with evidence_id found for triplet generation")
            return {}
        
        # Generate exhaustive triplets using evidence-based grouping
        triplets = self.generator.generate_exhaustive_triplets(
            dx_code_index, code_family_index, evidence_dx_index
        )
        
        if not triplets:
            self.logger.warning("No triplets could be generated")
            return {}
        
        # Write splits with curriculum learning support
        split_stats = self.writer.write_triplet_splits_with_curriculum(
            triplets, output_dir, train_ratio, val_ratio
        )
        
        # Get generation stats
        gen_stats = self.generator.stats
        
        # Combine statistics
        return {
            'splits': split_stats,
            'generation': {
                'total_triplets': gen_stats.total_triplets,
                'unique_dx_codes': gen_stats.unique_dx_codes,
                'unique_evidence_ids': gen_stats.unique_evidence_ids,
                'same_evidence_positives': gen_stats.same_evidence_positives,
                'hard_negatives': gen_stats.hard_negatives_used,
                'semi_hard_negatives': gen_stats.semi_hard_negatives,
                'easy_negatives': gen_stats.easy_negatives,
                'cross_chart_positives': gen_stats.cross_chart_positives,
                'cross_window_positives': gen_stats.cross_window_positives
            }
        }


def main():
    """Main entry point for evidence-based triplet dataset generation"""
    
    import argparse
    import os
    
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    parser = argparse.ArgumentParser(description='Generate evidence-based triplet dataset')
    parser.add_argument('--input', '-i', 
                       default=CONFIG.evidence_windows_file,
                       help=f'Input evidence windows file (default: {CONFIG.evidence_windows_file})')
    parser.add_argument('--output', '-o',
                       default=os.path.join(CONFIG.OUTPUT_DIR, 'triplets_evidence_based'),
                       help='Output directory for triplet files')
    parser.add_argument('--max-per-evidence', type=int, default=100,
                       help='Maximum triplets per evidence ID')
    parser.add_argument('--max-per-code', type=int, default=500,
                       help='Maximum triplets per diagnosis code')
    parser.add_argument('--negatives-per-pair', type=int, default=5,
                       help='Number of negatives per positive pair')
    
    args = parser.parse_args()
    
    # Create service
    service = ExhaustiveTripletDatasetService(
        max_triplets_per_evidence=args.max_per_evidence,
        max_triplets_per_code=args.max_per_code,
        negatives_per_pair=args.negatives_per_pair
    )
    
    # Generate dataset
    stats = service.generate_exhaustive_dataset(
        args.input, 
        args.output,
        train_ratio=CONFIG.TRAIN_RATIO,
        val_ratio=CONFIG.VAL_RATIO
    )
    
    if stats:
        logging.info(f"""
✅ Evidence-Based Triplet Dataset Generation Complete!

📊 Generation Statistics:
  Total triplets: {stats['generation']['total_triplets']:,}
  Unique DX codes: {stats['generation']['unique_dx_codes']}
  Unique evidence IDs: {stats['generation']['unique_evidence_ids']}
  Same-evidence positives: {stats['generation']['same_evidence_positives']:,} (100%!)
  
📊 Negative Distribution:
  Hard negatives: {stats['generation']['hard_negatives']:,}
  Semi-hard negatives: {stats['generation']['semi_hard_negatives']:,}
  Easy negatives: {stats['generation']['easy_negatives']:,}
  
📊 Positive Pair Types:
  Cross-chart: {stats['generation']['cross_chart_positives']:,}
  Cross-window: {stats['generation']['cross_window_positives']:,}

📁 Split Files:
  Train: {stats['splits']['train']['count']:,} triplets
  Val: {stats['splits']['val']['count']:,} triplets  
  Test: {stats['splits']['test']['count']:,} triplets

🚀 Ready for LoRA fine-tuning with semantically correct triplets!

Next steps:
1. Train with evidence-based triplets:
   python lora_trainer.py --train-file {args.output}/train_triplets.jsonl --val-file {args.output}/val_triplets.jsonl

2. This should significantly improve your DX code accuracy!
""")
    else:
        logging.error("❌ Failed to generate triplet dataset")
        exit(1)


if __name__ == "__main__":
    main()
