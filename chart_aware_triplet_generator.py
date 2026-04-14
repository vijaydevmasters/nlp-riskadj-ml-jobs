"""
Chart-Aware Triplet Generator

Generates triplets with:
1. NO data leakage - charts split FIRST, triplets generated per split
2. Minimum budget enforcement - at least 50 triplets per DX code
3. Boost mechanism - resample negatives if standard generation insufficient

Key constraints:
- Positives for W-W-* MUST be from DIFFERENT evidence (semantic correctness)
- All triplet components (anchor, positive, negative) from SAME chart split
- Minimum 50 triplets per DX code or ERROR
"""

import json
import logging
import os
import random
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional

from tqdm import tqdm


@dataclass
class ChartAwareTripletConfig:
    """Configuration for chart-aware triplet generation"""
    
    # Split ratios
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # Budget constraints
    min_triplets_per_code: int = 50  # HARD MINIMUM - error if not reached
    max_triplets_per_code: int = 500  # Cap for very common codes
    
    # Standard generation
    negatives_per_pair: int = 3  # During standard phase
    
    # Combination weights (for standard generation)
    combination_weights: Dict[str, float] = field(default_factory=lambda: {
        'W-W-W': 0.25,
        'W-W-D': 0.25,
        'W-D-W': 0.25,
        'W-D-D': 0.25
    })
    
    # Negative sampling ratios
    hard_negative_ratio: float = 0.4
    semi_hard_ratio: float = 0.3
    easy_ratio: float = 0.3
    
    # Random seed for reproducibility
    random_seed: int = 42


@dataclass
class TripletRecord:
    """A single triplet record"""
    anchor_text: str
    anchor_dx_code: str
    anchor_evidence_id: str
    anchor_chart_id: str
    
    positive_text: str
    positive_dx_code: str
    positive_evidence_id: str
    positive_chart_id: str
    
    negative_text: str
    negative_dx_code: str
    negative_evidence_id: str
    negative_chart_id: str
    
    combination_type: str  # W-W-W, W-W-D, W-D-W, W-D-D
    difficulty: str  # easy, medium, hard
    
    def to_dict(self) -> dict:
        return {
            'anchor': {
                'text': self.anchor_text,
                'dx_code': self.anchor_dx_code,
                'evidence_id': self.anchor_evidence_id,
                'chart_id': self.anchor_chart_id
            },
            'positive': {
                'text': self.positive_text,
                'dx_code': self.positive_dx_code,
                'evidence_id': self.positive_evidence_id,
                'chart_id': self.positive_chart_id
            },
            'negative': {
                'text': self.negative_text,
                'dx_code': self.negative_dx_code,
                'evidence_id': self.negative_evidence_id,
                'chart_id': self.negative_chart_id
            },
            'combination_type': self.combination_type,
            'difficulty': self.difficulty
        }


class NegativeSampler:
    """Samples negatives from the split's window pool"""
    
    def __init__(self, dx_code_index: Dict[str, List[dict]], 
                 code_family_index: Dict[str, Set[str]],
                 config: ChartAwareTripletConfig):
        self.dx_code_index = dx_code_index
        self.code_family_index = code_family_index
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Pre-compute all available negative codes
        self.all_codes = list(dx_code_index.keys())
        
        # Pre-compute descriptions per code
        self.dx_descriptions = {}
        for code, windows in dx_code_index.items():
            if windows and windows[0].get('dx_description'):
                self.dx_descriptions[code] = windows[0]['dx_description']
    
    def sample_negative_windows(self, anchor_code: str, anchor_evidence_id: str,
                                num_samples: int, 
                                exclude_keys: Set[str] = None) -> List[Tuple[dict, str]]:
        """
        Sample negative windows with difficulty labels.
        
        Returns: List of (window_dict, difficulty) tuples
        """
        exclude_keys = exclude_keys or set()
        negatives = []
        
        if num_samples <= 0:
            return []
        
        anchor_family = anchor_code[:3] if len(anchor_code) >= 3 else anchor_code
        
        # Calculate counts per difficulty - ensure non-negative
        n_hard = max(0, min(num_samples, int(num_samples * self.config.hard_negative_ratio)))
        n_semi = max(0, min(num_samples - n_hard, int(num_samples * self.config.semi_hard_ratio)))
        n_easy = max(0, num_samples - n_hard - n_semi)
        
        # Sample hard negatives (same ICD family)
        if n_hard > 0:
            hard_negs = self._sample_from_family(
                anchor_code, anchor_family, anchor_evidence_id, 
                n_hard, exclude_keys
            )
            negatives.extend([(w, 'hard') for w in hard_negs])
        
        # Sample semi-hard negatives (random)
        if n_semi > 0:
            semi_negs = self._sample_random(
                anchor_code, anchor_evidence_id, n_semi, exclude_keys
            )
            negatives.extend([(w, 'medium') for w in semi_negs])
        
        # Sample easy negatives (different family)
        if n_easy > 0:
            easy_negs = self._sample_different_family(
                anchor_code, anchor_family, anchor_evidence_id,
                n_easy, exclude_keys
            )
            negatives.extend([(w, 'easy') for w in easy_negs])
        
        return negatives[:num_samples]
    
    def sample_negative_descriptions(self, anchor_code: str,
                                     num_samples: int,
                                     exclude_codes: Set[str] = None) -> List[Tuple[str, str, str]]:
        """
        Sample negative descriptions.
        
        Returns: List of (description, dx_code, difficulty) tuples
        """
        if num_samples <= 0:
            return []
        
        exclude_codes = exclude_codes or set()
        negatives = []
        used_codes = set()  # OPTIMIZED: Use set for O(1) membership check
        
        anchor_family = anchor_code[:3] if len(anchor_code) >= 3 else anchor_code
        
        # Get available descriptions (excluding anchor code)
        available = {
            code: desc for code, desc in self.dx_descriptions.items()
            if code != anchor_code and code not in exclude_codes
        }
        
        if not available:
            return []
        
        # Categorize by difficulty
        same_family = [c for c in available if c[:3] == anchor_family]
        diff_family = [c for c in available if c[:3] != anchor_family]
        
        # Calculate counts - ensure non-negative
        n_hard = max(0, min(num_samples, int(num_samples * self.config.hard_negative_ratio)))
        n_semi = max(0, min(num_samples - n_hard, int(num_samples * self.config.semi_hard_ratio)))
        n_easy = max(0, num_samples - n_hard - n_semi)
        
        # Sample hard (from same family)
        hard_sample_size = min(n_hard, len(same_family))
        if hard_sample_size > 0:
            for code in random.sample(same_family, hard_sample_size):
                negatives.append((available[code], code, 'hard'))
                used_codes.add(code)
        
        # Sample semi-hard (random from all)
        all_available = list(available.keys())
        random.shuffle(all_available)
        for code in all_available[:n_semi]:
            if code not in used_codes:  # O(1) check
                negatives.append((available[code], code, 'medium'))
                used_codes.add(code)
        
        # Sample easy (from different family)
        easy_sample_size = min(n_easy, len(diff_family))
        if easy_sample_size > 0:
            for code in random.sample(diff_family, easy_sample_size):
                if code not in used_codes:  # O(1) check
                    negatives.append((available[code], code, 'easy'))
                    used_codes.add(code)
        
        return negatives[:num_samples]
    
    def _sample_from_family(self, anchor_code: str, anchor_family: str,
                           anchor_evidence_id: str, n_samples: int,
                           exclude_keys: Set[str]) -> List[dict]:
        """Sample from same ICD family - OPTIMIZED"""
        if n_samples <= 0:
            return []
        
        negatives = []
        
        same_family_codes = list(self.code_family_index.get(anchor_family, set()) - {anchor_code})
        same_family_codes = [c for c in same_family_codes if c in self.dx_code_index]
        
        if not same_family_codes:
            return []
        
        # Sample codes first, then pick windows - much faster
        sampled_codes = random.choices(same_family_codes, k=n_samples * 2)
        
        for neg_code in sampled_codes:
            if len(negatives) >= n_samples:
                break
            windows = self.dx_code_index[neg_code]
            if windows:
                neg = random.choice(windows)
                if neg.get('evidence_id') != anchor_evidence_id:
                    neg_copy = {'text': neg['text'], 'dx_code': neg_code, 
                               'evidence_id': neg.get('evidence_id', ''),
                               'chart_id': neg.get('chart_id', '')}
                    negatives.append(neg_copy)
        
        return negatives[:n_samples]
    
    def _sample_random(self, anchor_code: str, anchor_evidence_id: str,
                      n_samples: int, exclude_keys: Set[str]) -> List[dict]:
        """Sample randomly from all codes - OPTIMIZED"""
        if n_samples <= 0:
            return []
        
        negatives = []
        
        # Sample codes directly - much faster than filtering
        sampled_codes = random.choices(self.all_codes, k=n_samples * 2)
        
        for neg_code in sampled_codes:
            if len(negatives) >= n_samples:
                break
            if neg_code == anchor_code:
                continue
            windows = self.dx_code_index.get(neg_code, [])
            if windows:
                neg = random.choice(windows)
                if neg.get('evidence_id') != anchor_evidence_id:
                    neg_copy = {'text': neg['text'], 'dx_code': neg_code,
                               'evidence_id': neg.get('evidence_id', ''),
                               'chart_id': neg.get('chart_id', '')}
                    negatives.append(neg_copy)
        
        return negatives[:n_samples]
    
    def _sample_different_family(self, anchor_code: str, anchor_family: str,
                                anchor_evidence_id: str, n_samples: int,
                                exclude_keys: Set[str]) -> List[dict]:
        """Sample from different ICD families - OPTIMIZED"""
        if n_samples <= 0:
            return []
        
        negatives = []
        
        # Sample codes directly - much faster
        sampled_codes = random.choices(self.all_codes, k=n_samples * 3)
        
        for neg_code in sampled_codes:
            if len(negatives) >= n_samples:
                break
            if neg_code == anchor_code or neg_code[:3] == anchor_family:
                continue
            windows = self.dx_code_index.get(neg_code, [])
            if windows:
                neg = random.choice(windows)
                if neg.get('evidence_id') != anchor_evidence_id:
                    neg_copy = {'text': neg['text'], 'dx_code': neg_code,
                               'evidence_id': neg.get('evidence_id', ''),
                               'chart_id': neg.get('chart_id', '')}
                    negatives.append(neg_copy)
        
        return negatives


class ChartAwareTripletGenerator:
    """
    Generates triplets with chart-aware splitting and minimum budget enforcement.
    """
    
    def __init__(self, config: ChartAwareTripletConfig = None):
        self.config = config or ChartAwareTripletConfig()
        self.logger = logging.getLogger(__name__)
        
        # Set random seed
        random.seed(self.config.random_seed)
        
        # Statistics
        self.stats = {
            'total_triplets': 0,
            'boosted_codes': 0,
            'combination_counts': defaultdict(int),
            'difficulty_counts': defaultdict(int)
        }
    
    def generate_dataset(self, evidence_windows_file: str, 
                        output_dir: str) -> Dict:
        """
        Main entry point: Generate chart-aware triplet dataset.
        
        Steps:
        1. Load windows, group by chart
        2. Split charts into train/val/test
        3. Generate triplets per split (no cross-split contamination)
        4. Verify no data leakage
        """
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.logger.info("="*70)
        self.logger.info("CHART-AWARE TRIPLET GENERATION")
        self.logger.info("="*70)
        self.logger.info(f"Min triplets per code: {self.config.min_triplets_per_code}")
        self.logger.info(f"Max triplets per code: {self.config.max_triplets_per_code}")
        
        # Step 1: Load and group windows by chart
        self.logger.info("\n1. Loading evidence windows...")
        windows_by_chart = self._load_windows_by_chart(evidence_windows_file)
        self.logger.info(f"   Loaded windows from {len(windows_by_chart)} charts")
        
        # Step 2: Split charts
        self.logger.info("\n2. Splitting charts...")
        chart_splits = self._split_charts(list(windows_by_chart.keys()))
        
        self.logger.info(f"   Train: {len(chart_splits['train'])} charts")
        self.logger.info(f"   Val: {len(chart_splits['val'])} charts")
        self.logger.info(f"   Test: {len(chart_splits['test'])} charts")
        
        # Save chart splits
        self._save_chart_splits(chart_splits, output_dir)
        
        # Step 3: Generate triplets per split
        self.logger.info("\n3. Generating triplets per split...")
        
        all_stats = {}
        
        for split_name in ['train', 'val', 'test']:
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Generating {split_name.upper()} triplets")
            self.logger.info(f"{'='*50}")
            
            # Get windows for this split only
            split_charts = chart_splits[split_name]
            split_windows = []
            for chart_id in split_charts:
                split_windows.extend(windows_by_chart[chart_id])
            
            self.logger.info(f"   Windows in split: {len(split_windows)}")
            
            if not split_windows:
                self.logger.warning(f"   No windows for {split_name} split!")
                continue
            
            # Generate triplets for this split
            triplets, split_stats = self._generate_triplets_for_split(
                split_windows, split_name
            )
            
            # Write triplets
            output_file = os.path.join(output_dir, f'{split_name}_triplets.jsonl')
            self._write_triplets(triplets, output_file)
            
            all_stats[split_name] = split_stats
            
            self.logger.info(f"   Generated: {len(triplets):,} triplets")
            self.logger.info(f"   Boosted codes: {split_stats.get('boosted_codes', 0)}")
        
        # Step 4: Verify no leakage
        self.logger.info("\n4. Verifying no data leakage...")
        self._verify_no_leakage(output_dir, chart_splits)
        
        # Final summary
        self._print_summary(all_stats, output_dir)
        
        return all_stats
    
    def _load_windows_by_chart(self, evidence_windows_file: str) -> Dict[str, List[dict]]:
        """Load windows and group by chart_id"""
        
        windows_by_chart = defaultdict(list)
        
        with open(evidence_windows_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    
                    # Skip invalid records
                    if not record.get('chart_id'):
                        continue
                    if not record.get('window_text', '').strip():
                        continue
                    if not record.get('evidence_id'):
                        continue
                    
                    # Normalize and store
                    window = {
                        'text': record['window_text'].strip(),
                        'chart_id': record['chart_id'],
                        'evidence_id': record['evidence_id'],
                        'dx_code': record['dx_code'].upper(),
                        'dx_description': record.get('dx_description', ''),
                        'window_type': record.get('window_type', 'unknown'),
                        'evidence_position': record.get('evidence_position', 'unknown')
                    }
                    
                    windows_by_chart[record['chart_id']].append(window)
        
        return dict(windows_by_chart)
    
    def _split_charts(self, all_charts: List[str]) -> Dict[str, Set[str]]:
        """Split charts into train/val/test sets"""
        
        # Shuffle with fixed seed for reproducibility
        charts = all_charts.copy()
        random.shuffle(charts)
        
        total = len(charts)
        train_end = int(self.config.train_ratio * total)
        val_end = train_end + int(self.config.val_ratio * total)
        
        return {
            'train': set(charts[:train_end]),
            'val': set(charts[train_end:val_end]),
            'test': set(charts[val_end:])
        }
    
    def _save_chart_splits(self, chart_splits: Dict[str, Set[str]], output_dir: str):
        """Save chart splits to JSON file"""
        
        splits_file = os.path.join(output_dir, 'chart_splits.json')
        with open(splits_file, 'w') as f:
            json.dump({
                'train_charts': list(chart_splits['train']),
                'val_charts': list(chart_splits['val']),
                'test_charts': list(chart_splits['test'])
            }, f, indent=2)
        
        self.logger.info(f"   Saved chart splits to: {splits_file}")
    
    def _generate_triplets_for_split(self, windows: List[dict], 
                                     split_name: str) -> Tuple[List[TripletRecord], Dict]:
        """
        Generate triplets for a single split.
        
        This is where the core logic lives:
        1. Build indices for this split
        2. For each DX code, generate triplets with minimum budget enforcement
        """
        
        # Build indices for this split only
        dx_code_index, evidence_dx_index, code_family_index = self._build_indices(windows)
        
        self.logger.info(f"   Unique DX codes: {len(dx_code_index)}")
        self.logger.info(f"   Unique evidences: {len(evidence_dx_index)}")
        
        # Initialize negative sampler for this split
        sampler = NegativeSampler(dx_code_index, code_family_index, self.config)
        
        # Generate triplets for each DX code
        all_triplets = []
        stats = {
            'total_triplets': 0,
            'boosted_codes': 0,
            'failed_codes': [],
            'combination_counts': defaultdict(int),
            'difficulty_counts': defaultdict(int),
            'codes_processed': 0,
            'triplets_per_code': {}  # Track triplets per DX code
        }
        
        # Process each DX code
        dx_codes = list(dx_code_index.keys())
        
        for dx_code in tqdm(dx_codes, desc=f"Generating {split_name}"):
            try:
                triplets, was_boosted = self._generate_for_dx_code(
                    dx_code=dx_code,
                    dx_code_index=dx_code_index,
                    evidence_dx_index=evidence_dx_index,
                    code_family_index=code_family_index,
                    sampler=sampler
                )
                
                all_triplets.extend(triplets)
                stats['codes_processed'] += 1
                stats['triplets_per_code'][dx_code] = len(triplets)  # Track per-code count
                
                if was_boosted:
                    stats['boosted_codes'] += 1
                
                # Update combination and difficulty counts
                for t in triplets:
                    stats['combination_counts'][t.combination_type] += 1
                    stats['difficulty_counts'][t.difficulty] += 1
                    
            except ValueError as e:
                # This is the hard error when minimum can't be reached
                self.logger.error(str(e))
                stats['failed_codes'].append(dx_code)
                raise  # Re-raise to stop execution
        
        # Print DX code distribution summary
        self._print_dx_code_distribution(stats['triplets_per_code'], split_name)
        
        stats['total_triplets'] = len(all_triplets)
        
        # Shuffle triplets
        random.shuffle(all_triplets)
        
        return all_triplets, stats
    
    def _print_dx_code_distribution(self, triplets_per_code: Dict[str, int], split_name: str):
        """Print summary of triplets per DX code"""
        
        if not triplets_per_code:
            return
        
        counts = list(triplets_per_code.values())
        sorted_codes = sorted(triplets_per_code.items(), key=lambda x: x[1], reverse=True)
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"DX CODE DISTRIBUTION ({split_name.upper()})")
        self.logger.info(f"{'='*60}")
        self.logger.info(f"   Unique DX codes: {len(triplets_per_code)}")
        self.logger.info(f"   Total triplets: {sum(counts):,}")
        self.logger.info(f"   Mean triplets/code: {sum(counts)/len(counts):.1f}")
        self.logger.info(f"   Min triplets/code: {min(counts)}")
        self.logger.info(f"   Max triplets/code: {max(counts)}")
        
        # Distribution buckets
        under_50 = sum(1 for c in counts if c < 50)
        at_50 = sum(1 for c in counts if c == 50)
        range_51_100 = sum(1 for c in counts if 51 <= c <= 100)
        range_101_200 = sum(1 for c in counts if 101 <= c <= 200)
        range_201_500 = sum(1 for c in counts if 201 <= c <= 500)
        over_500 = sum(1 for c in counts if c > 500)
        
        self.logger.info(f"\n   Distribution:")
        if under_50 > 0:
            self.logger.info(f"      < 50 triplets: {under_50} codes (BOOSTED)")
        self.logger.info(f"      = 50 triplets: {at_50} codes (minimum)")
        self.logger.info(f"      51-100 triplets: {range_51_100} codes")
        self.logger.info(f"      101-200 triplets: {range_101_200} codes")
        self.logger.info(f"      201-500 triplets: {range_201_500} codes")
        if over_500 > 0:
            self.logger.info(f"      > 500 triplets: {over_500} codes")
        
        # Top 10 DX codes
        self.logger.info(f"\n   Top 10 DX codes by triplet count:")
        for dx_code, count in sorted_codes[:10]:
            self.logger.info(f"      {dx_code}: {count:,} triplets")
        
        # Bottom 10 DX codes
        self.logger.info(f"\n   Bottom 10 DX codes by triplet count:")
        for dx_code, count in sorted_codes[-10:]:
            self.logger.info(f"      {dx_code}: {count:,} triplets")
        
        self.logger.info(f"{'='*60}\n")
    
    def _build_indices(self, windows: List[dict]) -> Tuple[Dict, Dict, Dict]:
        """Build indices for efficient triplet generation"""
        
        # dx_code -> list of windows
        dx_code_index = defaultdict(list)
        
        # evidence_id -> dx_code -> list of windows
        evidence_dx_index = defaultdict(lambda: defaultdict(list))
        
        # code_family (first 3 chars) -> set of codes
        code_family_index = defaultdict(set)
        
        for window in windows:
            dx_code = window['dx_code']
            evidence_id = window['evidence_id']
            
            dx_code_index[dx_code].append(window)
            evidence_dx_index[evidence_id][dx_code].append(window)
            
            family = dx_code[:3] if len(dx_code) >= 3 else dx_code
            code_family_index[family].add(dx_code)
        
        return dict(dx_code_index), dict(evidence_dx_index), dict(code_family_index)
    
    def _generate_for_dx_code(self, dx_code: str,
                              dx_code_index: Dict,
                              evidence_dx_index: Dict,
                              code_family_index: Dict,
                              sampler: NegativeSampler) -> Tuple[List[TripletRecord], bool]:
        """
        Generate triplets for a single DX code with minimum budget enforcement.
        
        Returns: (triplets, was_boosted)
        
        Raises: ValueError if minimum budget cannot be reached
        """
        
        windows = dx_code_index[dx_code]
        
        # Get unique evidence IDs for this code
        evidence_ids = set(w['evidence_id'] for w in windows)
        has_cross_evidence = len(evidence_ids) >= 2
        
        # Get description
        description = windows[0].get('dx_description', '') if windows else ''
        has_description = bool(description)
        
        # === BUILD ANCHOR-POSITIVE PAIRS (OPTIMIZED - SAMPLE, DON'T ENUMERATE ALL) ===
        anchor_positive_pairs = []
        
        # Calculate target pairs needed (budget / negatives_per_pair / 2 types)
        # Add buffer for filtering
        target_pairs = (self.config.max_triplets_per_code // self.config.negatives_per_pair) + 50
        
        # Type 1: Cross-evidence window pairs (W-W-*)
        # Positive MUST be from DIFFERENT evidence
        # OPTIMIZATION: Sample pairs instead of generating all O(n²) combinations
        ww_count = 0
        if has_cross_evidence:
            # Group windows by evidence for efficient cross-evidence sampling
            windows_by_evidence = defaultdict(list)
            for w in windows:
                windows_by_evidence[w['evidence_id']].append(w)
            
            evidence_list = list(windows_by_evidence.keys())
            ww_pairs_needed = target_pairs // 2  # Half for W-W, half for W-D
            
            # Sample pairs efficiently - use counter, not list scan
            attempts = 0
            max_attempts = ww_pairs_needed * 3
            while ww_count < ww_pairs_needed and attempts < max_attempts:
                attempts += 1
                # Pick two different evidences
                if len(evidence_list) >= 2:
                    ev1, ev2 = random.sample(evidence_list, 2)
                    anchor = random.choice(windows_by_evidence[ev1])
                    positive = random.choice(windows_by_evidence[ev2])
                    
                    anchor_positive_pairs.append({
                        'anchor': anchor,
                        'positive': positive,
                        'positive_type': 'window',
                        'pair_type': 'W-W'
                    })
                    ww_count += 1
        
        # Type 2: Window-Description pairs (W-D-*)
        # Description serves as positive
        # OPTIMIZATION: Sample windows instead of using all
        if has_description:
            wd_pairs_needed = target_pairs // 2
            sampled_windows = random.sample(windows, min(wd_pairs_needed, len(windows)))
            
            for anchor in sampled_windows:
                anchor_positive_pairs.append({
                    'anchor': anchor,
                    'positive': {
                        'text': description,
                        'dx_code': dx_code,
                        'evidence_id': anchor['evidence_id'],  # Same as anchor
                        'chart_id': ''  # Description has no chart
                    },
                    'positive_type': 'description',
                    'pair_type': 'W-D'
                })
        
        # === CHECK: Do we have ANY pairs? ===
        if not anchor_positive_pairs:
            raise ValueError(
                f"❌ FATAL: DX code {dx_code} cannot generate ANY triplets!\n"
                f"   Evidences: {len(evidence_ids)} (need ≥2 for W-W-* OR description for W-D-*)\n"
                f"   Has description: {has_description}\n"
                f"   Windows: {len(windows)}\n"
                f"   This code has single evidence AND no description."
            )
        
        # === PHASE 1: STANDARD GENERATION ===
        triplets = []
        used_triplet_keys = set()  # Track (anchor_text, positive_text, negative_text)
        
        for pair in anchor_positive_pairs:
            anchor = pair['anchor']
            positive = pair['positive']
            pair_type = pair['pair_type']
            positive_type = pair['positive_type']
            
            # Determine negative type based on combination weights
            # For each pair, generate both window and description negatives
            
            # W-*-W: Window negative
            neg_windows = sampler.sample_negative_windows(
                anchor_code=dx_code,
                anchor_evidence_id=anchor['evidence_id'],
                num_samples=self.config.negatives_per_pair,
                exclude_keys=set()  # Fast: rely on triplet key dedup below
            )
            
            for neg_window, difficulty in neg_windows:
                key = (anchor['text'], positive['text'], neg_window['text'])
                if key not in used_triplet_keys:
                    combo_type = f"{pair_type}-W"
                    triplet = self._create_triplet(
                        anchor, positive, neg_window, 
                        combo_type, difficulty, dx_code
                    )
                    triplets.append(triplet)
                    used_triplet_keys.add(key)
            
            # W-*-D: Description negative
            neg_descriptions = sampler.sample_negative_descriptions(
                anchor_code=dx_code,
                num_samples=self.config.negatives_per_pair
            )
            
            for neg_desc, neg_code, difficulty in neg_descriptions:
                key = (anchor['text'], positive['text'], neg_desc)
                if key not in used_triplet_keys:
                    combo_type = f"{pair_type}-D"
                    neg_record = {
                        'text': neg_desc,
                        'dx_code': neg_code,
                        'evidence_id': '',
                        'chart_id': ''
                    }
                    triplet = self._create_triplet(
                        anchor, positive, neg_record,
                        combo_type, difficulty, dx_code
                    )
                    triplets.append(triplet)
                    used_triplet_keys.add(key)
        
        # === CHECK: Did we reach minimum? ===
        was_boosted = False
        
        if len(triplets) >= self.config.min_triplets_per_code:
            # Standard generation was sufficient
            # Cap at max budget
            if len(triplets) > self.config.max_triplets_per_code:
                random.shuffle(triplets)
                triplets = triplets[:self.config.max_triplets_per_code]
            return triplets, was_boosted
        
        # === PHASE 2: BOOST BY RESAMPLING NEGATIVES ===
        was_boosted = True
        needed = self.config.min_triplets_per_code - len(triplets)
        
        # OPTIMIZED: Calculate negatives needed, sample in bulk, check triplet key directly
        num_pairs = len(anchor_positive_pairs)
        negatives_needed_per_pair = max(5, (needed // max(1, num_pairs)) + 2)
        
        # Shuffle pairs for variety
        shuffled_pairs = anchor_positive_pairs.copy()
        random.shuffle(shuffled_pairs)
        
        # Simple fast loop - just sample and check triplet uniqueness
        for pair in shuffled_pairs:
            if len(triplets) >= self.config.min_triplets_per_code:
                break
                
            anchor = pair['anchor']
            positive = pair['positive']
            pair_type = pair['pair_type']
            
            # Sample window negatives (no expensive exclude_keys computation)
            neg_windows = sampler.sample_negative_windows(
                anchor_code=dx_code,
                anchor_evidence_id=anchor['evidence_id'],
                num_samples=negatives_needed_per_pair,
                exclude_keys=set()  # Fast: no pre-filtering, rely on triplet key check
            )
            
            for neg_window, difficulty in neg_windows:
                key = (anchor['text'], positive['text'], neg_window['text'])
                if key not in used_triplet_keys:
                    triplet = self._create_triplet(
                        anchor, positive, neg_window,
                        f"{pair_type}-W", difficulty, dx_code
                    )
                    triplets.append(triplet)
                    used_triplet_keys.add(key)
                    
                    if len(triplets) >= self.config.min_triplets_per_code:
                        break
            
            if len(triplets) >= self.config.min_triplets_per_code:
                break
            
            # Sample description negatives
            neg_descriptions = sampler.sample_negative_descriptions(
                anchor_code=dx_code,
                num_samples=negatives_needed_per_pair
            )
            
            for neg_desc, neg_code, difficulty in neg_descriptions:
                key = (anchor['text'], positive['text'], neg_desc)
                if key not in used_triplet_keys:
                    neg_record = {'text': neg_desc, 'dx_code': neg_code,
                                 'evidence_id': '', 'chart_id': ''}
                    triplet = self._create_triplet(
                        anchor, positive, neg_record,
                        f"{pair_type}-D", difficulty, dx_code
                    )
                    triplets.append(triplet)
                    used_triplet_keys.add(key)
                    
                    if len(triplets) >= self.config.min_triplets_per_code:
                        break
        
        # === PHASE 3: FINAL CHECK ===
        if len(triplets) < self.config.min_triplets_per_code:
            raise ValueError(
                f"❌ FATAL: DX code {dx_code} could not reach minimum "
                f"{self.config.min_triplets_per_code} triplets!\n"
                f"   Generated: {len(triplets)}\n"
                f"   Anchor-positive pairs: {len(anchor_positive_pairs)}\n"
                f"   Windows: {len(windows)}\n"
                f"   Evidences: {len(evidence_ids)}\n"
                f"   Has description: {has_description}\n"
                f"   Boosted: {was_boosted}"
            )
        
        return triplets, was_boosted
    
    def _create_triplet(self, anchor: dict, positive: dict, negative: dict,
                       combination_type: str, difficulty: str, 
                       dx_code: str) -> TripletRecord:
        """Create a TripletRecord from components"""
        
        return TripletRecord(
            anchor_text=anchor['text'],
            anchor_dx_code=dx_code,
            anchor_evidence_id=anchor.get('evidence_id', ''),
            anchor_chart_id=anchor.get('chart_id', ''),
            
            positive_text=positive['text'],
            positive_dx_code=dx_code,
            positive_evidence_id=positive.get('evidence_id', ''),
            positive_chart_id=positive.get('chart_id', ''),
            
            negative_text=negative['text'],
            negative_dx_code=negative.get('dx_code', 'unknown'),
            negative_evidence_id=negative.get('evidence_id', ''),
            negative_chart_id=negative.get('chart_id', ''),
            
            combination_type=combination_type,
            difficulty=difficulty
        )
    
    def _write_triplets(self, triplets: List[TripletRecord], output_file: str):
        """Write triplets to JSONL file"""
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for triplet in triplets:
                f.write(json.dumps(triplet.to_dict()) + '\n')
        
        self.logger.info(f"   Wrote {len(triplets):,} triplets to {output_file}")
    
    def _verify_no_leakage(self, output_dir: str, chart_splits: Dict[str, Set[str]]):
        """Verify that each split only contains charts from that split"""
        
        self.logger.info("\n" + "="*60)
        self.logger.info("🔍 VERIFYING NO DATA LEAKAGE")
        self.logger.info("="*60)
        
        all_passed = True
        
        for split_name, valid_charts in [
            ('train', chart_splits['train']),
            ('val', chart_splits['val']),
            ('test', chart_splits['test'])
        ]:
            triplet_file = os.path.join(output_dir, f'{split_name}_triplets.jsonl')
            if not os.path.exists(triplet_file):
                continue
            
            leaks = {'anchor': 0, 'positive': 0, 'negative': 0}
            total = 0
            
            with open(triplet_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        t = json.loads(line)
                        total += 1
                        
                        # Check anchor chart
                        anchor_chart = t.get('anchor', {}).get('chart_id', '')
                        if anchor_chart and anchor_chart not in valid_charts:
                            leaks['anchor'] += 1
                        
                        # Check positive chart (may be empty for descriptions)
                        pos_chart = t.get('positive', {}).get('chart_id', '')
                        if pos_chart and pos_chart not in valid_charts:
                            leaks['positive'] += 1
                        
                        # Check negative chart (may be empty for descriptions)
                        neg_chart = t.get('negative', {}).get('chart_id', '')
                        if neg_chart and neg_chart not in valid_charts:
                            leaks['negative'] += 1
            
            if any(leaks.values()):
                all_passed = False
                self.logger.error(f"   ❌ {split_name}: LEAKAGE DETECTED!")
                self.logger.error(f"      Anchor leaks: {leaks['anchor']}/{total}")
                self.logger.error(f"      Positive leaks: {leaks['positive']}/{total}")
                self.logger.error(f"      Negative leaks: {leaks['negative']}/{total}")
            else:
                self.logger.info(f"   ✅ {split_name}: No leakage ({total:,} triplets verified)")
        
        if all_passed:
            self.logger.info("\n✅ ALL SPLITS PASSED LEAKAGE CHECK!")
        else:
            raise ValueError("❌ DATA LEAKAGE DETECTED! See errors above.")
        
        self.logger.info("="*60)
    
    def _print_summary(self, stats: Dict, output_dir: str):
        """Print final summary and save DX code distribution"""
        
        self.logger.info("\n" + "="*70)
        self.logger.info("GENERATION COMPLETE")
        self.logger.info("="*70)
        
        total_triplets = sum(s.get('total_triplets', 0) for s in stats.values())
        total_boosted = sum(s.get('boosted_codes', 0) for s in stats.values())
        
        self.logger.info(f"\n📊 SUMMARY:")
        self.logger.info(f"   Total triplets: {total_triplets:,}")
        self.logger.info(f"   Codes requiring boost: {total_boosted}")
        
        # Save DX code distribution to JSON
        dx_code_stats = {}
        for split_name, split_stats in stats.items():
            triplets_per_code = split_stats.get('triplets_per_code', {})
            if triplets_per_code:
                dx_code_stats[split_name] = {
                    'unique_codes': len(triplets_per_code),
                    'total_triplets': sum(triplets_per_code.values()),
                    'distribution': dict(sorted(triplets_per_code.items(), key=lambda x: x[1], reverse=True))
                }
        
        # Save to file
        dx_stats_file = os.path.join(output_dir, 'dx_code_distribution.json')
        with open(dx_stats_file, 'w') as f:
            json.dump(dx_code_stats, f, indent=2)
        self.logger.info(f"\n   📁 DX code distribution saved to: {dx_stats_file}")
        
        for split_name, split_stats in stats.items():
            self.logger.info(f"\n   {split_name.upper()}:")
            self.logger.info(f"      Triplets: {split_stats.get('total_triplets', 0):,}")
            self.logger.info(f"      Unique DX codes: {split_stats.get('codes_processed', 0)}")
            self.logger.info(f"      Codes boosted: {split_stats.get('boosted_codes', 0)}")
            
            # Combination distribution
            combo_counts = split_stats.get('combination_counts', {})
            if combo_counts:
                self.logger.info(f"      Combinations:")
                for combo, count in sorted(combo_counts.items()):
                    pct = 100 * count / max(split_stats.get('total_triplets', 1), 1)
                    self.logger.info(f"         {combo}: {count:,} ({pct:.1f}%)")
        
        self.logger.info(f"\n📁 Output directory: {output_dir}")
        self.logger.info("="*70)


def main():
    """Main entry point for chart-aware triplet generation"""
    
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Generate chart-aware triplets with minimum budget enforcement'
    )
    parser.add_argument('--input', '-i', required=True,
                       help='Input evidence windows file')
    parser.add_argument('--output', '-o', required=True,
                       help='Output directory for triplets')
    parser.add_argument('--min-per-code', type=int, default=50,
                       help='Minimum triplets per DX code (default: 50)')
    parser.add_argument('--max-per-code', type=int, default=500,
                       help='Maximum triplets per DX code (default: 500)')
    parser.add_argument('--negatives-per-pair', type=int, default=3,
                       help='Negatives per pair in standard phase (default: 3)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(args.output, 'generation.log'))
            if os.path.exists(args.output) else logging.StreamHandler()
        ]
    )
    
    # Create config
    config = ChartAwareTripletConfig(
        min_triplets_per_code=args.min_per_code,
        max_triplets_per_code=args.max_per_code,
        negatives_per_pair=args.negatives_per_pair,
        random_seed=args.seed
    )
    
    # Generate
    generator = ChartAwareTripletGenerator(config)
    
    try:
        stats = generator.generate_dataset(args.input, args.output)
        print("\n✅ Generation successful!")
    except ValueError as e:
        print(f"\n❌ Generation failed: {e}")
        exit(1)


if __name__ == "__main__":
    main()
