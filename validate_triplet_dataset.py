"""
Triplet Dataset Validator

Comprehensive validation of triplet datasets before training.
Checks for data integrity, leakage, balance, correctness, and multi-label safety.
"""

import argparse
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

from tqdm import tqdm


@dataclass
class ValidationResult:
    """Results from validation"""
    passed: bool
    issues: List[str]
    warnings: List[str]
    stats: Dict


class TripletValidator:
    """Validates triplet datasets for training"""
    
    def __init__(self, strict_mode: bool = False):
        self.strict_mode = strict_mode
        self.logger = logging.getLogger(__name__)
        self.issues = []
        self.warnings = []
    
    def validate_all(self, train_file: str, val_file: str, test_file: str = None) -> ValidationResult:
        """Run all validation checks"""
        self.issues = []
        self.warnings = []
        all_stats = {}
        
        self.logger.info("="*70)
        self.logger.info("🔍 TRIPLET DATASET VALIDATION")
        self.logger.info("="*70)
        
        # 1. Load and validate individual files
        train_data, train_stats = self._validate_file(train_file, "Train")
        val_data, val_stats = self._validate_file(val_file, "Validation")
        
        test_data, test_stats = None, None
        if test_file and Path(test_file).exists():
            test_data, test_stats = self._validate_file(test_file, "Test")
        
        all_stats['train'] = train_stats
        all_stats['val'] = val_stats
        if test_stats:
            all_stats['test'] = test_stats
        
        if not train_data or not val_data:
            return ValidationResult(False, self.issues, self.warnings, all_stats)
        
        # 2. Check for data leakage
        self._check_data_leakage(train_data, val_data, test_data)
        
        # 3. Check chart separation (critical!)
        self._check_chart_separation(train_data, val_data, test_data)
        
        # 4. Check distribution balance
        self._check_distribution_balance(train_stats, val_stats, test_stats)
        
        # 5. Check triplet quality
        self._check_triplet_quality(train_data, "Train")
        self._check_triplet_quality(val_data, "Validation")
        
        # 6. NEW: Check semantic correctness (positive/negative validity)
        self._check_semantic_correctness(train_data, "Train")
        self._check_semantic_correctness(val_data, "Validation")
        
        # 7. NEW: Check multi-label safety
        self._check_multilabel_safety(train_data, "Train")
        self._check_multilabel_safety(val_data, "Validation")
        
        # 8. NEW: Check window overlap (W-W-W quality)
        self._check_window_overlap(train_data, "Train")
        self._check_window_overlap(val_data, "Validation")
        
        # 9. Summary
        self._print_summary(all_stats)
        
        passed = len(self.issues) == 0
        return ValidationResult(passed, self.issues, self.warnings, all_stats)
    
    def _validate_file(self, filepath: str, name: str) -> Tuple[List[Dict], Dict]:
        """Validate a single triplet file"""
        self.logger.info(f"\n📁 Validating {name} file: {filepath}")
        
        if not Path(filepath).exists():
            self.issues.append(f"{name} file not found: {filepath}")
            return None, {}
        
        triplets = []
        stats = {
            'total': 0,
            'combinations': defaultdict(int),
            'difficulties': defaultdict(int),
            'unique_anchors': set(),
            'unique_positives': set(),
            'unique_negatives': set(),
            'unique_charts': set(),
            'unique_dx_codes': set(),
            'text_lengths': {'anchor': [], 'positive': [], 'negative': []}
        }
        
        # Validation counters
        empty_texts = 0
        missing_fields = 0
        same_anchor_positive = 0
        same_anchor_negative = 0
        duplicate_triplets = set()
        
        with open(filepath, 'r') as f:
            for line_num, line in enumerate(tqdm(f, desc=f"Reading {name}"), 1):
                if not line.strip():
                    continue
                
                try:
                    triplet = json.loads(line)
                except json.JSONDecodeError:
                    self.issues.append(f"{name}: Invalid JSON at line {line_num}")
                    continue
                
                # Check required fields
                required = ['anchor', 'positive', 'negative']
                if not all(k in triplet for k in required):
                    missing_fields += 1
                    continue
                
                anchor = triplet['anchor']
                positive = triplet['positive']
                negative = triplet['negative']
                
                # Check text fields
                for key in ['anchor', 'positive', 'negative']:
                    obj = triplet[key]
                    if 'text' not in obj:
                        self.issues.append(f"{name}: Missing 'text' in '{key}' at line {line_num}")
                        continue
                    if not obj['text'] or not obj['text'].strip():
                        empty_texts += 1
                
                # Check for identical anchor-positive
                if anchor.get('text') == positive.get('text'):
                    same_anchor_positive += 1
                
                # Check for identical anchor-negative
                if anchor.get('text') == negative.get('text'):
                    same_anchor_negative += 1
                
                # Check for duplicates
                triplet_key = (
                    anchor.get('text', '')[:100],
                    positive.get('text', '')[:100],
                    negative.get('text', '')[:100]
                )
                if triplet_key in duplicate_triplets:
                    continue
                duplicate_triplets.add(triplet_key)
                
                # Collect statistics
                stats['total'] += 1
                stats['combinations'][triplet.get('combination_type', 'unknown')] += 1
                stats['difficulties'][triplet.get('difficulty', 'unknown')] += 1
                
                stats['unique_anchors'].add(anchor.get('text', '')[:200])
                stats['unique_positives'].add(positive.get('text', '')[:200])
                stats['unique_negatives'].add(negative.get('text', '')[:200])
                
                # Track charts
                for key in ['anchor', 'positive', 'negative']:
                    chart_id = triplet[key].get('chart_id')
                    if chart_id:
                        stats['unique_charts'].add(chart_id)
                    dx_code = triplet[key].get('dx_code')
                    if dx_code:
                        stats['unique_dx_codes'].add(dx_code)
                
                # Text lengths
                for key in ['anchor', 'positive', 'negative']:
                    text = triplet[key].get('text', '')
                    stats['text_lengths'][key].append(len(text.split()))
                
                triplets.append(triplet)
        
        # Report file-level issues
        if missing_fields > 0:
            self.issues.append(f"{name}: {missing_fields} triplets missing required fields")
        
        if empty_texts > 0:
            self.warnings.append(f"{name}: {empty_texts} empty text fields")
        
        if same_anchor_positive > 0:
            self.issues.append(f"{name}: {same_anchor_positive} triplets with identical anchor-positive (data error!)")
            self.logger.error(f"  ❌ CRITICAL: {same_anchor_positive} identical anchor-positive pairs")
            self.logger.error(f"     This should NEVER happen - indicates W-D-W/W-D-D bug")
            self.logger.error(f"     Action: Regenerate triplets with fixed generator")
        
        if same_anchor_negative > 0:
            self.issues.append(f"{name}: {same_anchor_negative} triplets with identical anchor-negative (useless triplets!)")
        
        # Convert sets to counts for stats
        stats['unique_anchor_count'] = len(stats['unique_anchors'])
        stats['unique_positive_count'] = len(stats['unique_positives'])
        stats['unique_negative_count'] = len(stats['unique_negatives'])
        stats['unique_chart_count'] = len(stats['unique_charts'])
        stats['unique_dx_code_count'] = len(stats['unique_dx_codes'])
        
        # Calculate text length stats
        for key in ['anchor', 'positive', 'negative']:
            lengths = stats['text_lengths'][key]
            if lengths:
                stats[f'{key}_avg_words'] = sum(lengths) / len(lengths)
                stats[f'{key}_min_words'] = min(lengths)
                stats[f'{key}_max_words'] = max(lengths)
        
        # Print summary
        self.logger.info(f"  Total triplets: {stats['total']:,}")
        self.logger.info(f"  Unique charts: {stats['unique_chart_count']:,}")
        self.logger.info(f"  Unique DX codes: {stats['unique_dx_code_count']:,}")
        self.logger.info(f"  Combinations: {dict(stats['combinations'])}")
        self.logger.info(f"  Difficulties: {dict(stats['difficulties'])}")
        
        return triplets, stats
    
    def _check_data_leakage(self, train: List, val: List, test: List = None):
        """Check for data leakage between splits"""
        self.logger.info("\n🔒 Checking for data leakage...")
        
        # Extract anchor texts
        train_anchors = {t['anchor']['text'] for t in train}
        val_anchors = {t['anchor']['text'] for t in val}
        test_anchors = {t['anchor']['text'] for t in test} if test else set()
        
        # Check overlaps
        train_val_overlap = train_anchors & val_anchors
        if train_val_overlap:
            self.issues.append(f"DATA LEAKAGE: {len(train_val_overlap)} anchor texts appear in both train and val!")
            self.logger.error(f"  ❌ Train-Val anchor overlap: {len(train_val_overlap)} texts")
            # Show examples
            for text in list(train_val_overlap)[:3]:
                self.logger.error(f"     Example: {text[:80]}...")
        else:
            self.logger.info("  ✅ No train-val anchor overlap")
        
        if test:
            train_test_overlap = train_anchors & test_anchors
            val_test_overlap = val_anchors & test_anchors
            
            if train_test_overlap:
                self.issues.append(f"DATA LEAKAGE: {len(train_test_overlap)} anchor texts in train and test!")
            else:
                self.logger.info("  ✅ No train-test anchor overlap")
            
            if val_test_overlap:
                self.issues.append(f"DATA LEAKAGE: {len(val_test_overlap)} anchor texts in val and test!")
            else:
                self.logger.info("  ✅ No val-test anchor overlap")
    
    def _check_chart_separation(self, train: List, val: List, test: List = None):
        """Check that charts are properly separated between splits"""
        self.logger.info("\n📊 Checking chart separation...")
        
        def get_charts(data):
            charts = set()
            for t in data:
                if t['anchor'].get('chart_id'):
                    charts.add(t['anchor']['chart_id'])
            return charts
        
        train_charts = get_charts(train)
        val_charts = get_charts(val)
        test_charts = get_charts(test) if test else set()
        
        self.logger.info(f"  Train charts: {len(train_charts):,}")
        self.logger.info(f"  Val charts: {len(val_charts):,}")
        if test:
            self.logger.info(f"  Test charts: {len(test_charts):,}")
        
        # Check overlaps
        train_val_chart_overlap = train_charts & val_charts
        if train_val_chart_overlap:
            self.issues.append(f"CHART LEAKAGE: {len(train_val_chart_overlap)} charts in both train and val!")
            self.logger.error(f"  ❌ Train-Val chart overlap: {len(train_val_chart_overlap)} charts")
            for chart in list(train_val_chart_overlap)[:3]:
                self.logger.error(f"     Chart: {chart}")
        else:
            self.logger.info("  ✅ No train-val chart overlap (good!)")
        
        if test:
            train_test_overlap = train_charts & test_charts
            val_test_overlap = val_charts & test_charts
            
            if train_test_overlap:
                self.issues.append(f"CHART LEAKAGE: {len(train_test_overlap)} charts in train and test!")
            else:
                self.logger.info("  ✅ No train-test chart overlap")
            
            if val_test_overlap:
                self.issues.append(f"CHART LEAKAGE: {len(val_test_overlap)} charts in val and test!")
            else:
                self.logger.info("  ✅ No val-test chart overlap")
    
    def _check_distribution_balance(self, train_stats: Dict, val_stats: Dict, test_stats: Dict = None):
        """Check if distributions are balanced across splits"""
        self.logger.info("\n⚖️ Checking distribution balance...")
        
        # Check combination type distribution
        train_combos = train_stats.get('combinations', {})
        val_combos = val_stats.get('combinations', {})
        
        all_combo_types = set(train_combos.keys()) | set(val_combos.keys())
        
        self.logger.info("  Combination type distribution:")
        for combo in sorted(all_combo_types):
            train_pct = 100 * train_combos.get(combo, 0) / max(train_stats['total'], 1)
            val_pct = 100 * val_combos.get(combo, 0) / max(val_stats['total'], 1)
            diff = abs(train_pct - val_pct)
            
            status = "✅" if diff < 10 else "⚠️"
            self.logger.info(f"    {status} {combo}: Train={train_pct:.1f}%, Val={val_pct:.1f}% (diff={diff:.1f}%)")
            
            if diff > 15:
                self.warnings.append(f"Large distribution difference for {combo}: train={train_pct:.1f}%, val={val_pct:.1f}%")
        
        # Check difficulty distribution
        train_diffs = train_stats.get('difficulties', {})
        val_diffs = val_stats.get('difficulties', {})
        
        self.logger.info("  Difficulty distribution:")
        all_difficulties = set(train_diffs.keys()) | set(val_diffs.keys())
        
        for diff in sorted(all_difficulties):
            train_pct = 100 * train_diffs.get(diff, 0) / max(train_stats['total'], 1)
            val_pct = 100 * val_diffs.get(diff, 0) / max(val_stats['total'], 1)
            diff_val = abs(train_pct - val_pct)
            
            status = "✅" if diff_val < 10 else "⚠️"
            self.logger.info(f"    {status} {diff}: Train={train_pct:.1f}%, Val={val_pct:.1f}%")
    
    def _check_triplet_quality(self, triplets: List[Dict], name: str):
        """Check triplet quality metrics"""
        self.logger.info(f"\n📐 Checking {name} triplet quality...")
        
        # Check text diversity
        anchor_texts = [t['anchor']['text'] for t in triplets]
        positive_texts = [t['positive']['text'] for t in triplets]
        negative_texts = [t['negative']['text'] for t in triplets]
        
        anchor_diversity = len(set(anchor_texts)) / len(anchor_texts) if anchor_texts else 0
        positive_diversity = len(set(positive_texts)) / len(positive_texts) if positive_texts else 0
        negative_diversity = len(set(negative_texts)) / len(negative_texts) if negative_texts else 0
        
        self.logger.info(f"  Anchor diversity: {anchor_diversity:.2%}")
        self.logger.info(f"  Positive diversity: {positive_diversity:.2%}")
        self.logger.info(f"  Negative diversity: {negative_diversity:.2%}")
        
        if anchor_diversity < 0.5:
            self.warnings.append(f"{name}: Low anchor diversity ({anchor_diversity:.2%})")
        
        if negative_diversity < 0.3:
            self.warnings.append(f"{name}: Low negative diversity ({negative_diversity:.2%})")
        
        # Check for DX code validity
        valid_dx = 0
        invalid_dx = 0
        for t in triplets:
            for key in ['anchor', 'positive', 'negative']:
                dx = t[key].get('dx_code', '')
                # Simple ICD-10 pattern check
                if dx and len(dx) >= 3 and dx[0].isalpha():
                    valid_dx += 1
                else:
                    invalid_dx += 1
        
        if invalid_dx > 0:
            pct = 100 * invalid_dx / (valid_dx + invalid_dx)
            if pct > 5:
                self.warnings.append(f"{name}: {pct:.1f}% invalid DX codes")
            self.logger.info(f"  DX code validity: {100-pct:.1f}% valid")
    
    def _check_semantic_correctness(self, triplets: List[Dict], name: str):
        """Check if triplets are semantically correct:
        - Positive dx_code should match anchor dx_code (for W-D-D, W-D-W, W-W-D types)
        - Negative dx_code should be different from anchor dx_code
        """
        self.logger.info(f"\n🎯 Checking {name} semantic correctness...")
        
        pos_code_mismatch = 0
        neg_code_match = 0
        same_family_negatives = 0
        examples_pos_mismatch = []
        examples_neg_match = []
        
        for t in triplets:
            anchor_dx = t['anchor'].get('dx_code', '')
            positive_dx = t['positive'].get('dx_code', '')
            negative_dx = t['negative'].get('dx_code', '')
            combo_type = t.get('combination_type', '')
            
            # For combinations involving descriptions (W-D-D, W-D-W), 
            # positive dx_code MUST match anchor dx_code
            if anchor_dx and positive_dx:
                if anchor_dx != positive_dx:
                    pos_code_mismatch += 1
                    if len(examples_pos_mismatch) < 3:
                        examples_pos_mismatch.append({
                            'anchor_dx': anchor_dx,
                            'positive_dx': positive_dx,
                            'anchor_text': t['anchor']['text'][:80],
                            'positive_text': t['positive']['text'][:80],
                            'combo': combo_type
                        })
            
            # Negative dx_code should NEVER match anchor dx_code
            if anchor_dx and negative_dx:
                if anchor_dx == negative_dx:
                    neg_code_match += 1
                    if len(examples_neg_match) < 3:
                        examples_neg_match.append({
                            'anchor_dx': anchor_dx,
                            'negative_dx': negative_dx,
                            'combo': combo_type
                        })
                
                # Check same family (first 3 chars)
                if anchor_dx[:3] == negative_dx[:3]:
                    same_family_negatives += 1
        
        # Report positive code mismatches
        if pos_code_mismatch > 0:
            pct = 100 * pos_code_mismatch / len(triplets)
            if pct > 1:  # More than 1% is concerning
                self.warnings.append(f"{name}: {pos_code_mismatch} ({pct:.1f}%) triplets have positive dx_code != anchor dx_code")
            self.logger.info(f"  Positive dx_code mismatches: {pos_code_mismatch} ({pct:.1f}%)")
            for ex in examples_pos_mismatch:
                self.logger.info(f"    Example: anchor={ex['anchor_dx']}, positive={ex['positive_dx']}, type={ex['combo']}")
        else:
            self.logger.info("  ✅ All positive dx_codes match anchor dx_codes")
        
        # Report negative code matches (critical error!)
        if neg_code_match > 0:
            self.issues.append(f"{name}: {neg_code_match} triplets have SAME dx_code for anchor and negative!")
            self.logger.error(f"  ❌ Negative dx_code == anchor dx_code: {neg_code_match} (CRITICAL!)")
            for ex in examples_neg_match:
                self.logger.error(f"    Example: dx={ex['anchor_dx']}, type={ex['combo']}")
        else:
            self.logger.info("  ✅ All negative dx_codes differ from anchor dx_codes")
        
        # Report same family (informational)
        if same_family_negatives > 0:
            pct = 100 * same_family_negatives / len(triplets)
            self.logger.info(f"  Same-family negatives (hard): {same_family_negatives} ({pct:.1f}%) - expected for hard negatives")
    
    def _check_multilabel_safety(self, triplets: List[Dict], name: str):
        """Check if multi-label evidence is handled correctly:
        - Build index of evidence_id -> all dx_codes
        - Verify negatives don't use sibling codes from same evidence
        """
        self.logger.info(f"\n🏷️ Checking {name} multi-label safety...")
        
        # Build evidence -> dx_codes index
        evidence_dx_index = defaultdict(set)
        for t in triplets:
            evidence_id = t['anchor'].get('evidence_id', '')
            anchor_dx = t['anchor'].get('dx_code', '')
            if evidence_id and anchor_dx:
                evidence_dx_index[evidence_id].add(anchor_dx)
        
        # Identify multi-label evidence
        multilabel_evidence = {eid: codes for eid, codes in evidence_dx_index.items() if len(codes) > 1}
        
        if not multilabel_evidence:
            self.logger.info("  No multi-label evidence detected in this split")
            return
        
        self.logger.info(f"  Multi-label evidence instances: {len(multilabel_evidence)}")
        
        # Show examples of multi-label evidence
        sample_multilabel = list(multilabel_evidence.items())[:3]
        for eid, codes in sample_multilabel:
            self.logger.info(f"    Example: {eid[:50]}... -> {codes}")
        
        # Check for violations: negative uses sibling code from same evidence
        violations = 0
        violation_examples = []
        
        for t in triplets:
            anchor_evidence_id = t['anchor'].get('evidence_id', '')
            anchor_dx = t['anchor'].get('dx_code', '')
            negative_dx = t['negative'].get('dx_code', '')
            
            if anchor_evidence_id in multilabel_evidence:
                sibling_codes = multilabel_evidence[anchor_evidence_id]
                # Check if negative uses a sibling code (different from anchor but in same evidence)
                if negative_dx in sibling_codes and negative_dx != anchor_dx:
                    violations += 1
                    if len(violation_examples) < 3:
                        violation_examples.append({
                            'evidence_id': anchor_evidence_id[:50],
                            'anchor_dx': anchor_dx,
                            'negative_dx': negative_dx,
                            'all_codes': sibling_codes
                        })
        
        if violations > 0:
            pct = 100 * violations / len(triplets)
            if pct > 0.5:  # More than 0.5% is concerning
                self.issues.append(
                    f"{name}: {violations} ({pct:.1f}%) triplets use sibling code as negative (multi-label violation!)"
                )
                self.logger.error(f"  ❌ Multi-label violations: {violations} ({pct:.1f}%)")
                for ex in violation_examples:
                    self.logger.error(f"    Evidence: {ex['evidence_id']}...")
                    self.logger.error(f"      Anchor: {ex['anchor_dx']}, Negative: {ex['negative_dx']}")
                    self.logger.error(f"      All codes for evidence: {ex['all_codes']}")
            else:
                self.warnings.append(f"{name}: {violations} ({pct:.2f}%) minor multi-label violations")
                self.logger.warning(f"  ⚠️ Minor multi-label violations: {violations} ({pct:.2f}%)")
        else:
            self.logger.info("  ✅ No multi-label violations (siblings not used as negatives)")

    def _check_window_overlap(self, triplets: List[Dict], name: str):
        """Check for high lexical overlap between anchor and positive in W-W-W triplets"""
        self.logger.info(f"\n📏 Checking {name} window overlap quality...")
        
        www_triplets = [t for t in triplets if t.get('combination_type') == 'W-W-W']
        wwd_triplets = [t for t in triplets if t.get('combination_type') == 'W-W-D']
        
        # Check W-W-W triplets
        if www_triplets:
            self.logger.info(f"  W-W-W triplets: {len(www_triplets)}")
            self._check_www_evidence_separation(www_triplets, name)
            self._check_text_overlap(www_triplets, name, 'W-W-W')
        
        # Check W-W-D triplets
        if wwd_triplets:
            self.logger.info(f"  W-W-D triplets: {len(wwd_triplets)}")
            self._check_www_evidence_separation(wwd_triplets, name)
    
    def _check_www_evidence_separation(self, triplets: List[Dict], name: str):
        """Check that W-W-W and W-W-D positives are from different evidence"""
        same_evidence_count = 0
        examples = []
        
        for t in triplets:
            anchor_eid = t['anchor'].get('evidence_id', '')
            positive_eid = t['positive'].get('evidence_id', '')
            
            if anchor_eid and positive_eid and anchor_eid == positive_eid:
                same_evidence_count += 1
                if len(examples) < 2:
                    examples.append({
                        'evidence_id': anchor_eid[:50],
                        'anchor': t['anchor']['text'][:60],
                        'positive': t['positive']['text'][:60],
                        'combo': t.get('combination_type')
                    })
        
        if same_evidence_count > 0:
            pct = 100 * same_evidence_count / len(triplets)
            combo_type = triplets[0].get('combination_type', 'W-W-*')
            self.issues.append(
                f"{name}: {same_evidence_count} ({pct:.1f}%) {combo_type} triplets use SAME evidence_id for anchor and positive!"
            )
            self.logger.error(f"  ❌ Same evidence_id: {same_evidence_count} ({pct:.1f}%)")
            for ex in examples:
                self.logger.error(f"    Evidence: {ex['evidence_id']}... Type: {ex['combo']}")
                self.logger.error(f"      Anchor: {ex['anchor']}...")
                self.logger.error(f"      Positive: {ex['positive']}...")
        else:
            self.logger.info("  ✅ All positives from different evidence_id")
    
    def _check_text_overlap(self, triplets: List[Dict], name: str, combo_type: str):
        """Check text overlap between anchor and positive"""
        high_overlap_count = 0
        overlap_examples = []
        overlap_percentages = []
        
        for t in triplets:
            anchor_text = t['anchor'].get('text', '')
            positive_text = t['positive'].get('text', '')
            
            # Calculate word-level overlap
            anchor_words = set(anchor_text.lower().split())
            positive_words = set(positive_text.lower().split())
            
            if anchor_words and positive_words:
                overlap = anchor_words & positive_words
                overlap_pct = len(overlap) / max(len(anchor_words), len(positive_words))
                overlap_percentages.append(overlap_pct)
                
                # High overlap threshold: >70% word overlap
                if overlap_pct > 0.70:
                    high_overlap_count += 1
                    if len(overlap_examples) < 3:
                        overlap_examples.append({
                            'overlap_pct': overlap_pct,
                            'anchor': anchor_text[:80],
                            'positive': positive_text[:80],
                            'anchor_dx': t['anchor'].get('dx_code'),
                            'evidence_id': t['anchor'].get('evidence_id', '')[:50]
                        })
        
        # Calculate statistics
        if overlap_percentages:
            avg_overlap = sum(overlap_percentages) / len(overlap_percentages)
            max_overlap = max(overlap_percentages)
            min_overlap = min(overlap_percentages)
            
            self.logger.info(f"  {combo_type} word overlap: avg={avg_overlap:.1%}, min={min_overlap:.1%}, max={max_overlap:.1%}")
            
            # Report high overlap issues
            if high_overlap_count > 0:
                pct = 100 * high_overlap_count / len(triplets)
                if pct > 20:  # More than 20% is concerning
                    self.warnings.append(
                        f"{name}: {high_overlap_count} ({pct:.1f}%) {combo_type} triplets have >70% word overlap"
                    )
                    self.logger.warning(f"  ⚠️ High overlap: {high_overlap_count} ({pct:.1f}%)")
                    for ex in overlap_examples:
                        self.logger.warning(f"    {ex['overlap_pct']:.1%} overlap - DX: {ex['anchor_dx']}")
                else:
                    self.logger.info(f"  Minor overlap: {high_overlap_count} ({pct:.1f}%)")
            else:
                self.logger.info(f"  ✅ Reasonable overlap (<70%)")

    def _print_summary(self, stats: Dict):
        """Print validation summary"""
        self.logger.info("\n" + "="*70)
        self.logger.info("📋 VALIDATION SUMMARY")
        self.logger.info("="*70)
        
        # Statistics
        total = sum(s.get('total', 0) for s in stats.values())
        self.logger.info(f"Total triplets: {total:,}")
        
        for split, s in stats.items():
            self.logger.info(f"  {split.capitalize()}: {s.get('total', 0):,} ({100*s.get('total', 0)/total:.1f}%)")
        
        # Issues
        if self.issues:
            self.logger.error(f"\n❌ ISSUES ({len(self.issues)}):")
            for issue in self.issues:
                self.logger.error(f"  • {issue}")
        else:
            self.logger.info("\n✅ No critical issues found!")
        
        # Warnings
        if self.warnings:
            self.logger.warning(f"\n⚠️ WARNINGS ({len(self.warnings)}):")
            for warning in self.warnings:
                self.logger.warning(f"  • {warning}")
        
        # Final verdict
        if not self.issues:
            self.logger.info("\n" + "="*70)
            self.logger.info("✅ DATASET VALIDATION PASSED")
            self.logger.info("="*70)
        else:
            self.logger.error("\n" + "="*70)
            self.logger.error("❌ DATASET VALIDATION FAILED")
            self.logger.error("="*70)


def validate_triplet_sample(triplet_file: str, num_samples: int = 5):
    """Print sample triplets for manual inspection"""
    logger = logging.getLogger(__name__)
    logger.info(f"\n📝 Sample triplets from {triplet_file}:")
    logger.info("-"*70)
    
    with open(triplet_file, 'r') as f:
        lines = f.readlines()
    
    import random
    random.seed(42)
    samples = random.sample(lines, min(num_samples, len(lines)))
    
    for i, line in enumerate(samples, 1):
        triplet = json.loads(line)
        logger.info(f"\nSample {i}:")
        logger.info(f"  Type: {triplet.get('combination_type', 'unknown')}, "
                   f"Difficulty: {triplet.get('difficulty', 'unknown')}")
        logger.info(f"  Anchor DX: {triplet['anchor'].get('dx_code', 'N/A')}")
        logger.info(f"    Text: {triplet['anchor']['text'][:100]}...")
        logger.info(f"  Positive DX: {triplet['positive'].get('dx_code', 'N/A')}")
        logger.info(f"    Text: {triplet['positive']['text'][:100]}...")
        logger.info(f"  Negative DX: {triplet['negative'].get('dx_code', 'N/A')}")
        logger.info(f"    Text: {triplet['negative']['text'][:100]}...")


def main():
    parser = argparse.ArgumentParser(description='Validate triplet dataset')
    parser.add_argument('--train-file', required=True, help='Training triplets file')
    parser.add_argument('--val-file', required=True, help='Validation triplets file')
    parser.add_argument('--test-file', help='Test triplets file (optional)')
    parser.add_argument('--show-samples', type=int, default=5, help='Number of samples to display')
    parser.add_argument('--strict', action='store_true', help='Strict validation mode')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s'
    )
    
    # Run validation
    validator = TripletValidator(strict_mode=args.strict)
    result = validator.validate_all(
        args.train_file,
        args.val_file,
        args.test_file
    )
    
    # Show samples
    if args.show_samples > 0:
        validate_triplet_sample(args.train_file, args.show_samples)
    
    # Exit code
    if result.passed:
        print("\n✅ All validations passed!")
        return 0
    else:
        print(f"\n❌ Validation failed with {len(result.issues)} issues")
        return 1


if __name__ == "__main__":
    exit(main())
