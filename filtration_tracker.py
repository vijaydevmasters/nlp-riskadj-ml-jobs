"""
Filtration Statistics Tracker

Tracks all filtration steps in the triplet generation pipeline and outputs
detailed JSON statistics showing what was filtered at each stage.

This module has NEGLIGIBLE performance impact - just integer increments
during processing and a single JSON write at the end.
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Dict, Optional
from pathlib import Path


@dataclass
class WindowFiltrationStats:
    """Track window-level filtrations"""
    # Input counts
    total_windows_in_file: int = 0
    
    # Filtration reasons
    windows_without_evidence_id: int = 0
    windows_with_empty_text: int = 0
    windows_with_duplicate_text: int = 0
    
    # Output
    windows_indexed: int = 0
    
    # Evidence-level stats (after indexing)
    total_unique_evidences: int = 0
    evidences_with_single_window: int = 0  # Can't create positive pairs
    evidences_with_multiple_windows: int = 0  # Can create pairs
    
    # DX code stats
    total_unique_dx_codes: int = 0
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass 
class TripletFiltrationStats:
    """Track triplet-level filtrations"""
    # Positive pair generation
    total_evidence_dx_combinations: int = 0
    evidence_dx_skipped_budget_exhausted: int = 0
    evidence_dx_skipped_zero_quota: int = 0
    
    # Window deduplication during generation
    windows_deduplicated_during_generation: int = 0
    
    # Positive pair filtrations (W-W-W and W-W-D require cross-evidence positives)
    candidate_positive_pairs_www: int = 0
    positive_pairs_www_skipped_same_text: int = 0
    positive_pairs_www_skipped_no_cross_evidence: int = 0
    
    candidate_positive_pairs_wwd: int = 0
    positive_pairs_wwd_skipped_same_text: int = 0
    positive_pairs_wwd_skipped_no_cross_evidence: int = 0
    
    # W-D-W and W-D-D skip if anchor == description
    wdw_skipped_anchor_equals_description: int = 0
    wdd_skipped_anchor_equals_description: int = 0
    
    # Budget limits
    triplets_before_quota_limit: int = 0
    triplets_trimmed_by_quota: int = 0
    
    # Final output
    final_triplets: int = 0
    
    # Combination breakdown
    triplets_www: int = 0
    triplets_wwd: int = 0
    triplets_wdw: int = 0
    triplets_wdd: int = 0
    
    # NEW: Detailed distribution tracking
    quota_distribution: Dict[str, int] = field(default_factory=dict)  # quota -> count
    window_count_distribution: Dict[str, int] = field(default_factory=dict)  # window_count -> count
    budget_per_dx_code: Dict[str, int] = field(default_factory=dict)  # dx_code -> budget
    evidences_per_dx_code: Dict[str, int] = field(default_factory=dict)  # dx_code -> evidence_count
    dx_codes_with_single_evidence: int = 0  # Cannot do cross-evidence triplets
    
    # NEW: Budget constraint tracking
    budget_constraints: Dict[str, int] = field(default_factory=dict)  # Tracks min/max caps
    
    # NEW: Per-combination quota allocation tracking
    quota_allocated_www: int = 0
    quota_allocated_wwd: int = 0
    quota_allocated_wdw: int = 0
    quota_allocated_wdd: int = 0
    
    # NEW: Attempt tracking per combination
    attempts_www: int = 0
    attempts_wwd: int = 0
    attempts_wdw: int = 0
    attempts_wdd: int = 0
    
    # NEW: Per-DX code budget utilization tracking
    budget_utilization_per_code: Dict[str, Dict] = field(default_factory=dict)  # dx_code -> {budget, generated, efficiency}
    budget_waste_categories: Dict[str, int] = field(default_factory=dict)  # Track why budget was wasted
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class FiltrationReport:
    """Complete filtration report"""
    pipeline_stage: str = "triplet_generation"
    
    # Config used
    config: Dict = field(default_factory=dict)
    
    # Input stats
    total_charts_requested: int = 0
    total_charts_with_evidence: int = 0
    total_evidence_items_in_csv: int = 0
    
    # Filtration details
    window_filtrations: WindowFiltrationStats = field(default_factory=WindowFiltrationStats)
    triplet_filtrations: TripletFiltrationStats = field(default_factory=TripletFiltrationStats)
    
    # Summary (calculated)
    summary: Dict = field(default_factory=dict)
    
    def calculate_summary(self):
        """Calculate summary percentages"""
        wf = self.window_filtrations
        tf = self.triplet_filtrations
        
        # Safe division helper
        def safe_pct(num, denom):
            return (num / denom * 100) if denom > 0 else 0.0
        
        self.summary = {
            # Window filtration summary
            "window_filtration": {
                "total_input": wf.total_windows_in_file,
                "lost_to_no_evidence_id": wf.windows_without_evidence_id,
                "lost_to_empty_text": wf.windows_with_empty_text,
                "lost_to_duplicate_text": wf.windows_with_duplicate_text,
                "total_lost": wf.windows_without_evidence_id + wf.windows_with_empty_text + wf.windows_with_duplicate_text,
                "kept": wf.windows_indexed,
                "kept_percentage": safe_pct(wf.windows_indexed, wf.total_windows_in_file),
            },
            
            # Evidence filtration summary  
            "evidence_filtration": {
                "total_unique_evidences": wf.total_unique_evidences,
                "usable_evidences_gte_2_windows": wf.evidences_with_multiple_windows,
                "lost_single_window_evidences": wf.evidences_with_single_window,
                "lost_percentage": safe_pct(wf.evidences_with_single_window, wf.total_unique_evidences),
            },
            
            # Triplet generation summary
            "triplet_generation": {
                "evidence_dx_combinations_processed": tf.total_evidence_dx_combinations,
                "skipped_budget_exhausted": tf.evidence_dx_skipped_budget_exhausted,
                "skipped_zero_quota": tf.evidence_dx_skipped_zero_quota,
                
                "www_candidates": tf.candidate_positive_pairs_www,
                "www_lost_same_text": tf.positive_pairs_www_skipped_same_text,
                "www_lost_no_cross_evidence": tf.positive_pairs_www_skipped_no_cross_evidence,
                "www_final": tf.triplets_www,
                
                "wwd_candidates": tf.candidate_positive_pairs_wwd,
                "wwd_lost_same_text": tf.positive_pairs_wwd_skipped_same_text,
                "wwd_lost_no_cross_evidence": tf.positive_pairs_wwd_skipped_no_cross_evidence,
                "wwd_final": tf.triplets_wwd,
                
                "wdw_skipped_text_match": tf.wdw_skipped_anchor_equals_description,
                "wdw_final": tf.triplets_wdw,
                
                "wdd_skipped_text_match": tf.wdd_skipped_anchor_equals_description,
                "wdd_final": tf.triplets_wdd,
                
                "total_before_quota": tf.triplets_before_quota_limit,
                "trimmed_by_quota": tf.triplets_trimmed_by_quota,
                "final_triplets": tf.final_triplets,
            },
            
            # NEW: Detailed analysis
            "detailed_analysis": {
                # Budget analysis
                "total_dx_codes": len(tf.budget_per_dx_code),
                "dx_codes_with_single_evidence": tf.dx_codes_with_single_evidence,
                "total_budget_allocated": sum(tf.budget_per_dx_code.values()),
                
                # Budget constraints analysis
                "budget_constraints": tf.budget_constraints,
                
                # Quota distribution histogram
                "quota_distribution": self._create_histogram(tf.quota_distribution),
                
                # Window count distribution
                "window_count_distribution": self._create_histogram(tf.window_count_distribution),
                
                # Per-combination quota vs output
                "combination_efficiency": {
                    "www": {
                        "quota_allocated": tf.quota_allocated_www,
                        "attempts": tf.attempts_www,
                        "generated": tf.triplets_www,
                        "efficiency_pct": safe_pct(tf.triplets_www, tf.quota_allocated_www)
                    },
                    "wwd": {
                        "quota_allocated": tf.quota_allocated_wwd,
                        "attempts": tf.attempts_wwd,
                        "generated": tf.triplets_wwd,
                        "efficiency_pct": safe_pct(tf.triplets_wwd, tf.quota_allocated_wwd)
                    },
                    "wdw": {
                        "quota_allocated": tf.quota_allocated_wdw,
                        "attempts": tf.attempts_wdw,
                        "generated": tf.triplets_wdw,
                        "efficiency_pct": safe_pct(tf.triplets_wdw, tf.quota_allocated_wdw)
                    },
                    "wdd": {
                        "quota_allocated": tf.quota_allocated_wdd,
                        "attempts": tf.attempts_wdd,
                        "generated": tf.triplets_wdd,
                        "efficiency_pct": safe_pct(tf.triplets_wdd, tf.quota_allocated_wdd)
                    }
                },
                
                # Top DX codes by budget and evidences
                "top_dx_codes_by_budget": self._get_top_items(tf.budget_per_dx_code, 20),
                "top_dx_codes_by_evidences": self._get_top_items(tf.evidences_per_code, 20),
                
                # NEW: Budget utilization analysis
                "budget_utilization_summary": self._analyze_budget_utilization(tf.budget_utilization_per_code),
                "budget_waste_breakdown": tf.budget_waste_categories,
            },
            
            # Overall efficiency
            "overall_efficiency": {
                "windows_to_triplets_ratio": safe_pct(tf.final_triplets, wf.windows_indexed),
                "charts_to_triplets_ratio": tf.final_triplets / max(self.total_charts_with_evidence, 1),
                "budget_to_triplets_efficiency": safe_pct(tf.final_triplets, sum(tf.budget_per_dx_code.values())),
            }
        }
    
    def _create_histogram(self, distribution: Dict[str, int]) -> Dict:
        """Create histogram with sorted keys"""
        if not distribution:
            return {}
        
        sorted_items = sorted([(int(k), v) for k, v in distribution.items()])
        return {str(k): v for k, v in sorted_items}
    
    def _get_top_items(self, items_dict: Dict[str, int], top_n: int = 20) -> list:
        """Get top N items sorted by value"""
        if not items_dict:
            return []
        
        sorted_items = sorted(items_dict.items(), key=lambda x: x[1], reverse=True)
        return [{"code": k, "count": v} for k, v in sorted_items[:top_n]]
    
    def _analyze_budget_utilization(self, utilization_data: Dict[str, Dict]) -> Dict:
        """Analyze budget utilization across all DX codes"""
        if not utilization_data:
            return {}
        
        total_budget = sum(data['budget'] for data in utilization_data.values())
        total_generated = sum(data['generated'] for data in utilization_data.values())
        total_wasted = sum(data['wasted'] for data in utilization_data.values())
        
        # Categorize codes by efficiency
        high_efficiency = []  # >80%
        medium_efficiency = []  # 50-80%
        low_efficiency = []  # 20-50%
        very_low_efficiency = []  # <20%
        zero_generated = []  # 0%
        
        for dx_code, data in utilization_data.items():
            eff = data['efficiency_pct']
            if eff == 0:
                zero_generated.append(dx_code)
            elif eff < 20:
                very_low_efficiency.append(dx_code)
            elif eff < 50:
                low_efficiency.append(dx_code)
            elif eff < 80:
                medium_efficiency.append(dx_code)
            else:
                high_efficiency.append(dx_code)
        
        # Find worst offenders (highest budget waste)
        sorted_by_waste = sorted(
            utilization_data.items(),
            key=lambda x: x[1]['wasted'],
            reverse=True
        )
        worst_offenders = [
            {
                'dx_code': code,
                'budget': data['budget'],
                'generated': data['generated'],
                'wasted': data['wasted'],
                'efficiency_pct': data['efficiency_pct']
            }
            for code, data in sorted_by_waste[:20]
        ]
        
        return {
            'total_codes': len(utilization_data),
            'total_budget': total_budget,
            'total_generated': total_generated,
            'total_wasted': total_wasted,
            'overall_efficiency_pct': (total_generated / total_budget * 100) if total_budget > 0 else 0.0,
            
            'efficiency_distribution': {
                'high_efficiency_codes_80_100_pct': len(high_efficiency),
                'medium_efficiency_codes_50_80_pct': len(medium_efficiency),
                'low_efficiency_codes_20_50_pct': len(low_efficiency),
                'very_low_efficiency_codes_0_20_pct': len(very_low_efficiency),
                'zero_generated_codes': len(zero_generated)
            },
            
            'worst_offenders_by_waste': worst_offenders
        }
    
    def to_dict(self) -> Dict:
        """Convert to dict for JSON serialization"""
        self.calculate_summary()
        return {
            "pipeline_stage": self.pipeline_stage,
            "config": self.config,
            "input_stats": {
                "total_charts_requested": self.total_charts_requested,
                "total_charts_with_evidence": self.total_charts_with_evidence,
                "total_evidence_items_in_csv": self.total_evidence_items_in_csv,
            },
            "window_filtrations": self.window_filtrations.to_dict(),
            "triplet_filtrations": self.triplet_filtrations.to_dict(),
            "summary": self.summary
        }
    
    def save_to_json(self, output_path: str):
        """Save report to JSON file"""
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logging.getLogger(__name__).info(f"📊 Filtration report saved to: {output_path}")
    
    def print_summary(self):
        """Print human-readable summary to logs"""
        logger = logging.getLogger(__name__)
        
        self.calculate_summary()
        wf = self.window_filtrations
        tf = self.triplet_filtrations
        s = self.summary
        
        logger.info("\n" + "=" * 80)
        logger.info("📊 FILTRATION REPORT SUMMARY")
        logger.info("=" * 80)
        
        logger.info(f"\n🔹 INPUT:")
        logger.info(f"   Charts requested: {self.total_charts_requested:,}")
        logger.info(f"   Charts with evidence: {self.total_charts_with_evidence:,}")
        logger.info(f"   Evidence items in CSV: {self.total_evidence_items_in_csv:,}")
        
        logger.info(f"\n🔹 WINDOW FILTRATIONS (from evidence_windows.jsonl):")
        logger.info(f"   Total windows in file: {wf.total_windows_in_file:,}")
        logger.info(f"   ├─ ❌ No evidence_id: {wf.windows_without_evidence_id:,} ({s['window_filtration']['lost_to_no_evidence_id'] / max(wf.total_windows_in_file, 1) * 100:.1f}%)")
        logger.info(f"   ├─ ❌ Empty text: {wf.windows_with_empty_text:,}")
        logger.info(f"   ├─ ❌ Duplicate text: {wf.windows_with_duplicate_text:,}")
        logger.info(f"   └─ ✅ Indexed: {wf.windows_indexed:,} ({s['window_filtration']['kept_percentage']:.1f}%)")
        
        logger.info(f"\n🔹 EVIDENCE FILTRATIONS:")
        logger.info(f"   Total unique evidences: {wf.total_unique_evidences:,}")
        logger.info(f"   ├─ ❌ Single window (can't pair): {wf.evidences_with_single_window:,} ({s['evidence_filtration']['lost_percentage']:.1f}%)")
        logger.info(f"   └─ ✅ Multiple windows (usable): {wf.evidences_with_multiple_windows:,}")
        
        logger.info(f"\n🔹 TRIPLET GENERATION:")
        logger.info(f"   Evidence-DX combinations: {tf.total_evidence_dx_combinations:,}")
        logger.info(f"   ├─ ❌ Budget exhausted: {tf.evidence_dx_skipped_budget_exhausted:,}")
        logger.info(f"   ├─ ❌ Zero quota: {tf.evidence_dx_skipped_zero_quota:,}")
        logger.info(f"   └─ Processed: {tf.total_evidence_dx_combinations - tf.evidence_dx_skipped_budget_exhausted - tf.evidence_dx_skipped_zero_quota:,}")
        
        logger.info(f"\n   W-W-W (Window-Window-Window):")
        logger.info(f"   ├─ Candidates: {tf.candidate_positive_pairs_www:,}")
        logger.info(f"   ├─ ❌ Same text: {tf.positive_pairs_www_skipped_same_text:,}")
        logger.info(f"   ├─ ❌ No cross-evidence: {tf.positive_pairs_www_skipped_no_cross_evidence:,}")
        logger.info(f"   └─ ✅ Generated: {tf.triplets_www:,}")
        
        logger.info(f"\n   W-W-D (Window-Window-Description):")
        logger.info(f"   ├─ Candidates: {tf.candidate_positive_pairs_wwd:,}")
        logger.info(f"   ├─ ❌ Same text: {tf.positive_pairs_wwd_skipped_same_text:,}")
        logger.info(f"   ├─ ❌ No cross-evidence: {tf.positive_pairs_wwd_skipped_no_cross_evidence:,}")
        logger.info(f"   └─ ✅ Generated: {tf.triplets_wwd:,}")
        
        logger.info(f"\n   W-D-W (Window-Description-Window):")
        logger.info(f"   ├─ ❌ Anchor=Description: {tf.wdw_skipped_anchor_equals_description:,}")
        logger.info(f"   └─ ✅ Generated: {tf.triplets_wdw:,}")
        
        logger.info(f"\n   W-D-D (Window-Description-Description):")
        logger.info(f"   ├─ ❌ Anchor=Description: {tf.wdd_skipped_anchor_equals_description:,}")
        logger.info(f"   └─ ✅ Generated: {tf.triplets_wdd:,}")
        
        logger.info(f"\n🔹 FINAL OUTPUT:")
        logger.info(f"   Triplets before quota: {tf.triplets_before_quota_limit:,}")
        logger.info(f"   Trimmed by quota: {tf.triplets_trimmed_by_quota:,}")
        logger.info(f"   ✅ FINAL TRIPLETS: {tf.final_triplets:,}")
        
        logger.info(f"\n🔹 EFFICIENCY:")
        logger.info(f"   Windows → Triplets: {s['overall_efficiency']['windows_to_triplets_ratio']:.2f}%")
        logger.info(f"   Triplets per chart: {s['overall_efficiency']['charts_to_triplets_ratio']:.1f}")
        
        logger.info("=" * 80 + "\n")


class FiltrationTracker:
    """Tracks filtrations during triplet generation pipeline"""
    
    def __init__(self):
        self.report = FiltrationReport()
        self.logger = logging.getLogger(__name__)
    
    # === Input Stats ===
    def set_input_stats(self, charts_requested: int, charts_with_evidence: int, evidence_items: int):
        self.report.total_charts_requested = charts_requested
        self.report.total_charts_with_evidence = charts_with_evidence
        self.report.total_evidence_items_in_csv = evidence_items
    
    def set_config(self, config: Dict):
        self.report.config = config
    
    # === Window Filtrations ===
    def track_window_read(self):
        self.report.window_filtrations.total_windows_in_file += 1
    
    def track_window_no_evidence_id(self):
        self.report.window_filtrations.windows_without_evidence_id += 1
    
    def track_window_empty_text(self):
        self.report.window_filtrations.windows_with_empty_text += 1
    
    def track_window_duplicate_text(self):
        self.report.window_filtrations.windows_with_duplicate_text += 1
    
    def track_window_indexed(self):
        self.report.window_filtrations.windows_indexed += 1
    
    # === Evidence Filtrations ===
    def set_evidence_stats(self, total: int, single_window: int, multiple_windows: int):
        self.report.window_filtrations.total_unique_evidences = total
        self.report.window_filtrations.evidences_with_single_window = single_window
        self.report.window_filtrations.evidences_with_multiple_windows = multiple_windows
    
    def set_dx_code_count(self, count: int):
        self.report.window_filtrations.total_unique_dx_codes = count
    
    # === Triplet Generation ===
    def track_evidence_dx_combination(self):
        self.report.triplet_filtrations.total_evidence_dx_combinations += 1
    
    def track_evidence_dx_budget_exhausted(self):
        self.report.triplet_filtrations.evidence_dx_skipped_budget_exhausted += 1
    
    def track_evidence_dx_zero_quota(self):
        self.report.triplet_filtrations.evidence_dx_skipped_zero_quota += 1
    
    def track_window_deduplicated(self, count: int = 1):
        self.report.triplet_filtrations.windows_deduplicated_during_generation += count
    
    # W-W-W tracking
    def track_www_candidate(self):
        self.report.triplet_filtrations.candidate_positive_pairs_www += 1
    
    def track_www_same_text(self):
        self.report.triplet_filtrations.positive_pairs_www_skipped_same_text += 1
    
    def track_www_no_cross_evidence(self):
        self.report.triplet_filtrations.positive_pairs_www_skipped_no_cross_evidence += 1
    
    def track_www_generated(self, count: int = 1):
        self.report.triplet_filtrations.triplets_www += count
    
    # W-W-D tracking
    def track_wwd_candidate(self):
        self.report.triplet_filtrations.candidate_positive_pairs_wwd += 1
    
    def track_wwd_same_text(self):
        self.report.triplet_filtrations.positive_pairs_wwd_skipped_same_text += 1
    
    def track_wwd_no_cross_evidence(self):
        self.report.triplet_filtrations.positive_pairs_wwd_skipped_no_cross_evidence += 1
    
    def track_wwd_generated(self, count: int = 1):
        self.report.triplet_filtrations.triplets_wwd += count
    
    # W-D-W tracking
    def track_wdw_anchor_equals_description(self):
        self.report.triplet_filtrations.wdw_skipped_anchor_equals_description += 1
    
    def track_wdw_generated(self, count: int = 1):
        self.report.triplet_filtrations.triplets_wdw += count
    
    # W-D-D tracking
    def track_wdd_anchor_equals_description(self):
        self.report.triplet_filtrations.wdd_skipped_anchor_equals_description += 1
    
    def track_wdd_generated(self, count: int = 1):
        self.report.triplet_filtrations.triplets_wdd += count
    
    # Quota tracking
    def track_triplets_before_quota(self, count: int):
        self.report.triplet_filtrations.triplets_before_quota_limit += count
    
    def track_triplets_trimmed(self, count: int):
        self.report.triplet_filtrations.triplets_trimmed_by_quota += count
    
    def track_final_triplets(self, count: int):
        self.report.triplet_filtrations.final_triplets = count
    
    # NEW: Detailed distribution tracking
    def track_quota_assigned(self, quota: int):
        """Track quota distribution"""
        quota_key = str(quota)
        if quota_key not in self.report.triplet_filtrations.quota_distribution:
            self.report.triplet_filtrations.quota_distribution[quota_key] = 0
        self.report.triplet_filtrations.quota_distribution[quota_key] += 1
    
    def track_window_count(self, window_count: int):
        """Track window count per evidence"""
        count_key = str(window_count)
        if count_key not in self.report.triplet_filtrations.window_count_distribution:
            self.report.triplet_filtrations.window_count_distribution[count_key] = 0
        self.report.triplet_filtrations.window_count_distribution[count_key] += 1
    
    def set_budget_info(self, budgets: Dict[str, int], evidences_per_code: Dict[str, int]):
        """Store budget allocation per DX code"""
        self.report.triplet_filtrations.budget_per_dx_code = budgets
        self.report.triplet_filtrations.evidences_per_code = evidences_per_code
        
        # Count DX codes with only one evidence
        single_evidence_codes = sum(1 for count in evidences_per_code.values() if count == 1)
        self.report.triplet_filtrations.dx_codes_with_single_evidence = single_evidence_codes
    
    def set_budget_constraints(self, constraints: Dict[str, int]):
        """Store budget constraint information"""
        self.report.triplet_filtrations.budget_constraints = constraints
    
    def track_quota_allocated(self, combination_type: str, quota: int):
        """Track quota allocated to each combination type"""
        if combination_type == 'W-W-W':
            self.report.triplet_filtrations.quota_allocated_www += quota
        elif combination_type == 'W-W-D':
            self.report.triplet_filtrations.quota_allocated_wwd += quota
        elif combination_type == 'W-D-W':
            self.report.triplet_filtrations.quota_allocated_wdw += quota
        elif combination_type == 'W-D-D':
            self.report.triplet_filtrations.quota_allocated_wdd += quota
    
    def track_attempt(self, combination_type: str):
        """Track generation attempts per combination type"""
        if combination_type == 'W-W-W':
            self.report.triplet_filtrations.attempts_www += 1
        elif combination_type == 'W-W-D':
            self.report.triplet_filtrations.attempts_wwd += 1
        elif combination_type == 'W-D-W':
            self.report.triplet_filtrations.attempts_wdw += 1
        elif combination_type == 'W-D-D':
            self.report.triplet_filtrations.attempts_wdd += 1
    
    # NEW: Per-DX code budget utilization tracking
    def track_code_generation(self, dx_code: str, budget: int, generated: int):
        """Track how much of a DX code's budget was actually used"""
        self.report.triplet_filtrations.budget_utilization_per_code[dx_code] = {
            'budget': budget,
            'generated': generated,
            'wasted': budget - generated,
            'efficiency_pct': (generated / budget * 100) if budget > 0 else 0.0
        }
    
    def track_budget_waste(self, category: str, amount: int = 1):
        """Track reasons why budget was wasted"""
        if category not in self.report.triplet_filtrations.budget_waste_categories:
            self.report.triplet_filtrations.budget_waste_categories[category] = 0
        self.report.triplet_filtrations.budget_waste_categories[category] += amount
    
    # === Output ===
    def get_report(self) -> FiltrationReport:
        return self.report
    
    def save_and_print(self, output_dir: str):
        """Save report to JSON and print summary"""
        output_path = Path(output_dir) / "filtration_report.json"
        self.report.save_to_json(str(output_path))
        self.report.print_summary()
        return str(output_path)
