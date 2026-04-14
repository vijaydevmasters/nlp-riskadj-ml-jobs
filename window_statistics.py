"""
Window Statistics Services

Service-oriented architecture for collecting and analyzing evidence window statistics.
"""

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Set

from shared_utilities import JSONLReader


@dataclass
class WindowGenerationStats:
    """Window generation statistics data model"""
    total_windows: int = 0
    charts_processed: int = 0
    unique_evidence_ids: int = 0
    unique_dx_codes: int = 0
    window_types: Dict[str, int] = field(default_factory=dict)
    evidence_positions: Dict[str, int] = field(default_factory=dict)
    avg_window_length: float = 0.0
    windows_per_evidence: float = 0.0


class WindowDistributionAnalyzer:
    """Service for analyzing window distribution patterns"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def analyze_window_distribution(self, windows_file: str) -> Dict:
        """Analyze distribution of window types and positions"""
        
        window_type_counts = defaultdict(int)
        evidence_position_counts = defaultdict(int)
        dx_code_counts = defaultdict(int)
        chart_counts = defaultdict(int)
        evidence_counts = defaultdict(int)
        window_lengths = []
        
        reader = JSONLReader(windows_file)
        total_windows = 0
        
        for record in reader.read_records():
            total_windows += 1
            
            # Track window type distribution
            window_type = record.get('window_type', 'unknown')
            evidence_position = record.get('evidence_position', 'unknown')
            dx_code = record.get('dx_code', 'unknown')
            chart_id = record.get('chart_id', 'unknown')
            evidence_id = record.get('evidence_id', 'unknown')
            
            window_type_counts[window_type] += 1
            evidence_position_counts[evidence_position] += 1
            dx_code_counts[dx_code] += 1
            chart_counts[chart_id] += 1
            evidence_counts[evidence_id] += 1
            
            # Track window length
            window_text = record.get('window_text', '')
            if window_text:
                window_lengths.append(len(window_text.split()))
        
        # Calculate statistics
        avg_window_length = sum(window_lengths) / len(window_lengths) if window_lengths else 0
        windows_per_evidence = total_windows / len(evidence_counts) if evidence_counts else 0
        
        return {
            'total_windows': total_windows,
            'charts_processed': len(chart_counts),
            'unique_evidence_ids': len(evidence_counts),
            'unique_dx_codes': len(dx_code_counts),
            'window_types': dict(window_type_counts),
            'evidence_positions': dict(evidence_position_counts),
            'avg_window_length': avg_window_length,
            'windows_per_evidence': windows_per_evidence,
            'dx_code_distribution': dict(dx_code_counts)
        }


class WindowQualityAnalyzer:
    """Service for analyzing window quality metrics"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def analyze_window_quality(self, windows_file: str) -> Dict:
        """Analyze quality metrics of generated windows"""
        
        reader = JSONLReader(windows_file)
        
        window_lengths = []
        evidence_lengths = []
        coverage_ratios = []
        window_types = defaultdict(int)
        quality_issues = {
            'empty_windows': 0,
            'too_short_windows': 0,
            'duplicate_windows': 0,
            'missing_evidence_id': 0
        }
        
        seen_windows = set()
        
        for record in reader.read_records():
            window_text = record.get('window_text', '')
            evidence_text = record.get('evidence_text', '')
            evidence_id = record.get('evidence_id', '')
            window_type = record.get('window_type', 'unknown')
            
            # Check for quality issues
            if not window_text.strip():
                quality_issues['empty_windows'] += 1
                continue
            
            if len(window_text.split()) < 5:
                quality_issues['too_short_windows'] += 1
            
            if window_text in seen_windows:
                quality_issues['duplicate_windows'] += 1
            else:
                seen_windows.add(window_text)
            
            if not evidence_id:
                quality_issues['missing_evidence_id'] += 1
            
            # Calculate metrics
            window_word_count = len(window_text.split())
            evidence_word_count = len(evidence_text.split()) if evidence_text else 0
            
            window_lengths.append(window_word_count)
            if evidence_word_count > 0:
                evidence_lengths.append(evidence_word_count)
                coverage_ratios.append(evidence_word_count / window_word_count)
            
            window_types[window_type] += 1
        
        # Calculate quality metrics
        avg_window_length = sum(window_lengths) / len(window_lengths) if window_lengths else 0
        avg_evidence_length = sum(evidence_lengths) / len(evidence_lengths) if evidence_lengths else 0
        avg_coverage_ratio = sum(coverage_ratios) / len(coverage_ratios) if coverage_ratios else 0
        
        return {
            'quality_metrics': {
                'avg_window_length': avg_window_length,
                'avg_evidence_length': avg_evidence_length,
                'avg_coverage_ratio': avg_coverage_ratio,
                'total_unique_windows': len(seen_windows)
            },
            'quality_issues': quality_issues,
            'window_type_quality': dict(window_types)
        }


class WindowCoverageAnalyzer:
    """Service for analyzing evidence coverage in windows"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def analyze_evidence_coverage(self, windows_file: str) -> Dict:
        """Analyze how well evidence is covered by windows"""
        
        reader = JSONLReader(windows_file)
        
        evidence_coverage = defaultdict(int)  # evidence_id -> window count
        dx_code_coverage = defaultdict(set)   # dx_code -> set of evidence_ids
        chart_coverage = defaultdict(set)     # chart_id -> set of evidence_ids
        
        for record in reader.read_records():
            evidence_id = record.get('evidence_id', '')
            dx_code = record.get('dx_code', '')
            chart_id = record.get('chart_id', '')
            
            if evidence_id:
                evidence_coverage[evidence_id] += 1
                
            if dx_code and evidence_id:
                dx_code_coverage[dx_code].add(evidence_id)
                
            if chart_id and evidence_id:
                chart_coverage[chart_id].add(evidence_id)
        
        # Calculate coverage statistics
        windows_per_evidence = list(evidence_coverage.values())
        avg_windows_per_evidence = sum(windows_per_evidence) / len(windows_per_evidence) if windows_per_evidence else 0
        
        # Evidence coverage distribution
        coverage_distribution = defaultdict(int)
        for count in windows_per_evidence:
            coverage_distribution[count] += 1
        
        return {
            'coverage_stats': {
                'total_evidence_with_windows': len(evidence_coverage),
                'avg_windows_per_evidence': avg_windows_per_evidence,
                'total_dx_codes_covered': len(dx_code_coverage),
                'total_charts_covered': len(chart_coverage)
            },
            'coverage_distribution': dict(coverage_distribution),
            'dx_code_evidence_counts': {
                dx_code: len(evidence_set) 
                for dx_code, evidence_set in dx_code_coverage.items()
            }
        }


class WindowStatisticsReporter:
    """Service for reporting window statistics"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def print_comprehensive_window_stats(self, distribution_stats: Dict, 
                                       quality_stats: Dict, coverage_stats: Dict):
        """Print comprehensive window statistics"""
        
        self.logger.info("\nEvidence Window Analysis:")
        self.logger.info(f"   Total windows: {distribution_stats['total_windows']:,}")
        self.logger.info(f"   Charts processed: {distribution_stats['charts_processed']:,}")
        self.logger.info(f"   Unique evidence IDs: {distribution_stats['unique_evidence_ids']:,}")
        self.logger.info(f"   Unique DX codes: {distribution_stats['unique_dx_codes']:,}")
        
        self.logger.info("\nWindow Type Distribution:")
        for window_type, count in distribution_stats['window_types'].items():
            percentage = count / distribution_stats['total_windows'] * 100
            self.logger.info(f"   {window_type}: {count:,} ({percentage:.1f}%)")
        
        self.logger.info("\nEvidence Position Distribution:")
        for position, count in distribution_stats['evidence_positions'].items():
            percentage = count / distribution_stats['total_windows'] * 100
            self.logger.info(f"   {position}: {count:,} ({percentage:.1f}%)")
        
        self.logger.info("\nQuality Metrics:")
        quality_metrics = quality_stats['quality_metrics']
        self.logger.info(f"   Average window length: {quality_metrics['avg_window_length']:.1f} words")
        self.logger.info(f"   Average evidence length: {quality_metrics['avg_evidence_length']:.1f} words")
        self.logger.info(f"   Average coverage ratio: {quality_metrics['avg_coverage_ratio']:.2f}")
        self.logger.info(f"   Unique windows: {quality_metrics['total_unique_windows']:,}")
        
        # Report quality issues if any
        quality_issues = quality_stats['quality_issues']
        total_issues = sum(quality_issues.values())
        if total_issues > 0:
            self.logger.info(f"\nQuality Issues ({total_issues} total):")
            for issue_type, count in quality_issues.items():
                if count > 0:
                    self.logger.info(f"   {issue_type.replace('_', ' ').title()}: {count:,}")
        
        self.logger.info("\nCoverage Analysis:")
        coverage_metrics = coverage_stats['coverage_stats']
        self.logger.info(f"   Evidence with windows: {coverage_metrics['total_evidence_with_windows']:,}")
        self.logger.info(f"   Average windows per evidence: {coverage_metrics['avg_windows_per_evidence']:.1f}")
        self.logger.info(f"   DX codes covered: {coverage_metrics['total_dx_codes_covered']:,}")
        
    def export_window_stats(self, distribution_stats: Dict, quality_stats: Dict, 
                           coverage_stats: Dict, output_file: str):
        """Export window statistics to JSON file"""
        
        combined_stats = {
            'distribution': distribution_stats,
            'quality': quality_stats,
            'coverage': coverage_stats,
            'summary': {
                'total_windows': distribution_stats['total_windows'],
                'charts_processed': distribution_stats['charts_processed'],
                'unique_evidence_ids': distribution_stats['unique_evidence_ids'],
                'avg_window_length': quality_stats['quality_metrics']['avg_window_length'],
                'avg_windows_per_evidence': coverage_stats['coverage_stats']['avg_windows_per_evidence']
            }
        }
        
        with open(output_file, 'w') as f:
            json.dump(combined_stats, f, indent=2)
        
        self.logger.info(f"Window statistics exported to: {output_file}")


class WindowStatistics:
    """Main window statistics orchestrator"""
    
    def __init__(self):
        self.distribution_analyzer = WindowDistributionAnalyzer()
        self.quality_analyzer = WindowQualityAnalyzer()
        self.coverage_analyzer = WindowCoverageAnalyzer()
        self.reporter = WindowStatisticsReporter()
        self.logger = logging.getLogger(__name__)
    
    def analyze_evidence_windows(self, windows_file: str) -> Dict:
        """Perform comprehensive analysis of evidence windows"""
        
        if not windows_file or not os.path.exists(windows_file):
            self.logger.warning(f"Windows file not found: {windows_file}")
            return {}
        
        self.logger.info("Analyzing evidence window statistics...")
        
        # Perform all analyses
        distribution_stats = self.distribution_analyzer.analyze_window_distribution(windows_file)
        quality_stats = self.quality_analyzer.analyze_window_quality(windows_file)
        coverage_stats = self.coverage_analyzer.analyze_evidence_coverage(windows_file)
        
        # Print comprehensive report
        self.reporter.print_comprehensive_window_stats(
            distribution_stats, quality_stats, coverage_stats
        )
        
        # Return combined statistics
        return {
            'total_windows': distribution_stats['total_windows'],
            'charts_processed': distribution_stats['charts_processed'],
            'unique_evidence_ids': distribution_stats['unique_evidence_ids'],
            'unique_dx_codes': distribution_stats['unique_dx_codes'],
            'window_types': distribution_stats['window_types'],
            'evidence_positions': distribution_stats['evidence_positions'],
            'windows_per_evidence': distribution_stats['windows_per_evidence'],
            'quality_metrics': quality_stats['quality_metrics'],
            'coverage_stats': coverage_stats['coverage_stats']
        }
    
    def export_comprehensive_stats(self, windows_file: str, output_file: str):
        """Export comprehensive window statistics"""
        
        distribution_stats = self.distribution_analyzer.analyze_window_distribution(windows_file)
        quality_stats = self.quality_analyzer.analyze_window_quality(windows_file)
        coverage_stats = self.coverage_analyzer.analyze_evidence_coverage(windows_file)
        
        self.reporter.export_window_stats(
            distribution_stats, quality_stats, coverage_stats, output_file
        )
