"""
analyze_evidence_lengths.py

Analyzes evidence text lengths to determine optimal window size for training.
"""

import json
import logging
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple

from config import CONFIG


class EvidenceLengthAnalyzer:
    """Analyze evidence lengths to determine optimal window size"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.evidence_data = []
        self.paragraph_data = []
        
    def load_evidence_data(self, file_paths: List[str]) -> None:
        """Load evidence data from JSONL files"""
        
        for file_path in file_paths:
            if not Path(file_path).exists():
                self.logger.warning(f"File not found: {file_path}")
                continue
                
            with open(file_path, 'r') as f:
                for line in f:
                    try:
                        record = json.loads(line)
                        
                        # Extract evidence text
                        evidence_text = record.get('evidence_text', '')
                        paragraph_text = record.get('paragraph_text', '')
                        
                        if evidence_text:
                            self.evidence_data.append({
                                'evidence_text': evidence_text,
                                'evidence_words': len(evidence_text.split()),
                                'evidence_chars': len(evidence_text),
                                'dx_code': record.get('dx_code', ''),
                                'dx_description': record.get('dx_description', '')
                            })
                        
                        if paragraph_text:
                            self.paragraph_data.append({
                                'paragraph_text': paragraph_text,
                                'paragraph_words': len(paragraph_text.split()),
                                'paragraph_chars': len(paragraph_text),
                                'has_evidence': bool(evidence_text)
                            })
                    
                    except json.JSONDecodeError:
                        continue
        
        self.logger.info(f"Loaded {len(self.evidence_data)} evidence examples")
        self.logger.info(f"Loaded {len(self.paragraph_data)} paragraph examples")
    
    def analyze_evidence_lengths(self) -> Dict:
        """Analyze evidence length statistics"""
        
        if not self.evidence_data:
            raise ValueError("No evidence data loaded")
        
        # Extract word counts
        word_counts = [e['evidence_words'] for e in self.evidence_data]
        char_counts = [e['evidence_chars'] for e in self.evidence_data]
        
        # Calculate statistics
        stats = {
            'count': len(word_counts),
            'word_stats': {
                'mean': np.mean(word_counts),
                'median': np.median(word_counts),
                'std': np.std(word_counts),
                'min': np.min(word_counts),
                'max': np.max(word_counts),
                'percentiles': {
                    '25th': np.percentile(word_counts, 25),
                    '50th': np.percentile(word_counts, 50),
                    '75th': np.percentile(word_counts, 75),
                    '90th': np.percentile(word_counts, 90),
                    '95th': np.percentile(word_counts, 95),
                    '99th': np.percentile(word_counts, 99)
                }
            },
            'char_stats': {
                'mean': np.mean(char_counts),
                'median': np.median(char_counts),
                'std': np.std(char_counts),
                'min': np.min(char_counts),
                'max': np.max(char_counts)
            }
        }
        
        # Distribution of word counts
        word_distribution = Counter(word_counts)
        stats['word_distribution'] = dict(sorted(word_distribution.items()))
        
        # Evidence that would be too long for different window sizes
        for window_size in [10, 15, 20, 25, 30]:
            too_long = sum(1 for wc in word_counts if wc > window_size)
            stats[f'evidence_longer_than_{window_size}_words'] = {
                'count': too_long,
                'percentage': (too_long / len(word_counts)) * 100
            }
        
        return stats
    
    def analyze_paragraph_lengths(self) -> Dict:
        """Analyze paragraph length statistics"""
        
        if not self.paragraph_data:
            return {}
        
        word_counts = [p['paragraph_words'] for p in self.paragraph_data]
        
        return {
            'count': len(word_counts),
            'mean': np.mean(word_counts),
            'median': np.median(word_counts),
            'std': np.std(word_counts),
            'min': np.min(word_counts),
            'max': np.max(word_counts),
            'percentiles': {
                '25th': np.percentile(word_counts, 25),
                '50th': np.percentile(word_counts, 50),
                '75th': np.percentile(word_counts, 75),
                '90th': np.percentile(word_counts, 90),
                '95th': np.percentile(word_counts, 95)
            }
        }
    
    def calculate_signal_ratios(self, window_sizes: List[int] = None) -> pd.DataFrame:
        """Calculate signal-to-noise ratios for different window sizes"""
        
        if window_sizes is None:
            window_sizes = [10, 15, 20, 25, 30, 40, 50]
        
        results = []
        
        for window_size in window_sizes:
            signal_ratios = []
            
            for evidence in self.evidence_data[:1000]:  # Sample for speed
                evidence_words = evidence['evidence_words']
                if evidence_words <= window_size:
                    # Evidence fits in window
                    signal_ratio = evidence_words / window_size
                    signal_ratios.append(signal_ratio)
            
            if signal_ratios:
                results.append({
                    'window_size': window_size,
                    'avg_signal_ratio': np.mean(signal_ratios) * 100,
                    'median_signal_ratio': np.median(signal_ratios) * 100,
                    'min_signal_ratio': np.min(signal_ratios) * 100,
                    'coverage': (len(signal_ratios) / min(1000, len(self.evidence_data))) * 100
                })
        
        return pd.DataFrame(results)
    
    def recommend_window_size(self) -> Tuple[int, Dict]:
        """Recommend optimal window size based on analysis"""
        
        word_counts = [e['evidence_words'] for e in self.evidence_data]
        
        # Key percentiles
        p75 = np.percentile(word_counts, 75)
        p90 = np.percentile(word_counts, 90)
        p95 = np.percentile(word_counts, 95)
        mean_words = np.mean(word_counts)
        
        # Recommendation logic
        recommendations = {}
        
        # Conservative: Cover 95% of evidence with good signal
        conservative_size = int(p95 * 1.5)
        conservative_size = min(conservative_size, 30)  # Cap at 30
        recommendations['conservative'] = {
            'size': conservative_size,
            'reasoning': f"1.5x the 95th percentile ({p95:.1f} words)",
            'coverage': sum(1 for wc in word_counts if wc <= conservative_size) / len(word_counts) * 100,
            'avg_signal_ratio': mean_words / conservative_size * 100
        }
        
        # Balanced: Cover 90% with better signal
        balanced_size = int(p90 * 1.8)
        balanced_size = min(balanced_size, 25)  # Cap at 25
        recommendations['balanced'] = {
            'size': balanced_size,
            'reasoning': f"1.8x the 90th percentile ({p90:.1f} words)",
            'coverage': sum(1 for wc in word_counts if wc <= balanced_size) / len(word_counts) * 100,
            'avg_signal_ratio': mean_words / balanced_size * 100
        }
        
        # Aggressive: High signal, may need multiple windows for long evidence
        aggressive_size = int(p75 * 2)
        aggressive_size = max(aggressive_size, 15)  # At least 15
        recommendations['aggressive'] = {
            'size': aggressive_size,
            'reasoning': f"2x the 75th percentile ({p75:.1f} words)",
            'coverage': sum(1 for wc in word_counts if wc <= aggressive_size) / len(word_counts) * 100,
            'avg_signal_ratio': mean_words / aggressive_size * 100
        }
        
        # Best overall recommendation
        best_size = balanced_size
        
        return best_size, recommendations
    
    def plot_distributions(self, save_path: str = None) -> None:
        """Plot evidence length distributions"""
        
        if not self.evidence_data:
            return
        
        word_counts = [e['evidence_words'] for e in self.evidence_data]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. Histogram of word counts
        axes[0, 0].hist(word_counts, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(np.mean(word_counts), color='red', linestyle='--', label=f'Mean: {np.mean(word_counts):.1f}')
        axes[0, 0].axvline(np.median(word_counts), color='green', linestyle='--', label=f'Median: {np.median(word_counts):.1f}')
        axes[0, 0].set_xlabel('Number of Words')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Evidence Length Distribution (Words)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Cumulative distribution
        sorted_counts = sorted(word_counts)
        cumulative = np.arange(1, len(sorted_counts) + 1) / len(sorted_counts) * 100
        axes[0, 1].plot(sorted_counts, cumulative, linewidth=2)
        axes[0, 1].axhline(90, color='red', linestyle='--', alpha=0.5, label='90th percentile')
        axes[0, 1].axhline(95, color='orange', linestyle='--', alpha=0.5, label='95th percentile')
        axes[0, 1].set_xlabel('Number of Words')
        axes[0, 1].set_ylabel('Cumulative Percentage')
        axes[0, 1].set_title('Cumulative Distribution of Evidence Lengths')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Box plot
        axes[1, 0].boxplot(word_counts, vert=True)
        axes[1, 0].set_ylabel('Number of Words')
        axes[1, 0].set_title('Evidence Length Box Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Signal ratio for different window sizes
        signal_df = self.calculate_signal_ratios()
        axes[1, 1].plot(signal_df['window_size'], signal_df['avg_signal_ratio'], 
                       marker='o', label='Avg Signal Ratio', linewidth=2)
        axes[1, 1].plot(signal_df['window_size'], signal_df['coverage'], 
                       marker='s', label='Coverage %', linewidth=2)
        axes[1, 1].set_xlabel('Window Size (words)')
        axes[1, 1].set_ylabel('Percentage')
        axes[1, 1].set_title('Signal Ratio vs Coverage by Window Size')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def print_analysis_report(self) -> None:
        """Print comprehensive analysis report"""
        
        stats = self.analyze_evidence_lengths()
        para_stats = self.analyze_paragraph_lengths()
        signal_df = self.calculate_signal_ratios()
        best_size, recommendations = self.recommend_window_size()
        
        print("\n" + "="*80)
        print("EVIDENCE LENGTH ANALYSIS REPORT")
        print("="*80)
        
        print(f"\n📊 EVIDENCE STATISTICS ({stats['count']} samples)")
        print("-"*40)
        print(f"Word Count Statistics:")
        print(f"  Mean:   {stats['word_stats']['mean']:.1f} words")
        print(f"  Median: {stats['word_stats']['median']:.1f} words")
        print(f"  Std:    {stats['word_stats']['std']:.1f} words")
        print(f"  Min:    {stats['word_stats']['min']} words")
        print(f"  Max:    {stats['word_stats']['max']} words")
        print(f"\nPercentiles:")
        for p, val in stats['word_stats']['percentiles'].items():
            print(f"  {p}: {val:.1f} words")
        
        if para_stats:
            print(f"\n📄 PARAGRAPH STATISTICS ({para_stats['count']} samples)")
            print("-"*40)
            print(f"  Mean:   {para_stats['mean']:.1f} words")
            print(f"  Median: {para_stats['median']:.1f} words")
            print(f"  Min:    {para_stats['min']} words")
            print(f"  Max:    {para_stats['max']} words")
        
        print("\n🎯 SIGNAL-TO-NOISE RATIOS")
        print("-"*40)
        print(signal_df.to_string(index=False))
        
        print("\n💡 WINDOW SIZE RECOMMENDATIONS")
        print("-"*40)
        for strategy, info in recommendations.items():
            print(f"\n{strategy.upper()} Strategy:")
            print(f"  Window Size: {info['size']} words")
            print(f"  Reasoning:   {info['reasoning']}")
            print(f"  Coverage:    {info['coverage']:.1f}% of evidence fits")
            print(f"  Avg Signal:  {info['avg_signal_ratio']:.1f}% of window is evidence")
        
        print(f"\n✅ RECOMMENDED WINDOW SIZE: {best_size} words")
        
        print("\n📈 EVIDENCE LENGTH DISTRIBUTION")
        print("-"*40)
        word_dist = stats['word_distribution']
        print("Words | Count | Percentage")
        print("------|-------|------------")
        for words in range(1, min(21, max(word_dist.keys()) + 1)):
            count = word_dist.get(words, 0)
            pct = (count / stats['count']) * 100
            bar = '█' * int(pct / 2)
            print(f"{words:5} | {count:5} | {pct:5.1f}% {bar}")
        
        print("\n⚠️  COVERAGE ANALYSIS")
        print("-"*40)
        for window_size in [10, 15, 20, 25, 30]:
            info = stats[f'evidence_longer_than_{window_size}_words']
            covered = 100 - info['percentage']
            print(f"Window size {window_size:2} words: {covered:.1f}% coverage "
                  f"({info['count']} evidence items too long)")


def main():
    """Main function to run analysis"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze evidence lengths for window size selection')
    parser.add_argument('--input', '-i', nargs='+', 
                       default=[CONFIG.evidence_paragraphs_file],
                       help='Input JSONL files with evidence data')
    parser.add_argument('--plot', action='store_true',
                       help='Generate distribution plots')
    parser.add_argument('--save-plot', type=str,
                       help='Save plot to file')
    parser.add_argument('--export-stats', type=str,
                       help='Export statistics to JSON file')
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    # Run analysis
    analyzer = EvidenceLengthAnalyzer()
    
    print(f"Loading evidence data from {len(args.input)} file(s)...")
    analyzer.load_evidence_data(args.input)
    
    if len(analyzer.evidence_data) == 0:
        print("❌ No evidence data found!")
        return
    
    # Print report
    analyzer.print_analysis_report()
    
    # Generate plots if requested
    if args.plot or args.save_plot:
        analyzer.plot_distributions(args.save_plot)
    
    # Export statistics if requested
    if args.export_stats:
        stats = analyzer.analyze_evidence_lengths()
        best_size, recommendations = analyzer.recommend_window_size()
        
        export_data = {
            'statistics': stats,
            'recommendations': recommendations,
            'best_window_size': best_size
        }
        
        with open(args.export_stats, 'w') as f:
            json.dump(export_data, f, indent=2)
        print(f"\n📊 Statistics exported to {args.export_stats}")


if __name__ == "__main__":
    main()
