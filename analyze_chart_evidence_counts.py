"""
Chart Evidence Count Analysis Script

Analyzes how many evidences each chart has based on CHRT_IMG_FILE_KEY_ID.
"""

import pandas as pd
import sys

def analyze_chart_evidence(csv_path: str):
    """Analyze evidence counts per chart"""
    
    print("=" * 80)
    print("CHART EVIDENCE COUNT ANALYSIS")
    print("=" * 80)
    
    # Load the evidence data
    print(f"\nLoading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"\nColumns found: {df.columns.tolist()}")
    
    # Total records
    print(f"\n{'='*80}")
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"\nTotal evidence records: {len(df):,}")
    
    # Unique charts
    unique_charts = df['CHRT_IMG_FILE_KEY_ID'].nunique()
    print(f"Total unique charts (CHRT_IMG_FILE_KEY_ID): {unique_charts:,}")
    
    # Evidence per chart
    chart_counts = df.groupby('CHRT_IMG_FILE_KEY_ID').size().reset_index(name='evidence_count')
    chart_counts = chart_counts.sort_values('evidence_count', ascending=False)
    
    print(f"\n{'='*80}")
    print("EVIDENCE COUNT PER CHART STATISTICS")
    print("=" * 80)
    print(f"\nMin entries per chart:     {chart_counts['evidence_count'].min()}")
    print(f"Max entries per chart:     {chart_counts['evidence_count'].max()}")
    print(f"Average entries per chart: {chart_counts['evidence_count'].mean():.2f}")
    print(f"Median entries per chart:  {chart_counts['evidence_count'].median():.1f}")
    print(f"Std Dev:                   {chart_counts['evidence_count'].std():.2f}")
    
    # Distribution of evidence counts
    print(f"\n{'='*80}")
    print("DISTRIBUTION OF EVIDENCE COUNTS")
    print("=" * 80)
    
    bins = [0, 1, 5, 10, 20, 50, 100, 200, 500, 1000, float('inf')]
    labels = ['1', '2-5', '6-10', '11-20', '21-50', '51-100', '101-200', '201-500', '501-1000', '>1000']
    chart_counts['bin'] = pd.cut(chart_counts['evidence_count'], bins=bins, labels=labels)
    distribution = chart_counts['bin'].value_counts().sort_index()
    
    print(f"\nNumber of charts with N evidences:")
    print("-" * 50)
    for bin_label in labels:
        count = distribution.get(bin_label, 0)
        if count > 0:
            pct = count / unique_charts * 100
            bar = "█" * int(pct / 2)
            print(f"  {bin_label:>10} evidences: {count:>5,} charts ({pct:>5.1f}%) {bar}")
    
    # Top charts by evidence count
    print(f"\n{'='*80}")
    print("TOP 20 CHARTS BY EVIDENCE COUNT")
    print("=" * 80)
    print(f"\n{'CHRT_IMG_FILE_KEY_ID':<45} {'Evidence Count':>15}")
    print("-" * 62)
    for _, row in chart_counts.head(20).iterrows():
        print(f"{row['CHRT_IMG_FILE_KEY_ID']:<45} {row['evidence_count']:>15,}")
    
    # Bottom charts by evidence count
    print(f"\n{'='*80}")
    print("BOTTOM 10 CHARTS BY EVIDENCE COUNT")
    print("=" * 80)
    print(f"\n{'CHRT_IMG_FILE_KEY_ID':<45} {'Evidence Count':>15}")
    print("-" * 62)
    for _, row in chart_counts.tail(10).iterrows():
        print(f"{row['CHRT_IMG_FILE_KEY_ID']:<45} {row['evidence_count']:>15,}")
    
    # Save detailed results to CSV
    output_file = csv_path.replace('.csv', '_chart_counts.csv')
    chart_counts[['CHRT_IMG_FILE_KEY_ID', 'evidence_count']].to_csv(output_file, index=False)
    print(f"\n{'='*80}")
    print(f"✅ Detailed chart counts saved to: {output_file}")
    print("=" * 80)
    
    return chart_counts


if __name__ == "__main__":
    # Default path - change this to your CSV file path
    default_path = "./data/evidence_data.csv"
    
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = default_path
        print(f"No path provided. Using default: {csv_path}")
        print("Usage: python analyze_chart_evidence_counts.py <path_to_csv>")
        print()
    
    analyze_chart_evidence(csv_path)


