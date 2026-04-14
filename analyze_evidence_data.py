import pandas as pd
from collections import defaultdict

# Analysis script to find multi-label evidence
def analyze_multilabel_evidence(csv_path):
    """
    Find evidence text that has multiple diagnosis codes assigned
    """
    
    # Read CSV
    df = pd.read_csv(csv_path)
    
    print(f"Total records: {len(df):,}")
    print(f"\nColumns: {df.columns.tolist()}\n")
    
    # Group by (chart_id, page_number, coordinate_val, evidence_text)
    # to find same evidence with different dx_codes
    group_cols = ['CHRT_IMG_FILE_KEY_ID', 'CHRT_PAGE_NO', 'COORDINATE_VAL', 'EVIDENCE_TXT']
    
    # Create grouping key
    df['evidence_key'] = df.apply(
        lambda row: f"{row['CHRT_IMG_FILE_KEY_ID']}|{row['CHRT_PAGE_NO']}|{row['COORDINATE_VAL']}|{row['EVIDENCE_TXT']}", 
        axis=1
    )
    
    # Count dx_codes per evidence_key
    evidence_dx_counts = df.groupby('evidence_key')['DX_CD'].nunique()
    
    # Find multi-label evidence (same evidence, multiple codes)
    multilabel_keys = evidence_dx_counts[evidence_dx_counts > 1]
    
    print(f"=" * 80)
    print(f"MULTI-LABEL ANALYSIS")
    print(f"=" * 80)
    print(f"\nTotal unique evidence instances: {len(evidence_dx_counts):,}")
    print(f"Evidence with SINGLE label: {len(evidence_dx_counts[evidence_dx_counts == 1]):,}")
    print(f"Evidence with MULTIPLE labels: {len(multilabel_keys):,}")
    print(f"\nMulti-label rate: {len(multilabel_keys) / len(evidence_dx_counts) * 100:.2f}%")
    
    if len(multilabel_keys) > 0:
        print(f"\n" + "=" * 80)
        print(f"DISTRIBUTION OF MULTI-LABEL EVIDENCE")
        print(f"=" * 80)
        
        label_count_dist = multilabel_keys.value_counts().sort_index()
        for num_labels, count in label_count_dist.items():
            print(f"  {int(num_labels)} diagnosis codes: {count:,} evidence instances")
        
        # Show examples
        print(f"\n" + "=" * 80)
        print(f"TOP 20 EXAMPLES OF MULTI-LABEL EVIDENCE")
        print(f"=" * 80)
        
        for i, (key, num_codes) in enumerate(multilabel_keys.head(20).items()):
            # Get all records for this evidence
            evidence_records = df[df['evidence_key'] == key]
            
            chart_id = evidence_records.iloc[0]['CHRT_IMG_FILE_KEY_ID']
            page_no = evidence_records.iloc[0]['CHRT_PAGE_NO']
            evidence_text = evidence_records.iloc[0]['EVIDENCE_TXT']
            coords = evidence_records.iloc[0]['COORDINATE_VAL']
            
            dx_codes = evidence_records['DX_CD'].tolist()
            dx_descriptions = evidence_records['DX_DSC'].tolist()
            
            print(f"\n{i+1}. Chart: {chart_id}, Page: {page_no}")
            print(f"   Coordinates: {coords}")
            print(f"   Evidence: \"{evidence_text[:100]}...\"" if len(evidence_text) > 100 else f"   Evidence: \"{evidence_text}\"")
            print(f"   Assigned {len(dx_codes)} codes:")
            for dx_code, dx_desc in zip(dx_codes, dx_descriptions):
                print(f"      - {dx_code}: {dx_desc}")
    
    # Additional analysis: Same text different pages
    print(f"\n" + "=" * 80)
    print(f"SAME EVIDENCE TEXT ON DIFFERENT PAGES/CHARTS")
    print(f"=" * 80)
    
    text_occurrences = df.groupby('EVIDENCE_TXT').agg({
        'CHRT_IMG_FILE_KEY_ID': 'nunique',
        'CHRT_PAGE_NO': 'nunique',
        'DX_CD': 'nunique'
    }).rename(columns={
        'CHRT_IMG_FILE_KEY_ID': 'unique_charts',
        'CHRT_PAGE_NO': 'unique_pages',
        'DX_CD': 'unique_dx_codes'
    })
    
    # Evidence appearing on multiple pages
    multi_page_evidence = text_occurrences[text_occurrences['unique_pages'] > 1]
    print(f"\nEvidence text appearing on multiple pages: {len(multi_page_evidence):,}")
    
    # Evidence appearing in multiple charts
    multi_chart_evidence = text_occurrences[text_occurrences['unique_charts'] > 1]
    print(f"Evidence text appearing in multiple charts: {len(multi_chart_evidence):,}")
    
    print(f"\nTop 10 most repeated evidence texts:")
    top_repeated = df['EVIDENCE_TXT'].value_counts().head(10)
    for text, count in top_repeated.items():
        print(f"  {count:,}x: \"{text[:80]}...\"" if len(text) > 80 else f"  {count:,}x: \"{text}\"")
    
    return df, multilabel_keys

# Run analysis
csv_path = "data/evidence_data.csv"
df, multilabel_keys = analyze_multilabel_evidence(csv_path)