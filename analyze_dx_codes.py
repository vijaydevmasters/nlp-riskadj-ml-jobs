"""
DX Code Analysis Script.

Input  : Any CSV that contains a DX_CD column (and optionally DX_DSC).
         Typical sources: model predictions, ground-truth exports, pipeline
         output files stored in GCS / Cloud SQL exports.

Outputs:
  1. Console summary  — unique code count + top-N breakdown
  2. dx_code_counts.csv — every DX code with its record count, sorted most → least
"""

import sys
import pandas as pd

# ── Configuration ─────────────────────────────────────────────────────────────
INPUT_CSV       = r"path/to/your_data.csv"   # set this before running
OUTPUT_CSV      = r"dx_code_counts.csv"
DX_CD_COL       = "DX_CD"
DX_DSC_COL      = "DX_DSC"                   # optional — included when present
TOP_N_PREVIEW   = 20                          # codes to print in console summary
# ──────────────────────────────────────────────────────────────────────────────


def analyze_dx_codes(
    input_csv: str,
    output_csv: str = OUTPUT_CSV,
    dx_cd_col: str = DX_CD_COL,
    dx_dsc_col: str = DX_DSC_COL,
    top_n: int = TOP_N_PREVIEW,
) -> pd.DataFrame:
    df = pd.read_csv(input_csv, dtype=str)

    if dx_cd_col not in df.columns:
        raise ValueError(
            f"Column '{dx_cd_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    df[dx_cd_col] = df[dx_cd_col].str.strip()

    total_records  = len(df)
    unique_codes   = df[dx_cd_col].nunique()
    missing_codes  = df[dx_cd_col].isna().sum()

    print("=" * 55)
    print("  DX CODE ANALYSIS")
    print("=" * 55)
    print(f"  Total records      : {total_records:,}")
    print(f"  Unique DX codes    : {unique_codes:,}")
    print(f"  Missing DX_CD rows : {missing_codes:,}")
    print("=" * 55)

    counts = (
        df.groupby(dx_cd_col, dropna=False)
        .size()
        .reset_index(name="RECORD_COUNT")
        .sort_values("RECORD_COUNT", ascending=False)
        .reset_index(drop=True)
    )
    counts.insert(0, "RANK", range(1, len(counts) + 1))

    # Attach description column when available
    if dx_dsc_col in df.columns:
        desc_map = (
            df.dropna(subset=[dx_cd_col])
            .drop_duplicates(subset=[dx_cd_col])
            .set_index(dx_cd_col)[dx_dsc_col]
        )
        counts[dx_dsc_col] = counts[dx_cd_col].map(desc_map)

    counts.to_csv(output_csv, index=False)
    print(f"\n  Full breakdown saved to: {output_csv}\n")

    preview_cols = ["RANK", dx_cd_col]
    if dx_dsc_col in counts.columns:
        preview_cols.append(dx_dsc_col)
    preview_cols.append("RECORD_COUNT")

    print(f"  Top {top_n} DX codes by record count:")
    print(counts[preview_cols].head(top_n).to_string(index=False))
    print()

    return counts


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else INPUT_CSV
    analyze_dx_codes(input_csv=path)
