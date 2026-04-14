"""
fill_missing_keys.py

Step 1: Fill NULL values in CHRT_IMG_FILE_KEY_ID in hix2025ReviewData.csv
        using the lookup from hix2025MissingKeys.csv (matched by CHRT_IMG_FILE_NM).
        Output -> filled_review_data.csv

Step 2: From the filled output, create a second CSV containing rows for only
        the first 500 unique CHRT_IMG_FILE_KEY_ID values.
        Output -> review_data_500_keys.csv

Usage:
    python fill_missing_keys.py \
        --review   path/to/hix2025ReviewData.csv \
        --missing  path/to/hix2025MissingKeys.csv \
        --out1     filled_review_data.csv \
        --out2     review_data_500_keys.csv
"""

import argparse
import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    """Read a CSV, treating the literal string 'NULL' as NaN.
    Column names are normalized: leading/trailing whitespace stripped and
    internal spaces replaced with underscores so both files use the same style.
    """
    df = pd.read_csv(path, dtype=str, na_values=["NULL", "null", "Null", ""])
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    return df


def find_column(df: pd.DataFrame, keywords: list, label: str) -> str:
    """
    Return the first column name (case-insensitive) that contains any of the
    given keywords. Raises a clear error listing all available columns if none found.
    """
    cols_upper = {c.upper(): c for c in df.columns}
    for kw in keywords:
        for upper_col, original_col in cols_upper.items():
            if kw.upper() in upper_col:
                return original_col
    raise KeyError(
        f"Could not find a '{label}' column. "
        f"Available columns: {list(df.columns)}"
    )


def build_key_lookup(missing_df: pd.DataFrame) -> dict:
    """
    Build a dict {CHRT_IMG_FILE_NM -> CHRT_IMG_FILE_KEY_ID} from the
    MissingKeys file, auto-detecting column names by keyword matching.
    """
    print(f"  MissingKeys columns : {list(missing_df.columns)}")

    key_col = find_column(missing_df, ["KEY_ID", "KEYID", "FILE_KEY", "META_ID", "CHART_META", "INTL_CHART"], "CHRT_IMG_FILE_KEY_ID")
    nm_col  = find_column(missing_df, ["FILE_NM", "FILE_NAME", "FILENAME", "IMG_FILE_NM", "NM"], "CHRT_IMG_FILE_NM")

    print(f"  Using key column    : {key_col}")
    print(f"  Using name column   : {nm_col}")

    valid = missing_df.dropna(subset=[key_col, nm_col])
    return dict(zip(valid[nm_col], valid[key_col]))


def fill_missing_keys(review_df: pd.DataFrame, lookup: dict) -> pd.DataFrame:
    """Fill NaN values in CHRT_IMG_FILE_KEY_ID using CHRT_IMG_FILE_NM lookup."""
    df = review_df.copy()
    null_mask = df["CHRT_IMG_FILE_KEY_ID"].isna()
    filled = df.loc[null_mask, "CHRT_IMG_FILE_NM"].map(lookup)
    df.loc[null_mask, "CHRT_IMG_FILE_KEY_ID"] = filled

    total_nulls = null_mask.sum()
    resolved = filled.notna().sum()
    still_null = total_nulls - resolved
    print(f"  Rows with NULL CHRT_IMG_FILE_KEY_ID : {total_nulls}")
    print(f"  Successfully filled                 : {resolved}")
    print(f"  Still NULL after fill               : {still_null}")
    return df


def subset_500_keys(filled_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return all rows whose CHRT_IMG_FILE_KEY_ID belongs to the first 500
    unique (non-null) key values encountered in the filled DataFrame.
    """
    unique_keys = (
        filled_df["CHRT_IMG_FILE_KEY_ID"]
        .dropna()
        .unique()
        .tolist()
    )
    top_500 = unique_keys[:500]
    subset = filled_df[filled_df["CHRT_IMG_FILE_KEY_ID"].isin(top_500)]
    print(f"  Unique keys available               : {len(unique_keys)}")
    print(f"  Keys selected for subset            : {len(top_500)}")
    print(f"  Rows in 500-key subset              : {len(subset)}")
    return subset


def main():
    parser = argparse.ArgumentParser(description="Fill missing chart image key IDs.")
    parser.add_argument(
        "--review",
        default="./nurses_hix_review_table/hix2025ReviewData.csv",
        help="Path to hix2025ReviewData.csv",
    )
    parser.add_argument(
        "--missing",
        default="./nurses_hix_review_table/hix2025Missingkeys.csv",
        help="Path to hix2025MissingKeys.csv",
    )
    parser.add_argument(
        "--out1",
        default="./nurses_hix_review_table/filled_review_data.csv",
        help="Output path for the fully filled CSV",
    )
    parser.add_argument(
        "--out2",
        default="./nurses_hix_review_table/review_data_500_keys.csv",
        help="Output path for the 500-key subset CSV",
    )
    args = parser.parse_args()

    # --- Step 1: Load inputs ---
    print(f"\nLoading review data   : {args.review}")
    review_df = load_csv(args.review)
    print(f"  Rows loaded         : {len(review_df)}")
    print(f"  ReviewData columns  : {list(review_df.columns)}")

    print(f"\nLoading missing keys  : {args.missing}")
    missing_df = load_csv(args.missing)
    print(f"  Rows loaded         : {len(missing_df)}")

    # --- Step 2: Build lookup and fill NULLs ---
    print("\nBuilding lookup and filling NULLs...")
    lookup = build_key_lookup(missing_df)
    print(f"  Lookup entries built: {len(lookup)}")
    filled_df = fill_missing_keys(review_df, lookup)

    # --- Step 3: Save fully filled output ---
    filled_df.to_csv(args.out1, index=False)
    print(f"\nFilled CSV saved to   : {args.out1}")

    # --- Step 4: Create 500-key subset ---
    print("\nCreating 500-key subset...")
    subset_df = subset_500_keys(filled_df)
    subset_df.to_csv(args.out2, index=False)
    print(f"500-key CSV saved to  : {args.out2}")
    print("\nDone.")


if __name__ == "__main__":
    main()
