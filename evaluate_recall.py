"""
Recall evaluation script.

Ground truth CSV (3 columns): CHRT_IMG_FILE_NM, DX_CD, CHRT_PAGE_NO
Predictions CSV (more columns, must contain the same 3 key columns)

For every row in ground truth:
  - If a matching row exists in predictions  -> True Positive (TP)
  - If no matching row exists in predictions -> False Negative (FN)

Recall = TP / (TP + FN)

Outputs:
  1. false_negatives.csv      — all unmatched ground-truth rows
  2. dx_code_miss_ranking.csv — DX codes ranked by miss count (most to least)
"""

import pandas as pd

# ── Configuration ─────────────────────────────────────────────────────────────
GROUND_TRUTH_PATH   = r"path/to/ground_truth.csv"     # 3-column file
PREDICTIONS_PATH    = r"path/to/predictions.csv"      # file with model output
FALSE_NEG_OUT_PATH  = r"false_negatives.csv"          # output: FN rows
DX_RANK_OUT_PATH    = r"dx_code_miss_ranking.csv"     # output: DX miss ranking

MATCH_KEYS = ["CHRT_IMG_FILE_NM", "DX_CD", "CHRT_PAGE_NO"]
# ──────────────────────────────────────────────────────────────────────────────


def evaluate_recall(
    ground_truth_path: str,
    predictions_path: str,
    false_neg_out_path: str,
    dx_rank_out_path: str,
    match_keys: list[str] = MATCH_KEYS,
) -> float:
    gt   = pd.read_csv(ground_truth_path,  dtype=str)
    pred = pd.read_csv(predictions_path,   dtype=str)

    # Normalise: strip whitespace from key columns in both files
    for col in match_keys:
        if col in gt.columns:
            gt[col] = gt[col].str.strip()
        if col in pred.columns:
            pred[col] = pred[col].str.strip()

    missing = [c for c in match_keys if c not in gt.columns or c not in pred.columns]
    if missing:
        raise ValueError(f"Key column(s) missing from one of the files: {missing}")

    # Build a set of tuples from predictions for O(1) lookup
    pred_keys = set(
        zip(*(pred[col] for col in match_keys))
    )

    # Determine match for each ground-truth row
    def is_match(row):
        return tuple(row[col] for col in match_keys) in pred_keys

    gt["_matched"] = gt.apply(is_match, axis=1)

    tp = gt["_matched"].sum()
    fn = (~gt["_matched"]).sum()
    total = tp + fn

    recall = tp / total if total > 0 else 0.0

    print(f"Total ground-truth rows : {total}")
    print(f"True Positives  (TP)    : {tp}")
    print(f"False Negatives (FN)    : {fn}")
    print(f"Recall                  : {recall:.4f}  ({recall*100:.2f}%)")

    # ── False-negative rows ────────────────────────────────────────────────────
    false_negatives = gt[~gt["_matched"]].drop(columns=["_matched"])
    false_negatives.to_csv(false_neg_out_path, index=False)
    print(f"\nFalse-negative rows saved to : {false_neg_out_path}")

    # ── DX code miss ranking (most → least) ───────────────────────────────────
    dx_ranking = (
        false_negatives["DX_CD"]
        .value_counts()
        .reset_index()
    )
    dx_ranking.columns = ["DX_CD", "MISS_COUNT"]
    dx_ranking.insert(0, "RANK", range(1, len(dx_ranking) + 1))

    dx_ranking.to_csv(dx_rank_out_path, index=False)

    print(f"DX code miss ranking saved to: {dx_rank_out_path}")
    print(f"\nTop 10 most-missed DX codes:")
    print(dx_ranking.head(10).to_string(index=False))

    return recall


if __name__ == "__main__":
    evaluate_recall(
        ground_truth_path=GROUND_TRUTH_PATH,
        predictions_path=PREDICTIONS_PATH,
        false_neg_out_path=FALSE_NEG_OUT_PATH,
        dx_rank_out_path=DX_RANK_OUT_PATH,
    )
