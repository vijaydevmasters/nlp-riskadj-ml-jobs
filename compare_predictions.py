"""
Side-by-side comparison of I2E vs AI Pipeline predictions against ground truth.

Inputs
------
  GROUND_TRUTH_PATH : 3-column CSV  — CHRT_IMG_FILE_NM, DX_CD, CHRT_PAGE_NO
  I2E_PATH          : I2E CSV       — CHRT_IMG_FILE_NM, DX_CD, DX_DSC, CHRT_PAGE_NO, EVIDENCE_TXT
  AI_PATH           : AI pipeline CSV — CHRT_IMG_FILE_NM, DX_CD, DX_DSC, CHRT_PAGE_NO

Output
------
  comparison.xlsx — One row per ground-truth entry.

  Columns:
    CHRT_IMG_FILE_NM | DX_CD | CHRT_PAGE_NO
    | I2E_PREDICTED | I2E_DX_DSC | I2E_EVIDENCE_TXT
    | AI_PREDICTED  | AI_DX_DSC

  Color coding (I2E_PREDICTED / AI_PREDICTED cells):
    Green — "Yes"  (system correctly predicted this ground-truth entry)
    Red   — "No"   (system missed this ground-truth entry)

  Chart separation:
    Rows belonging to the same CHRT_IMG_FILE_NM share a background band.
    The band alternates between white and light blue across charts.
"""

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── Configuration ──────────────────────────────────────────────────────────────
GROUND_TRUTH_PATH = r"path/to/ground_truth.csv"
I2E_PATH          = r"path/to/i2e_predictions.csv"
AI_PATH           = r"path/to/ai_predictions.csv"
OUTPUT_PATH       = r"comparison.xlsx"

MATCH_KEYS = ["CHRT_IMG_FILE_NM", "DX_CD", "CHRT_PAGE_NO"]
# ───────────────────────────────────────────────────────────────────────────────

# Prediction cells
GREEN_FILL = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
RED_FILL   = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
GREEN_FONT = Font(bold=True, color="375623")
RED_FONT   = Font(bold=True, color="9C0006")

# Alternating chart band fills (applied to non-prediction columns)
BAND_A = PatternFill(start_color="EDEDED", end_color="EDEDED", fill_type="solid")  # light gray
BAND_B = PatternFill(start_color="DCE6F1", end_color="DCE6F1", fill_type="solid")  # light blue

HEADER_FILL = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")

THIN  = Side(style="thin")
THICK = Side(style="medium")

def _thin_border():
    return Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

def _thick_bottom_border():
    """Used on the last row of each chart group."""
    return Border(left=THIN, right=THIN, top=THIN, bottom=THICK)


def _normalise(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def build_comparison(
    ground_truth_path: str,
    i2e_path: str,
    ai_path: str,
    output_path: str,
    match_keys: list[str] = MATCH_KEYS,
) -> None:
    gt  = _normalise(pd.read_csv(ground_truth_path, dtype=str), match_keys)
    i2e = _normalise(pd.read_csv(i2e_path,          dtype=str), match_keys)
    ai  = _normalise(pd.read_csv(ai_path,            dtype=str), match_keys)

    # ── Lookup dicts: key → extra columns ─────────────────────────────────────
    i2e_lookup: dict[tuple, dict] = {}
    for _, row in i2e.iterrows():
        key = tuple(row[c] for c in match_keys)
        if key not in i2e_lookup:
            i2e_lookup[key] = {
                "I2E_DX_DSC":       str(row.get("DX_DSC",       "") or ""),
                "I2E_EVIDENCE_TXT": str(row.get("EVIDENCE_TXT", "") or ""),
            }

    ai_lookup: dict[tuple, dict] = {}
    for _, row in ai.iterrows():
        key = tuple(row[c] for c in match_keys)
        if key not in ai_lookup:
            ai_lookup[key] = {
                "AI_DX_DSC":       str(row.get("DX_DSC",       "") or ""),
                "AI_EVIDENCE_TXT": str(row.get("EVIDENCE_TXT", "") or ""),
            }

    # ── Build output rows — ground truth drives iteration ─────────────────────
    gt_sorted = gt.sort_values(["CHRT_IMG_FILE_NM", "DX_CD", "CHRT_PAGE_NO"]).reset_index(drop=True)

    rows = []
    for _, gt_row in gt_sorted.iterrows():
        key = tuple(gt_row[c] for c in match_keys)
        file_nm, dx_cd, page_no = key
        i2e_hit = key in i2e_lookup
        ai_hit  = key in ai_lookup

        rows.append({
            "CHRT_IMG_FILE_NM":  file_nm,
            "DX_CD":             dx_cd,
            "CHRT_PAGE_NO":      page_no,
            "I2E_PREDICTED":     "Yes" if i2e_hit else "No",
            "I2E_DX_DSC":        i2e_lookup.get(key, {}).get("I2E_DX_DSC",       ""),
            "I2E_EVIDENCE_TXT":  i2e_lookup.get(key, {}).get("I2E_EVIDENCE_TXT", ""),
            "AI_PREDICTED":      "Yes" if ai_hit  else "No",
            "AI_DX_DSC":         ai_lookup.get(key, {}).get("AI_DX_DSC",       ""),
            "AI_EVIDENCE_TXT":   ai_lookup.get(key, {}).get("AI_EVIDENCE_TXT", ""),
            # flags for summary
            "i2e_hit": i2e_hit,
            "ai_hit":  ai_hit,
        })

    df_out = pd.DataFrame(rows)

    # ── Excel workbook ─────────────────────────────────────────────────────────
    wb = Workbook()
    ws = wb.active
    ws.title = "Comparison"

    display_cols = [
        "CHRT_IMG_FILE_NM", "DX_CD", "CHRT_PAGE_NO",
        "I2E_PREDICTED", "I2E_DX_DSC", "I2E_EVIDENCE_TXT",
        "AI_PREDICTED",  "AI_DX_DSC",  "AI_EVIDENCE_TXT",
    ]

    col_widths = {
        "CHRT_IMG_FILE_NM":  55,
        "DX_CD":             12,
        "CHRT_PAGE_NO":      14,
        "I2E_PREDICTED":     15,
        "I2E_DX_DSC":        35,
        "I2E_EVIDENCE_TXT":  55,
        "AI_PREDICTED":      15,
        "AI_DX_DSC":         35,
        "AI_EVIDENCE_TXT":   55,
    }

    # Header
    for col_idx, col_name in enumerate(display_cols, start=1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.fill      = HEADER_FILL
        cell.font      = Font(bold=True, color="FFFFFF", size=10)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border    = _thin_border()
    ws.row_dimensions[1].height = 30

    I2E_PRED_COL = display_cols.index("I2E_PREDICTED") + 1
    AI_PRED_COL  = display_cols.index("AI_PREDICTED")  + 1

    # Pre-compute per-row metadata: band and last-in-group flag
    chart_names   = df_out["CHRT_IMG_FILE_NM"].tolist()
    n             = len(chart_names)
    band_toggle   = 0
    current_chart = None
    row_bands     = []
    is_last       = []

    for i, name in enumerate(chart_names):
        if name != current_chart:
            if current_chart is not None:
                is_last[-1] = True          # mark previous chart's last row
            current_chart = name
            band_toggle   = 1 - band_toggle
        row_bands.append(band_toggle)
        is_last.append(False)

    if is_last:
        is_last[-1] = True                  # last row of the whole sheet

    # Data rows
    for i, (_, row_dict) in enumerate(df_out.iterrows()):
        xl_row   = i + 2
        band     = row_bands[i]
        bg_fill  = BAND_B if band else BAND_A
        border   = _thick_bottom_border() if is_last[i] else _thin_border()

        for col_idx, col_name in enumerate(display_cols, start=1):
            value = row_dict.get(col_name, "")
            cell  = ws.cell(row=xl_row, column=col_idx, value=value)
            cell.fill      = bg_fill
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            cell.border    = border

        # I2E_PREDICTED colouring — always green for Yes, red for No
        i2e_cell = ws.cell(row=xl_row, column=I2E_PRED_COL)
        if row_dict["I2E_PREDICTED"] == "Yes":
            i2e_cell.fill = GREEN_FILL
            i2e_cell.font = GREEN_FONT
        else:
            i2e_cell.fill = RED_FILL
            i2e_cell.font = RED_FONT

        # AI_PREDICTED colouring — always green for Yes, red for No
        ai_cell = ws.cell(row=xl_row, column=AI_PRED_COL)
        if row_dict["AI_PREDICTED"] == "Yes":
            ai_cell.fill = GREEN_FILL
            ai_cell.font = GREEN_FONT
        else:
            ai_cell.fill = RED_FILL
            ai_cell.font = RED_FONT

    # Column widths & freeze
    for col_idx, col_name in enumerate(display_cols, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(col_name, 20)
    ws.freeze_panes = "A2"

    # ── Summary sheet ──────────────────────────────────────────────────────────
    ws_sum = wb.create_sheet(title="Summary")
    gt_total = len(df_out)
    i2e_tp   = int(df_out["i2e_hit"].sum())
    ai_tp    = int(df_out["ai_hit"].sum())
    i2e_fn   = gt_total - i2e_tp
    ai_fn    = gt_total - ai_tp

    summary_data = [
        ["Metric",                 "I2E",                                        "AI Pipeline"],
        ["Ground-truth rows",      gt_total,                                     gt_total],
        ["Correctly predicted (TP)", i2e_tp,                                     ai_tp],
        ["Missed (FN)",            i2e_fn,                                       ai_fn],
        ["Recall (TP / GT)",
            round(i2e_tp / gt_total, 4) if gt_total else 0,
            round(ai_tp  / gt_total, 4) if gt_total else 0],
    ]

    for r_idx, row_data in enumerate(summary_data, start=1):
        for c_idx, val in enumerate(row_data, start=1):
            cell = ws_sum.cell(row=r_idx, column=c_idx, value=val)
            cell.border    = _thin_border()
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if r_idx == 1:
                cell.fill = HEADER_FILL
                cell.font = Font(bold=True, color="FFFFFF")
            elif r_idx % 2 == 0:
                cell.fill = PatternFill(start_color="EEF2FF", end_color="EEF2FF", fill_type="solid")

    for col_idx in range(1, 4):
        ws_sum.column_dimensions[get_column_letter(col_idx)].width = 32
    ws_sum.row_dimensions[1].height = 25

    wb.save(output_path)

    print(f"Comparison saved to : {output_path}")
    print(f"\n{'Metric':<32} {'I2E':>12} {'AI Pipeline':>12}")
    print("-" * 58)
    for row_data in summary_data[1:]:
        print(f"{str(row_data[0]):<32} {str(row_data[1]):>12} {str(row_data[2]):>12}")


if __name__ == "__main__":
    build_comparison(
        ground_truth_path=GROUND_TRUTH_PATH,
        i2e_path=I2E_PATH,
        ai_path=AI_PATH,
        output_path=OUTPUT_PATH,
    )
