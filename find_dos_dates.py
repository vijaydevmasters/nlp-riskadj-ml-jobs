"""
Find Date-of-Service (DOS) dates in an hOCR file.

For each DOS date found, the surrounding text (before and after) is saved to
an output file.  Supports local paths and GCS URIs (gs://bucket/blob).

Configure paths at the top of this file, or pass them on the command line:
    python find_dos_dates.py
    python find_dos_dates.py gs://bucket/blob_hocr.txt output.txt
    python find_dos_dates.py --hocr gs://... --output results.txt --context-words 20
"""

# ── Configure here ────────────────────────────────────────────────────────────
HOCR_FILE    = r""   # local path or gs://bucket/blob  (overridden by CLI arg)
OUTPUT_FILE  = r""   # path for results file           (overridden by CLI arg)

# DOS settings
DOS_PATTERNS_CSV = r""   # blank = auto-locate dos_patterns.csv next to this script
PROJECT_YEAR     = None  # e.g. 2024 → accept dates in [2023, 2025]; None = no filter
CONTEXT_WORDS    = 20    # words of context shown before and after each DOS date
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import os
import re
import sys
import tempfile
from datetime import datetime
from typing import List, Optional, Tuple

from hocr_parser import HOCRParser


# ── Month / date-format constants ─────────────────────────────────────────────
_MONTHS = {'jan', 'feb', 'mar', 'apr', 'may', 'jun',
           'jul', 'aug', 'sep', 'oct', 'nov', 'dec'}

_DATE_FORMATS = ['%m-%d-%Y', '%m-%d-%y', '%b-%d-%Y', '%b-%d-%y']


# ── DOS regex builder ─────────────────────────────────────────────────────────

def _build_dos_regex(patterns_csv: str):
    """
    Build the compiled DOS regex from dos_patterns.csv.
    Requires: pip install regex pandas
    """
    import regex
    import pandas as pd

    df = pd.read_csv(patterns_csv)
    prefixes = df.loc[df['type'] == 'prefix', 'pattern'].tolist()
    infixes  = df.loc[df['type'] == 'infix',  'pattern'].tolist()
    suffixes = df.loc[df['type'] == 'suffix', 'pattern'].tolist()

    def make_alts(pats):
        return '|'.join(pats)

    # Date sub-regex — named groups: mon, day, year
    # Matches numeric (MM/DD/YYYY) and written-month forms.
    # {i<=1:\s} allows 1 inserted whitespace (OCR gap tolerance).
    date_re = (
        r'(?:'
        # numeric  MM / DD / YYYY
        r'(?P<mon>(?<!\d)(?:1\s*[0-2]|0?\s*[1-9]))'
        r'\s*[-\/|I7L]\s*+'
        r'(?P<day>0?\s*[1-9]|[1-3]\s*\d)'
        r'\s*[-\/|I7L]'
        r'|'
        # written month  "Jan 15, 2024"
        r'(?P<mon>\L<months>){i<=1:\s}[a-z]{0,8}?'
        r'\s*+(?P<day>0?\s*[1-9]|[1-3]\s*\d)[a-z]{0,2}?'
        r'(?:[\.,]\s*)?+'
        r'|'
        # written month + day  "Jan 15 2024"
        r'(?P<mon>\L<months>){i<=1:\s}'
        r'\s*+-?+\s*+'
        r'(?P<day>0?\s*[1-9]|[1-3]\s*\d)'
        r'\s*+-?+\s*+'
        r'|'
        # day-first  "15 Jan 2024"
        r'(?P<day>0?\s*[1-9]|[1-3]\s*\d)'
        r'\s*+-?+\s*+'
        r'(?P<mon>\L<months>){i<=1:\s}'
        r'\s*+-?+\s*+'
        r')'
        r'\s*+(?P<year>2\s*+0\s*+[1-4]\s*\d[1-4]\s*\d(?![\d\/\]]))'
    )

    dos_re = (
        r'(?:(?:{prefix})\s*:?+\s*.{{0,50}}(?:(?:{infix})(*SKIP)(*F)))?{date}'
        r'|(?<!(?:around|printed):?)\s*{date}.{{0,25}}(?:(?:{suffix}))'
    ).format(
        date=date_re,
        prefix=make_alts(prefixes),
        infix=make_alts(infixes),
        suffix=make_alts(suffixes),
    )

    return regex.compile(
        dos_re,
        regex.IGNORECASE | regex.DOTALL,
        months=_MONTHS,
    )


# ── hOCR loading ──────────────────────────────────────────────────────────────

def _load_raw_from_gcs(gcs_uri: str) -> str:
    from google.cloud import storage as gcs_storage

    without_scheme = gcs_uri[len("gs://"):]
    bucket_name, _, blob_path = without_scheme.partition("/")
    if not blob_path:
        raise ValueError(f"Cannot parse GCS URI: {gcs_uri}")

    print(f"  Bucket : {bucket_name}")
    print(f"  Blob   : {blob_path}")
    client = gcs_storage.Client()
    blob = client.bucket(bucket_name).blob(blob_path)

    tmp_fd, tmp_path = tempfile.mkstemp(suffix="_hocr.txt")
    os.close(tmp_fd)
    try:
        blob.download_to_filename(tmp_path)
        try:
            with open(tmp_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            with open(tmp_path, 'r', encoding='latin-1') as f:
                return f.read()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def load_hocr_words(filepath: str) -> Tuple[str, int]:
    """
    Parse the hOCR file and return (full_text, total_word_count).
    Supports local path or gs:// URI.
    """
    if filepath.startswith("gs://"):
        raw = _load_raw_from_gcs(filepath)
    else:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            raw = f.read()

    parser = HOCRParser()
    pages = parser.parse_hocr(raw)

    words = []
    for page_num in sorted(pages.keys()):
        for para in pages[page_num].paragraphs:
            words.extend(w.text for w in para.words)

    return ' '.join(words), len(words)


# ── DOS date extraction ───────────────────────────────────────────────────────

def _parse_match(match, project_year: Optional[int]) -> Optional[dict]:
    """
    Extract date info from a DOS regex match.
    Returns a dict or None if the match is not a valid/in-range date.
    """
    caps = match.capturesdict()
    mon_caps  = caps.get('mon', [])
    day_caps  = caps.get('day', [])
    year_caps = caps.get('year', [])

    if not mon_caps or not year_caps:
        return None

    mon_str  = re.sub(r'\s+', '', mon_caps[0]).strip()
    year_str = re.sub(r'\s+', '', year_caps[0]).strip()
    day_str  = re.sub(r'\s+', '', day_caps[0]).strip() if day_caps else ''

    raw = f"{mon_str}-{day_str}-{year_str}" if day_str else f"{mon_str}-{year_str}"
    fmts = _DATE_FORMATS if day_str else ['%b-%Y', '%m-%Y']

    dt_obj = None
    for fmt in fmts:
        try:
            dt_obj = datetime.strptime(raw, fmt)
            break
        except ValueError:
            continue

    if dt_obj is None:
        return None

    if dt_obj > datetime.now():
        return None

    if project_year is not None:
        if not (project_year - 1 <= dt_obj.year <= project_year + 1):
            return None

    normalised = dt_obj.strftime('%m/%d/%Y') if day_str else dt_obj.strftime('%m/%Y')

    # Span of just the date portion (mon/day/year groups), not the context prefix/suffix
    all_spans = []
    for grp in ('mon', 'day', 'year'):
        for sp in match.spans(grp):
            if sp[0] >= 0:
                all_spans.append(sp)

    if not all_spans:
        return None

    return {
        'date':       normalised,
        'raw_match':  match.group().strip(),
        'date_start': min(s[0] for s in all_spans),
        'date_end':   max(s[1] for s in all_spans),
        'dt_obj':     dt_obj,
    }


def find_dos_dates(text: str, dos_regex, project_year: Optional[int]) -> List[dict]:
    """
    Run the DOS regex over text and return a deduplicated list of date dicts,
    each containing: date, raw_match, date_start, date_end, dt_obj.
    """
    raw = []
    for m in dos_regex.finditer(text):
        info = _parse_match(m, project_year)
        if info:
            raw.append(info)

    if not raw:
        return []

    raw.sort(key=lambda d: (d['date_start'], -(d['date_end'] - d['date_start'])))

    deduped = []
    last_end = -1
    for item in raw:
        if item['date_start'] >= last_end:
            deduped.append(item)
            last_end = item['date_end']

    return deduped


# ── Context extraction ────────────────────────────────────────────────────────

def get_context(text: str, start: int, end: int, n_words: int) -> Tuple[str, str]:
    before_words = text[:start].split()
    after_words  = text[end:].split()
    before = ' '.join(before_words[-n_words:]) if before_words else ''
    after  = ' '.join(after_words[:n_words])   if after_words  else ''
    return before, after


# ── Report writing ────────────────────────────────────────────────────────────

def write_report(
    hocr_path: str,
    dates: List[dict],
    text: str,
    context_words: int,
    project_year: Optional[int],
    out_file,
):
    W = 80

    def line(s=''):
        print(s, file=out_file)

    line(f"{'=' * W}")
    line(f"  DOS DATE FINDER — RESULTS")
    line(f"{'=' * W}")
    line(f"  hOCR file    : {hocr_path}")
    line(f"  Run time     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    line(f"  Project year : {project_year if project_year else 'no filter'}")
    line(f"  Context words: {context_words} words before / after each date")
    line(f"  DOS dates found: {len(dates)}")
    line(f"{'=' * W}")

    if not dates:
        line()
        line("  No Date-of-Service dates detected in this document.")
        line()
        return

    for i, info in enumerate(dates, 1):
        before, after = get_context(text, info['date_start'], info['date_end'], context_words)

        line()
        line(f"  [{i:>3}]  {info['date']}  (char pos {info['date_start']}–{info['date_end']})")
        line(f"  {'─' * (W - 2)}")
        line(f"  BEFORE : ...{before}")
        line(f"  AFTER  : {after}...")
        line()

    line(f"{'=' * W}")
    line(f"  END OF REPORT  ({len(dates)} DOS dates)")
    line(f"{'=' * W}")
    line()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description='Find DOS dates in an hOCR file')
    ap.add_argument('hocr_file',   nargs='?', default=None,
                    help='hOCR file path or gs:// URI (overrides HOCR_FILE)')
    ap.add_argument('output_file', nargs='?', default=None,
                    help='Output file path (overrides OUTPUT_FILE)')
    ap.add_argument('--hocr',    default=None, dest='hocr_kw',
                    help='hOCR file path (keyword form)')
    ap.add_argument('--output',  default=None, dest='output_kw',
                    help='Output file path (keyword form)')
    ap.add_argument('--context-words', type=int, default=None,
                    help=f'Words of context around each date (default: {CONTEXT_WORDS})')
    ap.add_argument('--project-year', type=int, default=None,
                    help='Chart project year — dates outside year±1 are excluded')
    args = ap.parse_args()

    # Resolve paths: positional > keyword > module constant > prompt
    hocr_path = (
        args.hocr_file or args.hocr_kw or HOCR_FILE.strip() or
        input("Enter hOCR file path or gs:// URI: ").strip().strip('"').strip("'")
    )
    output_path = (
        args.output_file or args.output_kw or OUTPUT_FILE.strip() or
        input("Enter output file path: ").strip().strip('"').strip("'")
    )
    context_words = args.context_words if args.context_words is not None else CONTEXT_WORDS
    project_year  = args.project_year  if args.project_year  is not None else PROJECT_YEAR

    if not hocr_path:
        print("Error: no hOCR file specified.", file=sys.stderr)
        sys.exit(1)
    if not output_path:
        print("Error: no output file specified.", file=sys.stderr)
        sys.exit(1)
    if not hocr_path.startswith("gs://") and not os.path.isfile(hocr_path):
        print(f"Error: file not found: {hocr_path}", file=sys.stderr)
        sys.exit(1)

    # Locate dos_patterns.csv
    csv_path = DOS_PATTERNS_CSV.strip() or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'dos_patterns.csv'
    )
    if not os.path.isfile(csv_path):
        print(f"Error: dos_patterns.csv not found at: {csv_path}", file=sys.stderr)
        print("  Make sure dos_patterns.csv is in the same directory as this script,",
              file=sys.stderr)
        print("  or set DOS_PATTERNS_CSV at the top of find_dos_dates.py.", file=sys.stderr)
        sys.exit(1)

    # Build DOS regex
    print("Building DOS regex from patterns...")
    try:
        dos_regex = _build_dos_regex(csv_path)
    except ImportError as exc:
        print(f"Error: missing package — {exc}", file=sys.stderr)
        print("  Install with: pip install regex pandas", file=sys.stderr)
        sys.exit(1)

    # Load hOCR
    print(f"Loading hOCR file: {hocr_path}")
    text, word_count = load_hocr_words(hocr_path)
    print(f"  Total words extracted: {word_count:,}")

    # Find DOS dates
    print("Searching for DOS dates...")
    dates = find_dos_dates(text, dos_regex, project_year)
    print(f"  DOS dates found: {len(dates)}")

    # Write report
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        write_report(hocr_path, dates, text, context_words, project_year, f)
        # also echo to console
        write_report(hocr_path, dates, text, context_words, project_year, sys.stdout)

    print(f"\nReport saved to: {output_path}")


if __name__ == '__main__':
    main()
