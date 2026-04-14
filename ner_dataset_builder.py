"""
NER Dataset Builder
===================

Converts evidence_data_ner_cleaned.csv  +  hOCR files  →  BIO-tagged JSON
files that ner_trainer.py (BioClinical-ModernBERT) can consume directly.

PIPELINE
--------
  1. Load cleaned evidence CSV (output of llm_evidence_cleaner.py)
  2. For each chart, download its hOCR from GCS (or local cache)
  3. Parse hOCR into pages → paragraphs → words
  4. Fuzzy-match CLEAN_EVIDENCE_TXT against each paragraph
  5. Tag matched words with B-EVIDENCE / I-EVIDENCE (BIO scheme)
  6. Unmatched paragraphs become negative (all-O) examples
  7. Split train / val / test and write three JSON files

OUTPUT FORMAT (per example in the JSON array)
---------------------------------------------
  {
    "chart_id":        "ff68e62b4ae3dd55540f117...",
    "page_number":     3,
    "para_id":         "page_3_para_7",
    "tokens":          ["Atrial", "Fibrillation", "confirmed"],
    "bio_labels":      ["B-EVIDENCE", "I-EVIDENCE", "I-EVIDENCE"],
    "input_text":      "Atrial Fibrillation confirmed Past Medical ...",
    "has_evidence":    true,
    "evidence_text":   "Atrial Fibrillation confirmed",
    "dx_code":         "I4891",
    "dx_description":  "Unspecified atrial fibrillation"
  }

USAGE
-----
  # Minimal (no GCS, only evidence that matches existing hOCR cache):
  python ner_dataset_builder.py --no-hocr

  # Full run with GCS hOCR loading:
  python ner_dataset_builder.py \\
      --cleaned-csv ./data/evidence_data_ner_cleaned.csv \\
      --output-dir  ./data/ner_dataset \\
      --max-charts  500

  # Then train:
  python ner_trainer.py \\
      --train-file ./data/ner_dataset/train.json \\
      --val-file   ./data/ner_dataset/val.json   \\
      --test-file  ./data/ner_dataset/test.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd
from rapidfuzz import fuzz

from config import CONFIG
from hocr_parser import HOCRParser, PageStructure, Paragraph

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(log_file: Optional[str] = None) -> None:
    handlers: list = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=handlers,
    )
    for lib in ("google", "google.auth", "google.api_core",
                "google.cloud", "httpx", "urllib3"):
        logging.getLogger(lib).setLevel(logging.ERROR)


logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CleanedEvidence:
    """One record from evidence_data_ner_cleaned.csv"""
    chart_id: str
    page_no: int
    coordinate_val: str
    evidence_txt: str       # original (noisy)
    clean_evidence_txt: str # LLM-cleaned diagnosis span
    dx_cd: str
    dx_dsc: str
    evidence_id: str = ""

    def __post_init__(self):
        if not self.evidence_id:
            key = f"{self.chart_id}_{self.page_no}_{self.clean_evidence_txt}"
            self.evidence_id = hashlib.md5(key.encode()).hexdigest()[:16]


@dataclass
class BIOExample:
    """One BIO-tagged training example"""
    chart_id: str
    page_number: int
    para_id: str
    tokens: List[str]
    bio_labels: List[str]
    input_text: str
    has_evidence: bool
    evidence_text: Optional[str] = None
    dx_code: Optional[str] = None
    dx_description: Optional[str] = None
    evidence_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "chart_id": self.chart_id,
            "page_number": self.page_number,
            "para_id": self.para_id,
            "tokens": self.tokens,
            "bio_labels": self.bio_labels,
            "input_text": self.input_text,
            "has_evidence": self.has_evidence,
            "evidence_text": self.evidence_text,
            "dx_code": self.dx_code,
            "dx_description": self.dx_description,
            "evidence_id": self.evidence_id,
        }


@dataclass
class DatasetStats:
    total_charts: int = 0
    charts_with_hocr: int = 0
    total_examples: int = 0
    positive_examples: int = 0
    negative_examples: int = 0
    matched_evidences: int = 0
    unmatched_evidences: int = 0
    train_count: int = 0
    val_count: int = 0
    test_count: int = 0
    elapsed_seconds: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Evidence CSV Loader
# ─────────────────────────────────────────────────────────────────────────────

class CleanedEvidenceLoader:
    """Loads the LLM-cleaned evidence CSV and groups by chart."""

    def __init__(self, cleaned_csv: str):
        self.cleaned_csv = cleaned_csv
        self.by_chart: Dict[str, List[CleanedEvidence]] = defaultdict(list)

    def load(self) -> Dict[str, List[CleanedEvidence]]:
        if not os.path.exists(self.cleaned_csv):
            raise FileNotFoundError(f"Cleaned CSV not found: {self.cleaned_csv}")

        df = pd.read_csv(self.cleaned_csv)
        logger.info(f"✅ Loaded {len(df):,} rows from {self.cleaned_csv}")

        # Determine which text column to use as the clean span
        if "CLEAN_EVIDENCE_TXT" in df.columns:
            clean_col = "CLEAN_EVIDENCE_TXT"
            logger.info("   Using CLEAN_EVIDENCE_TXT (LLM-cleaned) as evidence span")
        else:
            # Fall back to original EVIDENCE_TXT if cleaner hasn't run yet
            clean_col = "EVIDENCE_TXT"
            logger.warning("   CLEAN_EVIDENCE_TXT not found — using raw EVIDENCE_TXT")

        required = ["CHRT_IMG_FILE_KEY_ID", "CHRT_PAGE_NO", "EVIDENCE_TXT", "DX_CD", "DX_DSC"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        if "COORDINATE_VAL" not in df.columns:
            df["COORDINATE_VAL"] = ""

        skipped = 0
        for _, row in df.iterrows():
            try:
                chart_id = str(row["CHRT_IMG_FILE_KEY_ID"]).strip()
                page_no  = int(row["CHRT_PAGE_NO"])
                ev = CleanedEvidence(
                    chart_id=chart_id,
                    page_no=page_no,
                    coordinate_val=str(row.get("COORDINATE_VAL", "")).strip(),
                    evidence_txt=str(row["EVIDENCE_TXT"]).strip(),
                    clean_evidence_txt=str(row[clean_col]).strip(),
                    dx_cd=str(row["DX_CD"]).strip(),
                    dx_dsc=str(row["DX_DSC"]).strip(),
                )
                if ev.clean_evidence_txt and ev.chart_id and page_no > 0:
                    self.by_chart[chart_id].append(ev)
                else:
                    skipped += 1
            except Exception as exc:
                logger.debug(f"Skipped row: {exc}")
                skipped += 1

        logger.info(
            f"   Charts: {len(self.by_chart):,} | "
            f"Evidence records: {sum(len(v) for v in self.by_chart.values()):,} | "
            f"Skipped: {skipped:,}"
        )
        return self.by_chart


# ─────────────────────────────────────────────────────────────────────────────
# hOCR Provider (wraps GCS loader + local cache)
# ─────────────────────────────────────────────────────────────────────────────

class HOCRProvider:
    """
    Provides parsed hOCR PageStructures for a chart.
    Supports GCS download or local directory of pre-downloaded _hocr.txt files.
    """

    def __init__(self, use_hocr: bool = True, local_hocr_dir: Optional[str] = None):
        self.use_hocr = use_hocr
        self.local_hocr_dir = local_hocr_dir
        self._parser = HOCRParser()
        self._gcs_loader = None
        self._cache: Dict[str, Dict[int, PageStructure]] = {}

        if use_hocr:
            if local_hocr_dir and os.path.isdir(local_hocr_dir):
                logger.info(f"✅ hOCR provider: local directory ({local_hocr_dir})")
            else:
                try:
                    from gcs_loader import GCSHOCRLoader
                    self._gcs_loader = GCSHOCRLoader(CONFIG.GCS_BUCKET_NAME)
                    logger.info("✅ hOCR provider: GCS")
                except Exception as exc:
                    logger.warning(f"⚠️  GCS unavailable — running without hOCR: {exc}")
                    self.use_hocr = False

    def get_pages(self, chart_id: str) -> Dict[int, PageStructure]:
        """Return {page_no: PageStructure} for a chart (empty if unavailable)."""
        if not self.use_hocr:
            return {}

        if chart_id in self._cache:
            return self._cache[chart_id]

        content = self._load_content(chart_id)
        if not content:
            self._cache[chart_id] = {}
            return {}

        try:
            pages = self._parser.parse_hocr(content)
            self._cache[chart_id] = pages
            return pages
        except Exception as exc:
            logger.debug(f"hOCR parse error for {chart_id}: {exc}")
            self._cache[chart_id] = {}
            return {}

    def _load_content(self, chart_id: str) -> Optional[str]:
        # Try local directory first
        if self.local_hocr_dir:
            local_path = os.path.join(self.local_hocr_dir, f"{chart_id}_hocr.txt")
            if os.path.exists(local_path):
                try:
                    with open(local_path, "r", encoding="utf-8", errors="replace") as f:
                        return f.read()
                except Exception:
                    pass

        # Try GCS
        if self._gcs_loader:
            try:
                return self._gcs_loader.get_hocr_content(chart_id)
            except Exception as exc:
                logger.debug(f"GCS download failed for {chart_id}: {exc}")

        return None


# ─────────────────────────────────────────────────────────────────────────────
# BIO Tagger  (uses CLEAN_EVIDENCE_TXT for matching)
# ─────────────────────────────────────────────────────────────────────────────

class NERBIOTagger:
    """
    Matches LLM-cleaned evidence spans against hOCR paragraphs and
    produces BIO-tagged training examples.

    Matching strategy:
      1. Sliding-window fuzzy match (fuzz.ratio) to find the best span
         of paragraph text whose length ≈ len(evidence).
      2. Map the matched character span → word-level BIO tags.
    """

    def __init__(
        self,
        fuzzy_threshold: float = 0.82,
        case_sensitive: bool = False,
        min_evidence_chars: int = 5,
        min_para_tokens: int = 3,
    ):
        self.fuzzy_threshold = fuzzy_threshold
        self.case_sensitive = case_sensitive
        self.min_evidence_chars = min_evidence_chars
        self.min_para_tokens = min_para_tokens

    # ------------------------------------------------------------------
    def tag_chart(
        self,
        chart_id: str,
        evidences: List[CleanedEvidence],
        pages: Dict[int, PageStructure],
    ) -> Tuple[List[BIOExample], int, int]:
        """
        Process all evidence items for one chart.

        Returns:
            (examples, matched_count, unmatched_count)
        """
        examples: List[BIOExample] = []
        matched = 0
        unmatched = 0

        # Group evidences by page
        ev_by_page: Dict[int, List[CleanedEvidence]] = defaultdict(list)
        for ev in evidences:
            ev_by_page[ev.page_no].append(ev)

        matched_para_ids: set = set()

        for page_no, page_evidences in ev_by_page.items():
            page_struct = pages.get(page_no)
            if page_struct is None:
                # No hOCR for this page — create synthetic examples from text only
                for ev in page_evidences:
                    ex = self._synthetic_example(ev)
                    if ex:
                        examples.append(ex)
                        matched += 1
                    else:
                        unmatched += 1
                continue

            for ev in page_evidences:
                ev_matched = False
                for para in page_struct.paragraphs:
                    if len(para.words) < self.min_para_tokens:
                        continue

                    found, char_start, char_end = self._find_span(
                        ev.clean_evidence_txt, para.text
                    )
                    if found:
                        tokens = [w.text for w in para.words]
                        bio_labels = self._char_span_to_bio(
                            tokens, para.text, char_start, char_end
                        )
                        examples.append(BIOExample(
                            chart_id=chart_id,
                            page_number=page_no,
                            para_id=para.para_id,
                            tokens=tokens,
                            bio_labels=bio_labels,
                            input_text=para.text,
                            has_evidence=True,
                            evidence_text=ev.clean_evidence_txt,
                            dx_code=ev.dx_cd,
                            dx_description=ev.dx_dsc,
                            evidence_id=ev.evidence_id,
                        ))
                        matched_para_ids.add(para.para_id)
                        ev_matched = True

                if ev_matched:
                    matched += 1
                else:
                    unmatched += 1
                    # Fallback: synthetic positive from evidence text alone
                    ex = self._synthetic_example(ev)
                    if ex:
                        examples.append(ex)

            # Negative examples: unmatched paragraphs on this page
            for para in page_struct.paragraphs:
                if para.para_id not in matched_para_ids:
                    tokens = [w.text for w in para.words]
                    if len(tokens) >= self.min_para_tokens:
                        examples.append(BIOExample(
                            chart_id=chart_id,
                            page_number=page_no,
                            para_id=para.para_id,
                            tokens=tokens,
                            bio_labels=["O"] * len(tokens),
                            input_text=para.text,
                            has_evidence=False,
                        ))

        return examples, matched, unmatched

    # ------------------------------------------------------------------
    def _find_span(
        self, evidence: str, paragraph: str
    ) -> Tuple[bool, int, int]:
        """
        Sliding-window fuzzy match: find the best window in `paragraph`
        whose length equals len(evidence) with score ≥ threshold.

        Returns (found, char_start, char_end).
        """
        if len(evidence) < self.min_evidence_chars:
            return False, -1, -1

        ev_cmp = evidence.lower() if not self.case_sensitive else evidence
        par_cmp = paragraph.lower() if not self.case_sensitive else paragraph
        ev_len = len(ev_cmp)
        par_len = len(par_cmp)

        if ev_len > par_len:
            return False, -1, -1

        best_score = 0.0
        best_pos = -1

        for i in range(par_len - ev_len + 1):
            window = par_cmp[i : i + ev_len]
            score = fuzz.ratio(ev_cmp, window) / 100.0
            if score > best_score:
                best_score = score
                best_pos = i
            if score >= self.fuzzy_threshold:
                return True, i, i + ev_len

        if best_score >= self.fuzzy_threshold:
            return True, best_pos, best_pos + ev_len

        return False, -1, -1

    # ------------------------------------------------------------------
    def _char_span_to_bio(
        self,
        tokens: List[str],
        paragraph_text: str,
        char_start: int,
        char_end: int,
    ) -> List[str]:
        """Map a character-level span to word-level BIO labels."""
        bio = ["O"] * len(tokens)
        cur = 0
        first_tagged = True

        para_lower = paragraph_text.lower() if not self.case_sensitive else paragraph_text

        for i, token in enumerate(tokens):
            tok_lower = token.lower() if not self.case_sensitive else token
            pos = para_lower.find(tok_lower, cur)
            if pos == -1:
                continue
            tok_end = pos + len(token)

            # Overlap check
            if pos < char_end and tok_end > char_start:
                bio[i] = "B-EVIDENCE" if first_tagged else "I-EVIDENCE"
                first_tagged = False

            cur = tok_end

        return bio

    # ------------------------------------------------------------------
    @staticmethod
    def _synthetic_example(ev: CleanedEvidence) -> Optional[BIOExample]:
        """
        When no hOCR paragraph is available, create a synthetic positive
        example directly from the cleaned evidence text.
        """
        tokens = ev.clean_evidence_txt.split()
        if not tokens:
            return None
        bio_labels = ["B-EVIDENCE"] + ["I-EVIDENCE"] * (len(tokens) - 1)
        return BIOExample(
            chart_id=ev.chart_id,
            page_number=ev.page_no,
            para_id=f"synthetic_{ev.evidence_id}",
            tokens=tokens,
            bio_labels=bio_labels,
            input_text=ev.clean_evidence_txt,
            has_evidence=True,
            evidence_text=ev.clean_evidence_txt,
            dx_code=ev.dx_cd,
            dx_description=ev.dx_dsc,
            evidence_id=ev.evidence_id,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Dataset splitter & writer
# ─────────────────────────────────────────────────────────────────────────────

class DatasetSplitter:
    """Splits examples into train / val / test by chart ID to avoid leakage."""

    def __init__(
        self,
        train_ratio: float = CONFIG.TRAIN_RATIO,
        val_ratio: float = CONFIG.VAL_RATIO,
        seed: int = 42,
    ):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed

    def split(
        self, examples_by_chart: Dict[str, List[BIOExample]]
    ) -> Tuple[List[BIOExample], List[BIOExample], List[BIOExample]]:
        """Return (train_examples, val_examples, test_examples)."""
        chart_ids = list(examples_by_chart.keys())
        random.seed(self.seed)
        random.shuffle(chart_ids)

        n = len(chart_ids)
        n_train = int(n * self.train_ratio)
        n_val   = int(n * self.val_ratio)

        train_ids = set(chart_ids[:n_train])
        val_ids   = set(chart_ids[n_train : n_train + n_val])
        test_ids  = set(chart_ids[n_train + n_val :])

        train = [ex for cid in train_ids for ex in examples_by_chart[cid]]
        val   = [ex for cid in val_ids   for ex in examples_by_chart[cid]]
        test  = [ex for cid in test_ids  for ex in examples_by_chart[cid]]

        # Shuffle within each split
        random.shuffle(train)
        random.shuffle(val)
        random.shuffle(test)

        return train, val, test


def write_json_dataset(examples: List[BIOExample], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([ex.to_dict() for ex in examples], f, ensure_ascii=False, indent=2)
    logger.info(f"   Wrote {len(examples):>6,} examples → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

class NERDatasetBuilder:
    """
    Orchestrates the full build:
      cleaned CSV → BIO examples (per chart) → train/val/test JSON files
    """

    def __init__(
        self,
        cleaned_csv: str,
        output_dir: str,
        use_hocr: bool = True,
        local_hocr_dir: Optional[str] = None,
        max_charts: Optional[int] = None,
        fuzzy_threshold: float = 0.82,
        train_ratio: float = CONFIG.TRAIN_RATIO,
        val_ratio: float = CONFIG.VAL_RATIO,
        seed: int = 42,
    ):
        self.cleaned_csv = cleaned_csv
        self.output_dir = output_dir
        self.use_hocr = use_hocr
        self.local_hocr_dir = local_hocr_dir
        self.max_charts = max_charts
        self.fuzzy_threshold = fuzzy_threshold
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed

    def build(self) -> DatasetStats:
        start = time.time()
        stats = DatasetStats()

        logger.info("=" * 70)
        logger.info("🏗️  NER Dataset Builder")
        logger.info(f"   Cleaned CSV  : {self.cleaned_csv}")
        logger.info(f"   Output dir   : {self.output_dir}")
        logger.info(f"   hOCR         : {self.use_hocr}")
        logger.info(f"   Fuzzy thresh : {self.fuzzy_threshold}")
        logger.info("=" * 70)

        # 1. Load cleaned evidence
        ev_loader = CleanedEvidenceLoader(self.cleaned_csv)
        by_chart = ev_loader.load()

        chart_ids = list(by_chart.keys())
        if self.max_charts:
            chart_ids = chart_ids[: self.max_charts]
            logger.info(f"🔢 Limited to {self.max_charts} charts (--max-charts)")

        stats.total_charts = len(chart_ids)

        # 2. hOCR provider
        hocr_provider = HOCRProvider(
            use_hocr=self.use_hocr,
            local_hocr_dir=self.local_hocr_dir,
        )

        # 3. BIO tagger
        tagger = NERBIOTagger(fuzzy_threshold=self.fuzzy_threshold)

        # 4. Process each chart
        examples_by_chart: Dict[str, List[BIOExample]] = {}

        for i, chart_id in enumerate(chart_ids, 1):
            evidences = by_chart[chart_id]
            pages = hocr_provider.get_pages(chart_id)

            if pages:
                stats.charts_with_hocr += 1

            chart_examples, matched, unmatched = tagger.tag_chart(
                chart_id, evidences, pages
            )

            if chart_examples:
                examples_by_chart[chart_id] = chart_examples
                stats.total_examples += len(chart_examples)
                stats.positive_examples += sum(1 for ex in chart_examples if ex.has_evidence)
                stats.negative_examples += sum(1 for ex in chart_examples if not ex.has_evidence)
                stats.matched_evidences += matched
                stats.unmatched_evidences += unmatched

            if i % 50 == 0 or i == len(chart_ids):
                pos_rate = stats.positive_examples / max(1, stats.total_examples)
                logger.info(
                    f"  [{i:>4}/{len(chart_ids)}] "
                    f"total={stats.total_examples:,} "
                    f"pos={stats.positive_examples:,} ({pos_rate:.1%}) "
                    f"matched={stats.matched_evidences:,} "
                    f"unmatched={stats.unmatched_evidences:,}"
                )

        # 5. Split
        splitter = DatasetSplitter(
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            seed=self.seed,
        )
        train_ex, val_ex, test_ex = splitter.split(examples_by_chart)
        stats.train_count = len(train_ex)
        stats.val_count   = len(val_ex)
        stats.test_count  = len(test_ex)

        # 6. Write JSON files
        os.makedirs(self.output_dir, exist_ok=True)
        logger.info("")
        logger.info("💾 Writing dataset splits:")
        write_json_dataset(train_ex, os.path.join(self.output_dir, "train.json"))
        write_json_dataset(val_ex,   os.path.join(self.output_dir, "val.json"))
        write_json_dataset(test_ex,  os.path.join(self.output_dir, "test.json"))

        # 7. Write metadata
        meta = {
            "source_csv": self.cleaned_csv,
            "total_charts": stats.total_charts,
            "charts_with_hocr": stats.charts_with_hocr,
            "total_examples": stats.total_examples,
            "positive_examples": stats.positive_examples,
            "negative_examples": stats.negative_examples,
            "matched_evidences": stats.matched_evidences,
            "unmatched_evidences": stats.unmatched_evidences,
            "train_count": stats.train_count,
            "val_count":   stats.val_count,
            "test_count":  stats.test_count,
            "fuzzy_threshold": self.fuzzy_threshold,
            "label_schema": ["O", "B-EVIDENCE", "I-EVIDENCE"],
            "model_target": "thomas-sounack/BioClinical-ModernBERT-large",
        }
        meta_path = os.path.join(self.output_dir, "dataset_meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"   Wrote metadata → {meta_path}")

        stats.elapsed_seconds = time.time() - start
        self._print_stats(stats)
        return stats

    # ------------------------------------------------------------------
    @staticmethod
    def _print_stats(stats: DatasetStats) -> None:
        pos_pct = stats.positive_examples / max(1, stats.total_examples) * 100
        match_rate = stats.matched_evidences / max(
            1, stats.matched_evidences + stats.unmatched_evidences
        ) * 100

        logger.info("")
        logger.info("─" * 50)
        logger.info("📊 Dataset Summary")
        logger.info(f"   Charts processed   : {stats.total_charts:,}")
        logger.info(f"   Charts with hOCR   : {stats.charts_with_hocr:,}")
        logger.info(f"   Total examples     : {stats.total_examples:,}")
        logger.info(f"   Positive (evidence): {stats.positive_examples:,} ({pos_pct:.1f}%)")
        logger.info(f"   Negative           : {stats.negative_examples:,}")
        logger.info(f"   Evidence match rate: {match_rate:.1f}%")
        logger.info(f"   Train / Val / Test : {stats.train_count:,} / {stats.val_count:,} / {stats.test_count:,}")
        logger.info(f"   Elapsed time       : {stats.elapsed_seconds:.1f}s")
        logger.info("─" * 50)
        logger.info("")
        logger.info("▶  Next step:")
        logger.info("   python ner_trainer.py \\")
        logger.info("     --train-file <output_dir>/train.json \\")
        logger.info("     --val-file   <output_dir>/val.json   \\")
        logger.info("     --test-file  <output_dir>/test.json  \\")
        logger.info("     --output-dir ./ner_model")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build BIO-tagged NER dataset from cleaned evidence CSV + hOCR",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--cleaned-csv",
        default="./data/evidence_data_ner_cleaned.csv",
        help="Path to LLM-cleaned evidence CSV (output of llm_evidence_cleaner.py)",
    )
    parser.add_argument(
        "--output-dir",
        default="./data/ner_dataset",
        help="Directory for train.json / val.json / test.json output",
    )
    parser.add_argument(
        "--use-hocr",
        action="store_true",
        default=True,
        help="Load hOCR files for paragraph-level matching (recommended)",
    )
    parser.add_argument(
        "--no-hocr",
        dest="use_hocr",
        action="store_false",
        help="Skip hOCR; generate synthetic examples directly from evidence text",
    )
    parser.add_argument(
        "--local-hocr-dir",
        default=None,
        help="Local directory containing pre-downloaded *_hocr.txt files "
             "(avoids GCS download if files are cached locally)",
    )
    parser.add_argument(
        "--max-charts",
        type=int,
        default=None,
        help="Limit to first N charts (useful for quick testing)",
    )
    parser.add_argument(
        "--fuzzy-threshold",
        type=float,
        default=0.82,
        help="Minimum fuzz.ratio score (0–1) to accept a paragraph match",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=CONFIG.TRAIN_RATIO,
        help="Fraction of charts used for training",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=CONFIG.VAL_RATIO,
        help="Fraction of charts used for validation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional path to write log output",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_file)

    builder = NERDatasetBuilder(
        cleaned_csv=args.cleaned_csv,
        output_dir=args.output_dir,
        use_hocr=args.use_hocr,
        local_hocr_dir=args.local_hocr_dir,
        max_charts=args.max_charts,
        fuzzy_threshold=args.fuzzy_threshold,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    builder.build()


if __name__ == "__main__":
    main()

