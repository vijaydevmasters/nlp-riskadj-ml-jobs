"""
Exhaustive Triplet Builder

Reads output/synthetic_triplets/dx_variations.jsonl and builds ALL unique
(anchor, positive) pairs within each DX code, using the following sequence:

  Step 1: dx_dsc as anchor  → each of 7 variations as positive  (7 triplets)
  Step 2: variation[0] as anchor → remaining 6 variations       (6 triplets)
  Step 3: variation[1] as anchor → remaining 5 variations       (5 triplets)
  Step 4: variation[2] as anchor → remaining 4 variations       (4 triplets)
  Step 5: variation[3] as anchor → remaining 3 variations       (3 triplets)
  Step 6: variation[4] as anchor → remaining 2 variations       (2 triplets)
  Step 7: variation[5] as anchor → remaining 1 variation        (1 triplet)
  ──────────────────────────────────────────────────────────────────────────
  Total: 7+6+5+4+3+2+1 = 28 unique anchor-positive pairs per DX code

The negative is sampled from a DIFFERENT DX code's text pool
(dx_dsc + all 7 variations).  Exactly 1 negative DX code is sampled
per triplet (drawn uniformly at random from all codes except the anchor's).

Output format is identical to the existing triplet_dataset.jsonl format
expected by train_embedding_model.py.

Usage:
  python build_exhaustive_triplets.py
  python build_exhaustive_triplets.py --variations-file path/to/dx_variations.jsonl
  python build_exhaustive_triplets.py --output-file path/to/output.jsonl --seed 123
"""

import argparse
import json
import logging
import os
import random
import sys
from typing import Dict, List, Tuple

from config import CONFIG

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_VARIATIONS_FILE = os.path.join(
    CONFIG.OUTPUT_DIR, "synthetic_triplets", "dx_variations.jsonl"
)
DEFAULT_OUTPUT_FILE = os.path.join(
    CONFIG.OUTPUT_DIR, "synthetic_triplets", "triplet_dataset_exhaustive.jsonl"
)

VARIATION_TYPES = [
    "lay_language",          # plain-English / lay label
    "clinical_note",         # problem-list / SOAP-note abbreviation style
    "synonym",               # accepted alternative medical name
    "chart_paraphrase",      # structural rewrite with anchor-noun swap
    "inverted_phrasing",     # qualifier-first inversion
    "icd_style_paraphrase",  # alternate formal ICD-level phrasing
    "icd_specialist_lens",   # CDS perspective: natural chart language
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_variations(path: str) -> List[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    logger.info(f"Loaded {len(records):,} DX variation records from {path}")
    return records


def build_text_pool(record: dict) -> List[Tuple[str, str]]:
    """Return all (variation_type, text) pairs for a record.

    The pool always starts with the canonical dx_dsc, followed by each
    variation in VARIATION_TYPES order.

    Returns a list of (label, text) tuples where label is the variation type
    name (or "dx_dsc" for the original description).
    """
    pool: List[Tuple[str, str]] = [("dx_dsc", record["dx_dsc"])]
    var_dict = record.get("variations", {})
    for vtype in VARIATION_TYPES:
        text = var_dict.get(vtype, "").strip()
        if text:
            pool.append((vtype, text))
    return pool


def build_exhaustive_triplets(
    records: List[dict],
    seed: int = 42,
) -> List[dict]:
    """Build all unique (anchor, positive) pairs per DX code.

    Pool per DX code = dx_dsc + 7 variations → 8 texts → C(8,2) = 28 pairs.
    Pair order:
      - dx_dsc paired with every variation        (7 pairs)
      - variation[0] paired with variations 1-6   (6 pairs)
      - variation[1] paired with variations 2-6   (5 pairs)
      - variation[2] paired with variations 3-6   (4 pairs)
      - variation[3] paired with variations 4-6   (3 pairs)
      - variation[4] paired with variations 5-6   (2 pairs)
      - variation[5] paired with variation[6]     (1 pair)

    The negative for each triplet is a single text drawn uniformly at random
    from a DIFFERENT DX code's full pool (dx_dsc + all 7 variations).
    """
    rng = random.Random(seed)

    # Pre-build text pool for every record (for fast negative sampling)
    all_pools: List[List[Tuple[str, str]]] = [build_text_pool(r) for r in records]
    n_records = len(records)

    if n_records < 2:
        raise ValueError("Need at least 2 DX codes to build negative pairs.")

    all_triplets: List[dict] = []

    for idx, rec in enumerate(records):
        code = rec["dx_cd"]
        dx_dsc = rec["dx_dsc"]
        pool = all_pools[idx]  # [(label, text), ...]

        # pool[0] = ("dx_dsc", dx_dsc)
        # pool[1..7] = the seven variations in VARIATION_TYPES order

        # Iterate over all unique (i, j) pairs with i < j
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                anchor_label, anchor_text = pool[i]
                pos_label, pos_text = pool[j]

                # Sample negative from a different DX code
                neg_idx = idx
                while neg_idx == idx:
                    neg_idx = rng.randint(0, n_records - 1)
                neg_label, neg_text = rng.choice(all_pools[neg_idx])
                neg_rec = records[neg_idx]

                all_triplets.append({
                    "anchor": {
                        "text": anchor_text,
                        "dx_cd": code,
                        "dx_dsc": dx_dsc,
                        "variation_type": anchor_label,
                    },
                    "positive": {
                        "text": pos_text,
                        "dx_cd": code,
                        "dx_dsc": dx_dsc,
                        "variation_type": pos_label,
                    },
                    "negative": {
                        "text": neg_text,
                        "dx_cd": neg_rec["dx_cd"],
                        "dx_dsc": neg_rec["dx_dsc"],
                        "variation_type": neg_label,
                    },
                    "combination_type": "synthetic_dx_variation",
                    "difficulty": "medium",
                })

    rng.shuffle(all_triplets)
    return all_triplets


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build exhaustive DX-description triplets from dx_variations.jsonl"
    )
    parser.add_argument(
        "--variations-file",
        default=DEFAULT_VARIATIONS_FILE,
        help=f"Path to dx_variations.jsonl (default: {DEFAULT_VARIATIONS_FILE})",
    )
    parser.add_argument(
        "--output-file",
        default=DEFAULT_OUTPUT_FILE,
        help=f"Output JSONL path (default: {DEFAULT_OUTPUT_FILE})",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for negative sampling and shuffle (default: 42)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if not os.path.exists(args.variations_file):
        logger.error(
            f"Variations file not found: {args.variations_file}\n"
            "Run generate_synthetic_triplets.py first to create it."
        )
        sys.exit(1)

    records = load_variations(args.variations_file)

    logger.info(
        f"Building exhaustive triplets — "
        f"up to {len(records):,} DX codes × 28 pairs = {len(records) * 28:,} triplets"
    )

    triplets = build_exhaustive_triplets(records, seed=args.seed)

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        for t in triplets:
            f.write(json.dumps(t) + "\n")

    # Summary stats
    pairs_per_dx = 28  # C(8,2) = 28 when all 7 variations are present
    logger.info(f"""
╔══════════════════════════════════════════════════════════════════════╗
║              Exhaustive Triplet Build Complete                        ║
╚══════════════════════════════════════════════════════════════════════╝

  DX codes processed : {len(records):,}
  Triplets written   : {len(triplets):,}
  Output file        : {args.output_file}

  Anchor-positive pairs per DX code (all unique, pool = dx_dsc + 7 vars):
    dx_dsc  → 7 variations           :  7 triplets
    var[0]  → 6 remaining variations  :  6 triplets
    var[1]  → 5 remaining variations  :  5 triplets
    var[2]  → 4 remaining variations  :  4 triplets
    var[3]  → 3 remaining variations  :  3 triplets
    var[4]  → 2 remaining variations  :  2 triplets
    var[5]  → 1 remaining variation   :  1 triplet
    ─────────────────────────────────────────────
    Total per DX code                 : 28 triplets  [C(8,2)]

  Negative sampling: 1 DX code drawn per triplet (never the anchor's code),
    then 1 text drawn from that code's full pool (dx_dsc + 7 variations).

Next step — train the embedding model:

  python train_embedding_model.py \\
      --train-file {args.output_file} \\
      --val-file   {args.output_file} \\
      --output-dir ./trained_model
""")


if __name__ == "__main__":
    main()
