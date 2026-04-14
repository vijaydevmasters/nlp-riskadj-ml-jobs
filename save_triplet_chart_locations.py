"""
Save Sample Chart GCS Locations

Fast version that extracts a small sample of charts from val/test splits
and saves their GCS locations.
"""

import json
import logging
import os
import sys
import random
from typing import Dict, List, Set

from config import CONFIG
from shared_utilities import JSONLReader
from gcs_loader import GCSHOCRLoader


def extract_sample_charts_from_split(triplets_file: str, sample_size: int = 10) -> Set[str]:
    """Extract a random sample of chart IDs from a triplet split file"""
    
    if not os.path.exists(triplets_file):
        raise FileNotFoundError(f"Triplet file not found: {triplets_file}")
    
    chart_ids = set()
    reader = JSONLReader(triplets_file)
    
    # Collect all chart IDs first
    for record in reader.read_records():
        anchor_chart = record.get('anchor', {}).get('chart_id')
        if anchor_chart:
            chart_ids.add(anchor_chart)
        
        positive_chart = record.get('positive', {}).get('chart_id')
        if positive_chart:
            chart_ids.add(positive_chart)
        
        negative_chart = record.get('negative', {}).get('chart_id')
        if negative_chart:
            chart_ids.add(negative_chart)
    
    chart_ids.discard('')
    
    # Sample randomly
    chart_list = list(chart_ids)
    sample = set(random.sample(chart_list, min(sample_size, len(chart_list))))
    
    return sample


def build_chart_metadata_batch(chart_ids: Set[str], gcs_loader: GCSHOCRLoader) -> List[Dict]:
    """Build metadata entries with actual GCS paths for a batch of charts"""
    
    logger = logging.getLogger(__name__)
    chart_metadata = []
    not_found = []
    
    logger.info(f"  Looking up GCS blob paths for {len(chart_ids)} charts...")
    
    for i, chart_id in enumerate(sorted(chart_ids), 1):
        logger.info(f"    [{i}/{len(chart_ids)}] {chart_id}")
        
        blob_path = gcs_loader.file_downloader._find_blob_path(
            chart_id, 
            CONFIG.GCS_HOCR_PREFIX
        )
        
        if blob_path:
            gcs_url = f"gs://{CONFIG.GCS_BUCKET_NAME}/{blob_path}"
            
            chart_metadata.append({
                'chart_id': chart_id,
                'gcs_path': gcs_url,
                'gcs_blob_path': blob_path
            })
        else:
            not_found.append(chart_id)
    
    if not_found:
        logger.warning(f"  Could not find GCS paths for {len(not_found)} charts: {not_found}")
    
    return chart_metadata


def save_sample_metadata(chart_metadata: List[Dict], split_name: str, 
                        output_dir: str, sample_size: int) -> str:
    """Save chart metadata sample to JSON file"""
    
    output_file = os.path.join(output_dir, f'{split_name}_charts_sample.json')
    
    metadata = {
        'split': split_name,
        'sample_size': sample_size,
        'charts_found': len(chart_metadata),
        'gcs_bucket': CONFIG.GCS_BUCKET_NAME,
        'gcs_prefix': CONFIG.GCS_HOCR_PREFIX,
        'charts': chart_metadata
    }
    
    with open(output_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return output_file


def process_split_sample(split_name: str, triplets_dir: str, 
                         gcs_loader: GCSHOCRLoader, sample_size: int) -> Dict:
    """Process a sample from a single split"""
    
    logger = logging.getLogger(__name__)
    
    triplets_file = os.path.join(triplets_dir, f'{split_name}_triplets.jsonl')
    
    logger.info(f"\nProcessing {split_name} split (sample)...")
    logger.info(f"  Reading: {triplets_file}")
    
    # Extract sample
    chart_ids = extract_sample_charts_from_split(triplets_file, sample_size)
    logger.info(f"  Sampled {len(chart_ids)} random charts")
    
    # Build metadata
    chart_metadata = build_chart_metadata_batch(chart_ids, gcs_loader)
    
    # Save metadata
    output_file = save_sample_metadata(chart_metadata, split_name, triplets_dir, sample_size)
    logger.info(f"  Saved: {output_file}")
    
    return {
        'split': split_name,
        'sample_size': len(chart_ids),
        'charts_found': len(chart_metadata),
        'output_file': output_file
    }


def main():
    """Main entry point"""
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s'
    )
    logger = logging.getLogger(__name__)
    
    # Configuration
    SAMPLE_SIZE = 10  # Number of charts to sample from each split
    
    logger.info("=" * 70)
    logger.info("Chart GCS Location Sample Extractor")
    logger.info("=" * 70)
    
    triplets_dir = os.path.join(CONFIG.OUTPUT_DIR, 'triplets')
    
    if not os.path.exists(triplets_dir):
        logger.error(f"Triplets directory not found: {triplets_dir}")
        sys.exit(1)
    
    logger.info(f"\nTriplets directory: {triplets_dir}")
    logger.info(f"Sample size per split: {SAMPLE_SIZE}")
    logger.info(f"GCS bucket: {CONFIG.GCS_BUCKET_NAME}")
    logger.info(f"GCS prefix: {CONFIG.GCS_HOCR_PREFIX}")
    
    # Initialize GCS loader
    logger.info("\nInitializing GCS connection...")
    try:
        gcs_loader = GCSHOCRLoader(CONFIG.GCS_BUCKET_NAME)
        logger.info("✓ Connected to GCS")
    except Exception as e:
        logger.error(f"Failed to connect to GCS: {e}")
        sys.exit(1)
    
    # Process val and test only (skip train to save time)
    results = {}
    
    for split_name in ['val', 'test']:
        try:
            result = process_split_sample(split_name, triplets_dir, gcs_loader, SAMPLE_SIZE)
            results[split_name] = result
            
        except Exception as e:
            logger.error(f"Failed to process {split_name} split: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("Summary")
    logger.info("=" * 70)
    
    logger.info(f"\nSample files created:")
    for split_name, result in results.items():
        logger.info(f"  {split_name}: {result['output_file']}")
        logger.info(f"    Sampled: {result['sample_size']} charts")
        logger.info(f"    Found: {result['charts_found']} GCS paths")
    
    logger.info("\n" + "=" * 70)
    logger.info("Complete!")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
