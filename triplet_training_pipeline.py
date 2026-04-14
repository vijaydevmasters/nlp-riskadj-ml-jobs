"""
Triplet Training Pipeline

Clean entrypoint for generating evidence window triplet datasets only.
Includes validation to ensure dataset correctness before training.
"""

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

from config import CONFIG
from csv_loader import EvidenceDataLoader
from gcs_loader import GCSHOCRLoader, get_validated_chart_list
from parallel_window_generator import ParallelWindowOrchestrator
from validate_triplet_dataset import TripletValidator, validate_triplet_sample


def setup_logging():
    """Configure logging for the pipeline"""
    logging.basicConfig(
        level=CONFIG.LOG_LEVEL,
        format=CONFIG.LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )


def run_triplet_pipeline(target_chart_count: int = 1000, validate_only: bool = False, 
                         skip_validation: bool = False) -> bool:
    """Run the complete triplet generation pipeline
    
    Args:
        target_chart_count: Number of charts to process
        validate_only: If True, only validate existing triplets without generating
        skip_validation: If True, skip validation after generation
    
    Returns:
        True if successful, False otherwise
    """
    logger = logging.getLogger(__name__)
    
    # If validate_only mode, just validate existing files
    if validate_only:
        return run_validation_only(logger)
    
    logger.info("""
╔══════════════════════════════════════════════════════════════════════╗
║             Medical Coding Evidence Window Triplet Generator          ║
║                      Service-Oriented Architecture                     ║
╚══════════════════════════════════════════════════════════════════════╝
""")
    
    logger.info(f"Processing Mode: Parallel with {CONFIG.MAX_WORKERS or 'auto'} workers")
    logger.info(f"Evidence Windows: Size={CONFIG.EVIDENCE_WINDOW_SIZE} words")
    logger.info(f"Multiple Windows: {CONFIG.CREATE_MULTIPLE_WINDOWS}")
    logger.info(f"Triplet Budget: Min={CONFIG.MIN_TRIPLETS_PER_CODE}, Max={CONFIG.MAX_TRIPLETS_PER_CODE} per DX code")
    logger.info(f"Chart-Aware Splitting: ✓ (NO data leakage)")
    logger.info("")
    
    # Step 1: Load and clean evidence data
    logger.info("1. Loading and cleaning evidence data...")
    evidence_loader = EvidenceDataLoader(cleaning_level='standard')
    
    if not evidence_loader.load_evidence_data():
        logger.error("Failed to load evidence data. Exiting.")
        return False
    
    dataset_info = evidence_loader.get_data_statistics()
    logger.info(f"   Dataset: {dataset_info.total_evidence_records:,} evidence records")
    logger.info(f"   Charts: {dataset_info.unique_charts:,} unique charts")
    logger.info(f"   Diagnosis codes: {dataset_info.unique_codes:,} unique codes")
    
    # Step 2: Validate chart availability
    logger.info("\n2. Validating chart availability...")
    gcs_loader = GCSHOCRLoader(CONFIG.GCS_BUCKET_NAME)
    
    # availability_out will be populated by get_validated_chart_list with
    # missing_from_gcs, evidence_chart_count, and gcs_chart_count
    availability_out = {}
    
    selected_charts = get_validated_chart_list(
        evidence_loader,
        gcs_loader,
        target_count=target_chart_count,
        availability_out=availability_out
    )
    
    if not selected_charts:
        logger.error("No charts available for processing.")
        return False
    
    missing_from_gcs = availability_out.get('missing_from_gcs', [])
    logger.info(f"   Selected {len(selected_charts):,} charts for processing")
    logger.info(f"   ┌─ Unique charts in evidence_data.csv : {availability_out.get('evidence_chart_count', 0):,}")
    logger.info(f"   ├─ Corresponding hOCR files in GCS   : {availability_out.get('gcs_chart_count', 0):,}")
    logger.info(f"   └─ Charts missing from GCS           : {len(missing_from_gcs):,}")
    
    # Step 3: Generate evidence windows and triplets
    logger.info("\n3. Generating evidence windows and triplets...")
    
    try:
        orchestrator = ParallelWindowOrchestrator(
            output_dir=CONFIG.OUTPUT_DIR,
            max_workers=CONFIG.MAX_WORKERS,
            min_triplets_per_code=CONFIG.MIN_TRIPLETS_PER_CODE,
            max_triplets_per_code=CONFIG.MAX_TRIPLETS_PER_CODE
        )
        
        result = orchestrator.generate_triplet_dataset(
            chart_ids=selected_charts,
            evidence_loader=evidence_loader,
            gcs_loader=gcs_loader
        )
        
        if 'error' in result:
            logger.error(f"Triplet generation failed: {result['error']}")
            return False
        
        print_results(result, logger)
        
        # Step 4: Write chart issues CSV
        no_fuzzy_match_charts = result.get('no_fuzzy_match_charts', [])
        csv_path = save_chart_issues_csv(
            missing_from_gcs=missing_from_gcs,
            no_fuzzy_match_charts=no_fuzzy_match_charts,
            evidence_loader=evidence_loader,
            output_dir=CONFIG.OUTPUT_DIR,
            logger=logger
        )
        if csv_path:
            logger.info(f"📄 Chart issues CSV saved to: {csv_path}")
        
        # Step 5: Validate generated triplets
        if not skip_validation:
            logger.info("\n5. Validating generated triplets...")
            triplet_dir = os.path.join(CONFIG.OUTPUT_DIR, "triplets")
            
            train_file = os.path.join(triplet_dir, "train_triplets.jsonl")
            val_file = os.path.join(triplet_dir, "val_triplets.jsonl")
            test_file = os.path.join(triplet_dir, "test_triplets.jsonl")
            
            validator = TripletValidator()
            validation_result = validator.validate_all(train_file, val_file, test_file)
            
            if not validation_result.passed:
                logger.error("❌ Triplet validation FAILED! Please review the issues above.")
                logger.error("   Fix the issues before training.")
                return False
            
            logger.info("✅ Triplet validation PASSED!")
            
            # Show samples for manual review
            validate_triplet_sample(train_file, num_samples=3)
        
        logger.info("""
╔══════════════════════════════════════════════════════════════════════╗
║                           Pipeline Complete!                          ║
╚══════════════════════════════════════════════════════════════════════╝
""")
        
        return True
        
    except Exception as e:
        logger.error(f"Triplet generation failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def print_results(result: dict, logger):
    """Print results summary"""
    
    window_stats = result.get('window_generation', {})
    triplet_stats = result.get('triplet_generation', {})
    performance = result.get('performance', {})
    
    logger.info(f"""
Evidence Window Generation Complete!

Window Generation:
   Charts processed: {window_stats.get('charts_processed', 0):,}
   Evidence windows created: {window_stats.get('windows_created', 0):,}
   Success rate: {performance.get('success_rate', 0):.1%}

Triplet Dataset:
   Total triplets: {triplet_stats.get('generation', {}).get('total_triplets', 0):,}
   Train: {triplet_stats.get('splits', {}).get('train', {}).get('count', 0):,}
   Val: {triplet_stats.get('splits', {}).get('val', {}).get('count', 0):,}
   Test: {triplet_stats.get('splits', {}).get('test', {}).get('count', 0):,}

Combination Distribution:""")
    
    combinations = triplet_stats.get('generation', {}).get('combinations', {})
    for combo, count in combinations.items():
        logger.info(f"     - {combo}: {count:,}")
    
    triplet_dir = f"{CONFIG.OUTPUT_DIR}/triplets"
    logger.info(f"""
Next Steps:

1. Train Contrastive Model:
   - Use triplets/train_triplets.jsonl for training
   - Use curriculum files for progressive training
   
   Command:
   > python train_embedding_model.py \\
       --train-file {triplet_dir}/train_triplets.jsonl \\
       --val-file {triplet_dir}/val_triplets.jsonl \\
       --output-dir ./trained_model \\
       --debug

2. Create Vector Database:
   > python create_vector_db.py --input evidence_windows.jsonl

Output Directory: {CONFIG.OUTPUT_DIR}/
""")


def save_chart_issues_csv(missing_from_gcs: list, no_fuzzy_match_charts: list,
                          evidence_loader, output_dir: str, logger) -> str:
    """Generate a CSV summarising charts that had issues during the pipeline.
    
    Two issue types are recorded:
    
    ``not_found_in_gcs``
        The chart ID appears in evidence_data.csv but no matching hOCR file
        was found anywhere in the configured GCS bucket/prefix.
    
    ``hocr_found_no_fuzzy_match``
        An hOCR file *was* found in GCS for this chart, but none of its
        evidence items could be fuzzy-matched to the hOCR text, so zero
        evidence windows were produced.
    
    Columns
    -------
    chart_id            : the chart identifier
    issue_type          : one of the two values above
    num_evidences_in_csv: number of evidence records for this chart in evidence_data.csv
    
    Args:
        missing_from_gcs:      chart IDs present in evidence CSV but not found in GCS
        no_fuzzy_match_charts: chart IDs where hOCR was found but no windows created
        evidence_loader:       loaded EvidenceDataLoader instance (for evidence counts)
        output_dir:            directory where the CSV will be written
        logger:                logger instance
    
    Returns:
        Absolute path to the written CSV, or None if there were no issues to report.
    """
    rows = []
    
    for chart_id in sorted(set(missing_from_gcs)):
        num_ev = len(evidence_loader.get_evidence_for_chart(chart_id))
        rows.append({
            'chart_id': chart_id,
            'issue_type': 'not_found_in_gcs',
            'num_evidences_in_csv': num_ev
        })
    
    for chart_id in sorted(set(no_fuzzy_match_charts)):
        num_ev = len(evidence_loader.get_evidence_for_chart(chart_id))
        rows.append({
            'chart_id': chart_id,
            'issue_type': 'hocr_found_no_fuzzy_match',
            'num_evidences_in_csv': num_ev
        })
    
    if not rows:
        logger.info("✅ No chart issues to report — all charts matched successfully.")
        return None
    
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "chart_issues.csv")
    
    fieldnames = ['chart_id', 'issue_type', 'num_evidences_in_csv']
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    not_found_count   = sum(1 for r in rows if r['issue_type'] == 'not_found_in_gcs')
    no_match_count    = sum(1 for r in rows if r['issue_type'] == 'hocr_found_no_fuzzy_match')
    
    logger.info(f"\n📊 Chart Issues Summary:")
    logger.info(f"   Charts missing from GCS         : {not_found_count:,}")
    logger.info(f"   Charts with hOCR but no matches : {no_match_count:,}")
    logger.info(f"   Total rows in CSV               : {len(rows):,}")
    
    return csv_path


def run_validation_only(logger) -> bool:
    """Run validation on existing triplet files"""
    logger.info("""
╔══════════════════════════════════════════════════════════════════════╗
║                    TRIPLET DATASET VALIDATION ONLY                    ║
╚══════════════════════════════════════════════════════════════════════╝
""")
    
    triplet_dir = os.path.join(CONFIG.OUTPUT_DIR, "triplets")
    train_file = os.path.join(triplet_dir, "train_triplets.jsonl")
    val_file = os.path.join(triplet_dir, "val_triplets.jsonl")
    test_file = os.path.join(triplet_dir, "test_triplets.jsonl")
    
    # Check files exist
    if not os.path.exists(train_file):
        logger.error(f"Train file not found: {train_file}")
        logger.error("Run without --validate-only to generate triplets first.")
        return False
    
    if not os.path.exists(val_file):
        logger.error(f"Validation file not found: {val_file}")
        return False
    
    # Run validation
    validator = TripletValidator()
    result = validator.validate_all(train_file, val_file, 
                                    test_file if os.path.exists(test_file) else None)
    
    # Show samples
    validate_triplet_sample(train_file, num_samples=5)
    
    if result.passed:
        logger.info("\n✅ Dataset is ready for training!")
        logger.info(f"\nRun training with:")
        logger.info(f"  python train_embedding_model.py \\")
        logger.info(f"      --train-file {train_file} \\")
        logger.info(f"      --val-file {val_file} \\")
        logger.info(f"      --debug")
    else:
        logger.error("\n❌ Dataset has issues that need to be fixed!")
    
    return result.passed


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Generate and validate triplet datasets')
    parser.add_argument('--charts', type=int, default=1000,
                       help='Number of charts to process (default: 1000)')
    parser.add_argument('--min-per-code', type=int, default=None,
                       help=f'Minimum triplets per DX code (default: {CONFIG.MIN_TRIPLETS_PER_CODE})')
    parser.add_argument('--max-per-code', type=int, default=None,
                       help=f'Maximum triplets per DX code (default: {CONFIG.MAX_TRIPLETS_PER_CODE})')
    parser.add_argument('--validate-only', action='store_true',
                       help='Only validate existing triplets, do not generate new ones')
    parser.add_argument('--skip-validation', action='store_true',
                       help='Skip validation after generation')
    
    args = parser.parse_args()
    
    # Override config if command-line args provided
    if args.min_per_code is not None:
        CONFIG.MIN_TRIPLETS_PER_CODE = args.min_per_code
    if args.max_per_code is not None:
        CONFIG.MAX_TRIPLETS_PER_CODE = args.max_per_code
    
    setup_logging()
    logger = logging.getLogger(__name__)
    
    if not CONFIG.validate_config():
        logger.error("Invalid configuration. Please check config.py")
        sys.exit(1)
    
    success = run_triplet_pipeline(
        target_chart_count=args.charts,
        validate_only=args.validate_only,
        skip_validation=args.skip_validation
    )
    
    if not success:
        sys.exit(1)
    
    logger.info("Triplet pipeline completed successfully!")


if __name__ == "__main__":
    main()
