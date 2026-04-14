"""
Main Training Pipeline

Clean entrypoint for the medical coding BIO dataset creation pipeline.
"""

import logging
import sys

from config import CONFIG
from csv_loader import EvidenceDataLoader
from gcs_loader import GCSHOCRLoader, get_validated_chart_list
from parallel_bio_generator import create_parallel_bio_dataset


def setup_logging():
    """Configure logging for the pipeline"""
    logging.basicConfig(
        level=CONFIG.LOG_LEVEL,
        format=CONFIG.LOG_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('pipeline.log', mode='w')
        ]
    )


def run_pipeline(target_chart_count: int = 1000, generate_triplets: bool = True) -> bool:
    """Run the complete training pipeline
    
    Args:
        target_chart_count: Number of charts to process
        generate_triplets: Whether to generate triplet dataset
    
    Returns:
        True if successful, False otherwise
    """
    logger = logging.getLogger(__name__)
    
    logger.info("""
╔════════════════════════════════════════════════════════════════════╗
║          Medical Coding Training Dataset Generator                ║
║                     with Evidence Windows                         ║
╚════════════════════════════════════════════════════════════════════╝
""")
    
    logger.info(f"⚡ Processing Mode: Parallel with {CONFIG.MAX_WORKERS or 'auto'} workers")
    logger.info(f"🔧 Algorithm: Fuzzy text matching (threshold: {CONFIG.FUZZY_MATCH_THRESHOLD})")
    logger.info(f"🪟 Evidence Windows: Size={CONFIG.EVIDENCE_WINDOW_SIZE} words")
    logger.info(f"🔄 Multiple Windows: {CONFIG.CREATE_MULTIPLE_WINDOWS} ({', '.join(CONFIG.WINDOW_POSITIONS)})")
    
    if generate_triplets:
        logger.info(f"🔗 Triplet Generation: ENABLED (4 combinations)")
        logger.info(f"   - W-W-W: {CONFIG.TRIPLET_COMBINATION_WEIGHTS.get('W-W-W', 0.3):.0%}")
        logger.info(f"   - W-W-D: {CONFIG.TRIPLET_COMBINATION_WEIGHTS.get('W-W-D', 0.25):.0%}")
        logger.info(f"   - W-D-W: {CONFIG.TRIPLET_COMBINATION_WEIGHTS.get('W-D-W', 0.25):.0%}")
        logger.info(f"   - W-D-D: {CONFIG.TRIPLET_COMBINATION_WEIGHTS.get('W-D-D', 0.2):.0%}")
    
    logger.info("")
    
    # Step 1: Load and clean evidence data
    logger.info("1. Loading and cleaning evidence data...")
    evidence_loader = EvidenceDataLoader(cleaning_level='standard')
    
    if not evidence_loader.load_evidence_data():
        logger.error("❌ Failed to load evidence data. Exiting.")
        return False
    
    dataset_info = evidence_loader.get_data_statistics()
    logger.info(f"   📊 Dataset: {dataset_info.total_evidence_records:,} evidence records")
    logger.info(f"   📊 Charts: {dataset_info.unique_charts:,} unique charts")
    logger.info(f"   📊 Diagnosis codes: {dataset_info.unique_codes:,} unique codes")
    
    # Step 2: Validate chart availability
    logger.info("\n2. Validating chart availability...")
    gcs_loader = GCSHOCRLoader(CONFIG.GCS_BUCKET_NAME)
    
    selected_charts = get_validated_chart_list(
        evidence_loader,
        gcs_loader,
        target_count=target_chart_count
    )
    
    if not selected_charts:
        logger.error("❌ No charts available for processing.")
        return False
    
    logger.info(f"   ✅ Selected {len(selected_charts):,} charts for processing")
    
    # Step 3: Generate dataset
    logger.info("\n3. Creating training dataset...")
    
    try:
        result = create_parallel_bio_dataset(
            chart_ids=selected_charts,
            evidence_loader=evidence_loader,
            gcs_loader=gcs_loader,
            output_dir=CONFIG.OUTPUT_DIR,
            max_workers=CONFIG.MAX_WORKERS,
            generate_triplets=generate_triplets
        )
        
        if 'error' in result:
            logger.error(f"❌ Dataset creation failed: {result['error']}")
            return False
        
        print_results(result, logger)
        
        logger.info("""
╔════════════════════════════════════════════════════════════════════╗
║                    ✅ Pipeline Complete!                          ║
╚════════════════════════════════════════════════════════════════════╝
""")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Dataset creation failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def print_results(result: dict, logger):
    """Print results summary"""
    
    processing = result.get('processing', {})
    merging = result.get('merging', {})
    splits = result.get('splits', {})
    performance = result.get('performance', {})
    triplet_generation = result.get('triplet_generation', {})
    
    logger.info(f"""
✅ Dataset Generation Successful!

📈 Results:
   Charts processed: {processing.get('charts_processed', 0):,}
   Total training examples: {merging.get('total_examples', 0):,}
   Evidence examples: {merging.get('evidence_examples', 0):,}
   Success rate: {performance.get('success_rate', 0):.1%}

📊 BIO Dataset Splits:
   Train: {splits.get('train', {}).get('examples', 0):,} examples
   Val: {splits.get('val', {}).get('examples', 0):,} examples
   Test: {splits.get('test', {}).get('examples', 0):,} examples""")
    
    if triplet_generation:
        gen = triplet_generation.get('generation', {})
        splits = triplet_generation.get('splits', {})
        
        logger.info(f"""
🔗 Window Triplet Dataset:
   Total: {gen.get('total_triplets', 0):,} triplets
   Train: {splits.get('train', {}).get('count', 0):,}
   Val: {splits.get('val', {}).get('count', 0):,}
   Test: {splits.get('test', {}).get('count', 0):,}
   
   Combinations:""")
        for combo, count in gen.get('combinations', {}).items():
            pct = count / max(gen.get('total_triplets', 1), 1) * 100
            logger.info(f"     - {combo}: {count:,} ({pct:.1f}%)")
        
        if splits.get('curriculum'):
            logger.info(f"""   
   Curriculum Files:""")
            for stage, count in splits['curriculum'].items():
                if 'stage' in stage:
                    logger.info(f"     - {stage}: {count:,} triplets")
    
    logger.info(f"""
🚀 Next Steps:

1. Train Contrastive Model:
   - Use triplets/train_triplets.jsonl for training
   - Use curriculum files for progressive training:
     * triplets/curriculum/stage1_easy.jsonl
     * triplets/curriculum/stage2_canonical.jsonl
     * triplets/curriculum/stage3_mixed.jsonl
     * triplets/curriculum/stage4_all.jsonl

2. Train BIO Sequence Tagger:
   - Use train_bio.json, val_bio.json, test_bio.json

3. Create Vector Database:
   > python create_vector_db.py --input evidence_windows.jsonl

📂 Output Directory: {CONFIG.OUTPUT_DIR}/
""")


def print_configuration_summary(logger):
    """Print configuration summary"""
    
    logger.info(f"""
📋 Configuration:
   Evidence Windows:
     - Window Size: {CONFIG.EVIDENCE_WINDOW_SIZE} words
     - Multiple Windows: {CONFIG.CREATE_MULTIPLE_WINDOWS}
     - Positions: {', '.join(CONFIG.WINDOW_POSITIONS)}
   
   Processing:
     - Fuzzy Match Threshold: {CONFIG.FUZZY_MATCH_THRESHOLD}
     - Max Workers: {CONFIG.MAX_WORKERS or 'auto'}
   
   Triplet Generation:
     - Max per evidence: {CONFIG.MAX_TRIPLETS_PER_EVIDENCE}
     - Max per code: {CONFIG.MAX_TRIPLETS_PER_CODE}
     - Negatives per pair: {CONFIG.NEGATIVES_PER_PAIR}
""")


def main():
    """Main entry point"""
    
    setup_logging()
    logger = logging.getLogger(__name__)
    
    if not CONFIG.validate_config():
        logger.error("❌ Invalid configuration. Please check config.py")
        sys.exit(1)
    
    # Configuration
    TARGET_CHART_COUNT = 1000
    GENERATE_TRIPLETS = True
    
    print_configuration_summary(logger)
    
    success = run_pipeline(
        target_chart_count=TARGET_CHART_COUNT,
        generate_triplets=GENERATE_TRIPLETS
    )
    
    if not success:
        sys.exit(1)
    
    logger.info("✨ Pipeline completed successfully!")


if __name__ == "__main__":
    main()
