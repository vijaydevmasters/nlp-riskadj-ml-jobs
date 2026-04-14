"""
Evidence Data Cleaning Services

Service-oriented architecture for cleaning evidence data.
Text-based matching only - no spatial coordinates needed.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import pandas as pd

from config import CONFIG


@dataclass
class CleaningConfig:
    """Configuration for evidence cleaning"""
    min_length: int = 10
    max_length: int = 500
    min_words: int = 3
    min_content_length: int = 8
    remove_duplicates: bool = True


@dataclass
class CleaningStats:
    """Data model for cleaning statistics"""
    initial_records: int = 0
    final_records: int = 0
    total_removed: int = 0
    retention_rate: float = 0.0
    removed_by_step: Dict[str, int] = field(default_factory=dict)


@dataclass
class CleaningResult:
    """Data model for cleaning result"""
    cleaned_df: pd.DataFrame
    stats: CleaningStats
    success: bool
    error_message: str = ""


class BasicDataCleaner:
    """Service for basic data cleaning and validation"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def clean_basic_data(self, df: pd.DataFrame, required_columns: List[str]) -> pd.DataFrame:
        """Basic cleaning: handle missing values and data types"""
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Remove rows with missing critical data
        df_clean = df.dropna(subset=required_columns).copy()
        
        # Convert to string and strip whitespace
        df_clean['EVIDENCE_TXT'] = df_clean['EVIDENCE_TXT'].astype(str).str.strip()
        df_clean['DX_CD'] = df_clean['DX_CD'].astype(str).str.strip()
        df_clean['DX_DSC'] = df_clean['DX_DSC'].astype(str).str.strip()
        df_clean['CHRT_IMG_FILE_KEY_ID'] = df_clean['CHRT_IMG_FILE_KEY_ID'].astype(str).str.strip()
        
        # Ensure page numbers are integers
        df_clean['CHRT_PAGE_NO'] = pd.to_numeric(df_clean['CHRT_PAGE_NO'], errors='coerce')
        df_clean = df_clean.dropna(subset=['CHRT_PAGE_NO'])
        df_clean['CHRT_PAGE_NO'] = df_clean['CHRT_PAGE_NO'].astype(int)
        
        # Remove empty strings and invalid page numbers
        df_clean = df_clean[df_clean['EVIDENCE_TXT'] != '']
        df_clean = df_clean[df_clean['DX_CD'] != '']
        df_clean = df_clean[df_clean['CHRT_IMG_FILE_KEY_ID'] != '']
        df_clean = df_clean[df_clean['CHRT_PAGE_NO'] > 0]
        
        return df_clean


class LengthFilter:
    """Service for filtering by evidence text length"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def filter_by_length(self, df: pd.DataFrame, min_length: int, max_length: int) -> pd.DataFrame:
        """Filter by evidence text length"""
        return df[df['EVIDENCE_TXT'].str.len().between(min_length, max_length)]


class WordCountFilter:
    """Service for filtering by word count"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def filter_by_word_count(self, df: pd.DataFrame, min_words: int) -> pd.DataFrame:
        """Filter by minimum word count"""
        return df[df['EVIDENCE_TXT'].str.split().str.len() >= min_words]


class ContentQualityFilter:
    """Service for filtering by content quality"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def filter_by_content_quality(self, df: pd.DataFrame, min_content_length: int) -> pd.DataFrame:
        """Filter by meaningful content after removing punctuation"""
        content_lengths = df['EVIDENCE_TXT'].str.replace(r'[^\w\s]', '', regex=True).str.len()
        return df[content_lengths >= min_content_length]


class AdminPatternFilter:
    """Service for filtering administrative patterns"""
    
    def __init__(self):
        self.admin_patterns = [
            r'no evidence found', r'date of service', r'page \d+', r'end of document',
            r'chart review', r'signature on file', r'dictated by', r'transcribed',
            r'addendum', r'electronically signed', r'see attachment', r'continued on next page',
            r'duplicate', r'error', r'test result', r'lab value', r'normal range',
            r'reference range', r'printed on', r'patient id', r'medical record',
            r'chart number', r'admission date', r'discharge date', r'attending physician',
            r'primary care', r'billing code', r'insurance', r'copay', r'deductible'
        ]
        self.logger = logging.getLogger(__name__)
    
    def filter_admin_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter out administrative patterns"""
        filtered_df = df.copy()
        
        for pattern in self.admin_patterns:
            filtered_df = filtered_df[~filtered_df['EVIDENCE_TXT'].str.lower().str.contains(
                pattern, na=False, regex=True)]
        
        return filtered_df


class MetadataPatternFilter:
    """Service for filtering metadata patterns"""
    
    def __init__(self):
        self.metadata_patterns = [
            r'^[A-Z0-9\.\-\s]+$',
            r'^\d+[\.\-\s]*\d*$',
            r'^[A-Z]{1,5}\d+[\.\-]?\d*$',
            r'^\s*\w{1,3}\s*:\s*\w{1,3}\s*$',
            r'^\s*\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\s*$',
            r'^\s*\d{1,2}:\d{2}(\s*(AM|PM))?\s*$',
        ]
        
        self.low_value_abbrevs = {
            'n/a', 'na', 'none', 'nil', 'neg', 'negative', 'positive', 'pos',
            'normal', 'abnormal', 'stable', 'unchanged', 'improved', 'worsened',
            'mild', 'moderate', 'severe', 'acute', 'chronic', 'resolved',
            'pending', 'ordered', 'scheduled', 'complete', 'incomplete',
            'continue', 'discontinue', 'hold', 'resume', 'follow up',
            'see above', 'see below', 'as above', 'ditto', 'same'
        }
        self.logger = logging.getLogger(__name__)
    
    def filter_metadata_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter out metadata patterns"""
        filtered_df = df.copy()
        
        for pattern in self.metadata_patterns:
            filtered_df = filtered_df[~filtered_df['EVIDENCE_TXT'].str.match(pattern, na=False)]
        
        low_value_pattern = '|'.join([f'^\\s*{re.escape(abbrev)}\\s*$' 
                                     for abbrev in self.low_value_abbrevs])
        filtered_df = filtered_df[~filtered_df['EVIDENCE_TXT'].str.lower().str.match(
            low_value_pattern, na=False)]
        
        return filtered_df


class DuplicateRemover:
    """Service for removing duplicates"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate evidence entries"""
        df_clean = df.drop_duplicates(subset=['EVIDENCE_TXT', 'DX_CD'])
        df_clean = df_clean.drop_duplicates(subset=['EVIDENCE_TXT'], keep='first')
        return df_clean


class CleaningStatsTracker:
    """Service for tracking cleaning statistics"""
    
    def __init__(self, initial_count: int):
        self.stats = CleaningStats(initial_records=initial_count)
        self.current_count = initial_count
        self.logger = logging.getLogger(__name__)
    
    def record_step(self, step_name: str, new_count: int) -> None:
        """Record a cleaning step"""
        removed = self.current_count - new_count
        self.stats.removed_by_step[step_name] = removed
        self.current_count = new_count
    
    def finalize(self) -> None:
        """Finalize statistics"""
        self.stats.final_records = self.current_count
        self.stats.total_removed = self.stats.initial_records - self.stats.final_records
        self.stats.retention_rate = (self.stats.final_records / self.stats.initial_records 
                                    if self.stats.initial_records > 0 else 0.0)


class EvidenceDataCleaner:
    """Main evidence cleaner orchestrator"""
    
    def __init__(self):
        self.basic_cleaner = BasicDataCleaner()
        self.length_filter = LengthFilter()
        self.admin_filter = AdminPatternFilter()
        self.metadata_filter = MetadataPatternFilter()
        self.duplicate_remover = DuplicateRemover()
        self.word_count_filter = WordCountFilter()
        self.content_filter = ContentQualityFilter()
        self.logger = logging.getLogger(__name__)
    
    def clean_evidence_dataframe(self, df: pd.DataFrame, config: CleaningConfig) -> CleaningResult:
        """Clean evidence DataFrame"""
        try:
            # Updated required columns - removed COORDINATE_VAL
            required_columns = ['EVIDENCE_TXT', 'DX_CD', 'DX_DSC', 'CHRT_PAGE_NO', 
                              'CHRT_IMG_FILE_KEY_ID']
            stats_tracker = CleaningStatsTracker(len(df))
            
            # Step 1: Basic cleaning
            df_clean = self.basic_cleaner.clean_basic_data(df, required_columns)
            stats_tracker.record_step('basic_cleaning', len(df_clean))
            
            # Step 2: Length filtering
            df_clean = self.length_filter.filter_by_length(df_clean, config.min_length, config.max_length)
            stats_tracker.record_step('length_filter', len(df_clean))
            
            # Step 3: Administrative pattern filtering
            df_clean = self.admin_filter.filter_admin_patterns(df_clean)
            stats_tracker.record_step('admin_filter', len(df_clean))
            
            # Step 4: Metadata pattern filtering
            df_clean = self.metadata_filter.filter_metadata_patterns(df_clean)
            stats_tracker.record_step('metadata_filter', len(df_clean))
            
            # Step 5: Deduplication
            if config.remove_duplicates:
                df_clean = self.duplicate_remover.remove_duplicates(df_clean)
                stats_tracker.record_step('deduplication', len(df_clean))
            
            # Step 6: Word count filtering
            df_clean = self.word_count_filter.filter_by_word_count(df_clean, config.min_words)
            stats_tracker.record_step('word_count_filter', len(df_clean))
            
            # Step 7: Content quality filtering
            df_clean = self.content_filter.filter_by_content_quality(df_clean, config.min_content_length)
            stats_tracker.record_step('content_filter', len(df_clean))
            
            stats_tracker.finalize()
            
            return CleaningResult(
                cleaned_df=df_clean,
                stats=stats_tracker.stats,
                success=True
            )
            
        except Exception as e:
            return CleaningResult(
                cleaned_df=pd.DataFrame(),
                stats=CleaningStats(),
                success=False,
                error_message=str(e)
            )


def clean_evidence_data(df: pd.DataFrame, cleaning_level: str = 'standard', 
                        verbose: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """Clean evidence data for text-based matching"""
    
    logger = logging.getLogger(__name__)
    
    # Set config based on cleaning level
    if cleaning_level == 'light':
        config = CleaningConfig(
            min_length=5, 
            max_length=1000, 
            min_words=2, 
            min_content_length=5, 
            remove_duplicates=False
        )
    elif cleaning_level == 'standard':
        config = CleaningConfig(
            min_length=CONFIG.MIN_EVIDENCE_LENGTH,
            max_length=CONFIG.MAX_EVIDENCE_LENGTH,
            min_words=CONFIG.MIN_WORDS,
            min_content_length=CONFIG.MIN_CONTENT_LENGTH, 
            remove_duplicates=False
        )
    elif cleaning_level == 'aggressive':
        config = CleaningConfig(
            min_length=CONFIG.MIN_EVIDENCE_LENGTH + 5,
            max_length=CONFIG.MAX_EVIDENCE_LENGTH - 200,
            min_words=CONFIG.MIN_WORDS + 1,
            min_content_length=12, 
            remove_duplicates=False
        )
    else:
        raise ValueError("cleaning_level must be 'light', 'standard', or 'aggressive'")
    
    if verbose:
        logger.info(f"🧹 Starting evidence data cleaning (level: {cleaning_level})...")
        logger.info(f"   Initial records: {len(df):,}")
        logger.info(f"   Config: min_length={config.min_length}, max_length={config.max_length}, "
              f"min_words={config.min_words}")
        logger.info("   🔧 Optimized for text-based fuzzy matching")
    
    cleaner = EvidenceDataCleaner()
    result = cleaner.clean_evidence_dataframe(df, config)
    
    if not result.success:
        raise RuntimeError(f"Evidence cleaning failed: {result.error_message}")
    
    if verbose:
        logger.info("📊 Cleaning Complete:")
        logger.info(f"   Final records: {result.stats.final_records:,}")
        logger.info(f"   Records removed: {result.stats.total_removed:,}")
        logger.info(f"   Retention rate: {result.stats.retention_rate:.1%}")
        
        for step, count in result.stats.removed_by_step.items():
            if count > 0:
                percentage = count / result.stats.initial_records * 100
                logger.info(f"   {step.replace('_', ' ').title()}: {count:,} ({percentage:.1f}%)")
    
    return result.cleaned_df, {
        'initial_records': result.stats.initial_records,
        'final_records': result.stats.final_records,
        'total_removed': result.stats.total_removed,
        'retention_rate': result.stats.retention_rate,
        'removed_by_step': result.stats.removed_by_step
    }
