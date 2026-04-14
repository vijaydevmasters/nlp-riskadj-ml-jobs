"""
Evidence CSV Loading Services

Clean implementation for loading and creating Evidence dataclass instances.
"""

import hashlib
import logging
import os
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from config import CONFIG
from evidence_cleaner import clean_evidence_data


@dataclass
class Evidence:
    """Evidence record from CSV"""
    text: str
    dx_code: str
    dx_description: str
    page_number: int
    chart_id: str
    evidence_id: str
    
    def __post_init__(self):
        """Validate that critical fields are present"""
        if not self.text:
            raise ValueError(f"Evidence text cannot be empty for {self.dx_code}")
        if not self.dx_code:
            raise ValueError("Evidence dx_code cannot be empty")
        if self.page_number <= 0:
            raise ValueError(f"Invalid page number {self.page_number} for {self.dx_code}")
        if not self.chart_id:
            raise ValueError(f"Chart ID cannot be empty for {self.dx_code}")
        if not self.evidence_id:
            raise ValueError(f"Evidence ID cannot be empty for {self.dx_code}")


@dataclass
class DatasetInfo:
    """Dataset information"""
    total_evidence_records: int
    unique_charts: int
    unique_codes: int
    evidence_per_chart: float
    avg_evidence_length: float
    page_range: tuple[int, int]


class EvidenceDataLoader:
    """Loads, cleans, and creates Evidence instances from CSV"""
    
    def __init__(self, cleaning_level: str = 'standard'):
        self.cleaning_level = cleaning_level
        self.evidence_by_chart: Dict[str, List[Evidence]] = {}
        self.loaded = False
        self.logger = logging.getLogger(__name__)
    
    def load_evidence_data(self) -> bool:
        """Load, clean, and create Evidence dataclass instances"""
        try:
            self.logger.info(f"Loading evidence data from: {CONFIG.EVIDENCE_CSV}")
            
            # Load and clean in one go
            df = self._load_and_clean_csv()
            
            # Create Evidence instances
            self.evidence_by_chart = self._create_evidence_instances(df)
            
            # Set loaded flag BEFORE printing stats
            self.loaded = True
            
            # Print statistics
            self._print_dataset_info()
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Error loading evidence data: {e}")
            return False
    
    def _load_and_clean_csv(self) -> pd.DataFrame:
        """Load and clean CSV file"""
        if not os.path.exists(CONFIG.EVIDENCE_CSV):
            raise FileNotFoundError(f"Evidence CSV file not found: {CONFIG.EVIDENCE_CSV}")
        
        # Load CSV
        df = pd.read_csv(CONFIG.EVIDENCE_CSV)
        self.logger.info(f"✅ Loaded {len(df):,} raw evidence records from CSV")
        
        # Clean data
        cleaned_df, cleaning_stats = clean_evidence_data(
            df, 
            cleaning_level=self.cleaning_level,
            verbose=True
        )
        
        self.logger.info(f"📊 Cleaning Complete: {len(cleaned_df):,} records retained "
                        f"({cleaning_stats['retention_rate']:.1%})")
        
        return cleaned_df
    
    def _create_evidence_instances(self, df: pd.DataFrame) -> Dict[str, List[Evidence]]:
        """Create Evidence instances from DataFrame"""
        evidence_by_chart = {}
        
        for idx, row in df.iterrows():
            try:
                # Extract fields
                chart_id = str(row['CHRT_IMG_FILE_KEY_ID']).strip()
                text = str(row['EVIDENCE_TXT']).strip()
                
                # Normalize evidence text
                text = self._normalize_text(text)
                
                dx_code = str(row['DX_CD']).strip()
                dx_description = str(row['DX_DSC']).strip()
                page_number = int(row['CHRT_PAGE_NO'])
                
                # Create unique evidence ID based on location + text (NOT dx_code)
                # This ensures multi-label evidence (same text, different codes) share the same ID
                location_key = f"{chart_id}_{page_number}_{row['COORDINATE_VAL']}_{text}"
                text_hash = hashlib.md5(location_key.encode()).hexdigest()[:16]
                evidence_id = f"{chart_id}_p{page_number}_{text_hash}"
                
                # Create Evidence instance
                evidence = Evidence(
                    text=text,
                    dx_code=dx_code,
                    dx_description=dx_description,
                    page_number=page_number,
                    chart_id=chart_id,
                    evidence_id=evidence_id
                )
                
                # Add to chart's evidence list
                if chart_id not in evidence_by_chart:
                    evidence_by_chart[chart_id] = []
                evidence_by_chart[chart_id].append(evidence)
                
            except Exception as e:
                self.logger.debug(f"Failed to create Evidence from row {idx}: {e}")
                continue
        
        self.logger.info(f"Created Evidence objects for {len(evidence_by_chart)} charts")
        return evidence_by_chart
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for consistent matching"""
        # Collapse multiple whitespaces to single space
        text = ' '.join(text.split())
        
        # Normalize spaces around punctuation
        # Remove spaces before punctuation
        text = text.replace(' ,', ',').replace(' .', '.').replace(' )', ')').replace(' ]', ']')
        text = text.replace(' :', ':').replace(' ;', ';').replace(' !', '!').replace(' ?', '?')
        
        # Remove spaces after opening punctuation
        text = text.replace('( ', '(').replace('[ ', '[')
        
        # Ensure single space after punctuation (except at end)
        import re
        text = re.sub(r'([,;:])([^\s])', r'\1 \2', text)
        text = re.sub(r'([.!?])([A-Z])', r'\1 \2', text)
        
        return text
    
    def _print_dataset_info(self):
        """Print dataset information"""
        all_evidence = []
        for evidence_list in self.evidence_by_chart.values():
            all_evidence.extend(evidence_list)
        
        if not all_evidence:
            return
        
        stats = self.get_data_statistics()
        
        self.logger.info("📊 Dataset Info:")
        self.logger.info(f"   Total evidence records: {stats.total_evidence_records:,}")
        self.logger.info(f"   Unique charts: {stats.unique_charts:,}")
        self.logger.info(f"   Unique DX codes: {stats.unique_codes:,}")
        self.logger.info(f"   Avg evidence per chart: {stats.evidence_per_chart:.1f}")
        self.logger.info(f"   Avg evidence length: {stats.avg_evidence_length:.1f} chars")
        self.logger.info(f"   Page range: {stats.page_range[0]}-{stats.page_range[1]}")
    
    def get_evidence_for_chart(self, chart_id: str) -> List[Evidence]:
        """Get Evidence objects for chart"""
        if not self.loaded:
            raise ValueError("Evidence data not loaded. Call load_evidence_data() first.")
        return self.evidence_by_chart.get(chart_id, [])
    
    def get_all_chart_ids(self) -> List[str]:
        """Get all chart IDs"""
        if not self.loaded:
            raise ValueError("Evidence data not loaded. Call load_evidence_data() first.")
        return list(self.evidence_by_chart.keys())
    
    def get_data_statistics(self) -> DatasetInfo:
        """Get dataset statistics"""
        # Don't check self.loaded here since we're called during loading
        all_evidence = []
        for evidence_list in self.evidence_by_chart.values():
            all_evidence.extend(evidence_list)
        
        if not all_evidence:
            return DatasetInfo(0, 0, 0, 0.0, 0.0, (0, 0))
        
        return DatasetInfo(
            total_evidence_records=len(all_evidence),
            unique_charts=len(self.evidence_by_chart),
            unique_codes=len(set(ev.dx_code for ev in all_evidence)),
            evidence_per_chart=len(all_evidence) / len(self.evidence_by_chart),
            avg_evidence_length=sum(len(ev.text) for ev in all_evidence) / len(all_evidence),
            page_range=(
                min(ev.page_number for ev in all_evidence),
                max(ev.page_number for ev in all_evidence)
            )
        )
