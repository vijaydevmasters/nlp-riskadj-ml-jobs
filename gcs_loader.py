"""
GCS hOCR Loading Services

Service-oriented architecture for loading hOCR files from Google Cloud Storage.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set

from google.cloud import storage
from tqdm import tqdm

from config import CONFIG


@dataclass
class ChartAvailability:
    """Chart availability results data model"""
    evidence_charts: int
    gcs_charts: int
    available_charts: int
    match_rate: float
    available_chart_ids: List[str]
    missing_chart_ids: List[str] = None  # charts in evidence but NOT found in GCS

    def __post_init__(self):
        if self.missing_chart_ids is None:
            self.missing_chart_ids = []


@dataclass
class FileDownloadResult:
    """File download results data model"""
    success: bool
    content: Optional[str] = None
    local_path: Optional[str] = None
    error_message: str = ""


class BlobScanner:
    """Service for scanning GCS blobs"""
    
    def __init__(self, bucket):
        self.bucket = bucket
        self.logger = logging.getLogger(__name__)
    
    def scan_hocr_files(self, prefix: str) -> Set[str]:
        """Scan GCS bucket for hOCR files"""
        chart_ids = set()
        
        try:
            blobs = self.bucket.list_blobs(prefix=prefix)
            
            for blob in blobs:
                if blob.name.endswith('_hocr.txt'):
                    chart_id = self._extract_chart_id(blob.name)
                    if chart_id:
                        chart_ids.add(chart_id)
        
        except Exception as e:
            self.logger.warning(f"Error scanning GCS blobs: {e}")
        
        return chart_ids
    
    def _extract_chart_id(self, blob_name: str) -> Optional[str]:
        """Extract chart ID from blob name"""
        filename = os.path.basename(blob_name)
        if filename.endswith('_hocr.txt'):
            return filename[:-9]  # Remove '_hocr.txt'
        return None


class FileDownloader:
    """Service for downloading files from GCS"""
    
    def __init__(self, bucket, temp_dir: str):
        self.bucket = bucket
        self.temp_dir = temp_dir
        os.makedirs(temp_dir, exist_ok=True)
        self.logger = logging.getLogger(__name__)
    
    def download_file_by_search(self, chart_id: str, prefix: str) -> FileDownloadResult:
        """Download file by searching for chart ID"""
        blob_path = self._find_blob_path(chart_id, prefix)
        if not blob_path:
            return FileDownloadResult(
                success=False, 
                error_message=f"hOCR file not found in GCS for chart {chart_id}"
            )
        
        return self.download_file_by_path(blob_path, chart_id)
    
    def download_file_by_path(self, blob_path: str, chart_id: str = None) -> FileDownloadResult:
        """Download file by direct blob path"""
        try:
            blob = self.bucket.blob(blob_path)
            
            if not chart_id:
                chart_id = self._extract_chart_id_from_path(blob_path)
            
            local_filename = f"{chart_id}_hocr.txt"
            local_path = os.path.join(self.temp_dir, local_filename)
            
            blob.download_to_filename(local_path)
            
            return FileDownloadResult(
                success=True,
                local_path=local_path
            )
            
        except Exception as e:
            return FileDownloadResult(
                success=False,
                error_message=f"Download failed for {chart_id}: {str(e)}"
            )
    
    def _find_blob_path(self, chart_id: str, prefix: str) -> Optional[str]:
        """Find blob path for chart ID"""
        target_filename = f"{chart_id}_hocr.txt"
        
        try:
            blobs = self.bucket.list_blobs(prefix=prefix)
            
            for blob in blobs:
                if blob.name.endswith(target_filename):
                    return blob.name
        except Exception as e:
            self.logger.warning(f"Error searching for blob {target_filename}: {e}")
        
        return None
    
    def _extract_chart_id_from_path(self, blob_path: str) -> str:
        """Extract chart ID from blob path"""
        filename = os.path.basename(blob_path)
        if filename.endswith('_hocr.txt'):
            return filename[:-9]
        return filename


class FileReader:
    """Service for reading downloaded files"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def read_file_content(self, local_path: str) -> FileDownloadResult:
        """Read file content with encoding fallback"""
        try:
            # Try UTF-8 first
            try:
                with open(local_path, 'r', encoding='utf-8') as f:
                    content = f.read()
            except UnicodeDecodeError:
                # Fallback to latin-1
                with open(local_path, 'r', encoding='latin-1') as f:
                    content = f.read()
            
            return FileDownloadResult(
                success=True,
                content=content,
                local_path=local_path
            )
            
        except Exception as e:
            return FileDownloadResult(
                success=False,
                error_message=f"Failed to read file: {str(e)}"
            )


class FileCleanup:
    """Service for cleaning up temporary files"""
    
    def __init__(self, temp_dir: str):
        self.temp_dir = temp_dir
        self.logger = logging.getLogger(__name__)
    
    def delete_file(self, chart_id: str) -> None:
        """Delete temporary file for chart"""
        local_filename = f"{chart_id}_hocr.txt"
        local_path = os.path.join(self.temp_dir, local_filename)
        
        try:
            if os.path.exists(local_path):
                os.remove(local_path)
        except Exception as e:
            self.logger.warning(f"Error deleting {local_path}: {e}")


class ChartValidator:
    """Service for validating chart availability"""
    
    def __init__(self, blob_scanner: BlobScanner):
        self.blob_scanner = blob_scanner
        self.logger = logging.getLogger(__name__)
    
    def get_available_charts(self, evidence_chart_ids: List[str], prefix: str) -> ChartAvailability:
        """Get charts available in both evidence and GCS"""
        self.logger.info(f"🔍 Checking {len(evidence_chart_ids):,} evidence charts against GCS...")
        
        gcs_chart_ids = self.blob_scanner.scan_hocr_files(prefix)
        
        evidence_set = set(evidence_chart_ids)
        available_chart_ids = list(evidence_set & gcs_chart_ids)
        missing_chart_ids = list(evidence_set - gcs_chart_ids)
        
        match_rate = len(available_chart_ids) / len(evidence_chart_ids) if evidence_chart_ids else 0.0
        
        result = ChartAvailability(
            evidence_charts=len(evidence_chart_ids),
            gcs_charts=len(gcs_chart_ids),
            available_charts=len(available_chart_ids),
            match_rate=match_rate,
            available_chart_ids=available_chart_ids,
            missing_chart_ids=missing_chart_ids
        )
        
        self.logger.info("📊 Chart Availability Results:")
        self.logger.info(f"   Evidence charts (in CSV): {result.evidence_charts:,}")
        self.logger.info(f"   GCS hOCR files found:     {result.gcs_charts:,}")
        self.logger.info(f"   Available for processing: {result.available_charts:,}")
        self.logger.info(f"   Missing from GCS:         {len(missing_chart_ids):,}")
        self.logger.info(f"   Match rate:               {result.match_rate:.1%}")
        
        if result.match_rate < 0.5:
            self.logger.warning("   ⚠️  Low match rate - check GCS hOCR file availability")
        
        return result


class GCSConnectionManager:
    """Service for managing GCS connections"""
    
    def __init__(self, bucket_name: str):
        self.bucket_name = bucket_name
        self.client = None
        self.bucket = None
        self.logger = logging.getLogger(__name__)
    
    def initialize_connection(self) -> bool:
        """Initialize GCS connection"""
        try:
            self.client = storage.Client()
            self.bucket = self.client.bucket(self.bucket_name)
            
            # Test connection
            _ = self.bucket.exists()
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to connect to GCS bucket '{self.bucket_name}': {e}")
            return False
    
    def get_bucket(self):
        """Get bucket instance"""
        return self.bucket
    
    def close_connection(self) -> None:
        """Close GCS connection"""
        if self.client:
            self.client.close()
            self.client = None
            self.bucket = None


class GCSHOCRLoader:
    """Main GCS hOCR loader orchestrator"""
    
    def __init__(self, bucket_name: str):
        self.bucket_name = bucket_name
        self.temp_dir = os.path.join(CONFIG.TEMP_DIR, "hocr_files")
        self.logger = logging.getLogger(__name__)
        
        # Initialize services
        self.connection_manager = GCSConnectionManager(bucket_name)
        
        if not self.connection_manager.initialize_connection():
            raise RuntimeError(f"Failed to initialize GCS connection to bucket: {bucket_name}")
        
        self.bucket = self.connection_manager.get_bucket()
        
        # Initialize other services
        self.blob_scanner = BlobScanner(self.bucket)
        self.file_downloader = FileDownloader(self.bucket, self.temp_dir)
        self.file_reader = FileReader()
        self.file_cleanup = FileCleanup(self.temp_dir)
        self.chart_validator = ChartValidator(self.blob_scanner)
    
    def get_hocr_content(self, file_key_id: str) -> Optional[str]:
        """Get hOCR content by chart ID"""
        
        download_result = self.file_downloader.download_file_by_search(
            file_key_id, CONFIG.GCS_HOCR_PREFIX
        )
        
        if not download_result.success:
            self.logger.warning(download_result.error_message)
            return None
        
        read_result = self.file_reader.read_file_content(download_result.local_path)
        
        if not read_result.success:
            self.logger.warning(read_result.error_message)
            return None
        
        if not self._validate_hocr_content(read_result.content, file_key_id):
            return None
        
        return read_result.content
    
    def _validate_hocr_content(self, content: str, chart_id: str) -> bool:
        """Validate hOCR content"""
        if not content or len(content.strip()) < 100:
            self.logger.warning(f"Empty or too short hOCR content for chart {chart_id}")
            return False
        
        required_elements = ['ocr_page', 'ocrx_word']
        for element in required_elements:
            if element not in content:
                self.logger.warning(f"Missing required hOCR element '{element}' in chart {chart_id}")
                return False
        
        return True
    
    def get_hocr_content_from_path(self, blob_path: str) -> Optional[str]:
        """Get hOCR content directly from specific GCS blob path"""
        chart_id = self._extract_chart_id_from_path(blob_path)
        
        download_result = self.file_downloader.download_file_by_path(blob_path, chart_id)
        
        if not download_result.success:
            return None
        
        read_result = self.file_reader.read_file_content(download_result.local_path)
        
        if not read_result.success:
            return None
        
        return read_result.content
    
    def delete_hocr_file(self, file_key_id: str) -> None:
        """Delete downloaded hOCR file"""
        self.file_cleanup.delete_file(file_key_id)
    
    def get_available_charts(self, evidence_chart_ids: List[str]) -> ChartAvailability:
        """Get charts available in both evidence and GCS.
        
        Returns the full ChartAvailability object which includes:
          - available_chart_ids: charts present in both evidence CSV and GCS
          - missing_chart_ids:   charts in evidence CSV but NOT found in GCS
          - evidence_charts:     total unique charts in evidence CSV
          - gcs_charts:          total hOCR files found in GCS
        """
        return self.chart_validator.get_available_charts(
            evidence_chart_ids, CONFIG.GCS_HOCR_PREFIX
        )
    
    def _extract_chart_id_from_path(self, blob_path: str) -> str:
        """Extract chart ID from blob path"""
        filename = os.path.basename(blob_path)
        if filename.endswith('_hocr.txt'):
            return filename[:-9]
        return filename
    
    def __del__(self):
        """Cleanup on deletion"""
        if hasattr(self, 'connection_manager'):
            self.connection_manager.close_connection()


def get_validated_chart_list(evidence_loader, gcs_loader: GCSHOCRLoader, 
                           target_count: int = None,
                           availability_out: dict = None) -> List[str]:
    """Get validated chart list for dataset creation.
    
    Args:
        evidence_loader: Loaded EvidenceDataLoader instance
        gcs_loader: GCSHOCRLoader instance
        target_count: Maximum number of charts to return (None = all available)
        availability_out: Optional dict; if provided, it will be populated with:
            - 'missing_from_gcs'     : List[str] - chart IDs in evidence CSV but not in GCS
            - 'evidence_chart_count' : int        - total unique charts in evidence CSV
            - 'gcs_chart_count'      : int        - total hOCR files found in GCS
    
    Returns:
        List of chart IDs ready for processing
    """
    logger = logging.getLogger(__name__)
    logger.info(f"DEBUG: get_validated_chart_list called with target_count={target_count}")
    
    evidence_chart_ids = evidence_loader.get_all_chart_ids()
    logger.info(f"📋 Evidence data contains {len(evidence_chart_ids):,} unique chart IDs")
    
    chart_availability = gcs_loader.get_available_charts(evidence_chart_ids)
    available_charts = chart_availability.available_chart_ids
    
    # Populate caller-supplied stats dict if requested
    if availability_out is not None:
        availability_out['missing_from_gcs'] = chart_availability.missing_chart_ids
        availability_out['evidence_chart_count'] = chart_availability.evidence_charts
        availability_out['gcs_chart_count'] = chart_availability.gcs_charts
    
    if not available_charts:
        logger.error("❌ No charts available for processing")
        return []
    
    if target_count and len(available_charts) > target_count:
        selected_charts = available_charts[:target_count]
        logger.info(f"🎯 Selected {len(selected_charts):,} charts from {len(available_charts):,} available")
    else:
        selected_charts = available_charts
        if target_count and len(selected_charts) < target_count:
            logger.warning(f"⚠️  Only {len(selected_charts):,} charts available (target was {target_count:,})")
        else:
            logger.info(f"✅ Selected all {len(selected_charts):,} available charts")
    
    logger.info("🔧 Charts ready for page-aware spatial containment algorithm")
    logger.info(f"DEBUG: Returning {len(selected_charts)} charts")
    return selected_charts
