"""
Shared Utilities

Common utilities to reduce code duplication across the pipeline.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional


class JSONLReader:
    """Service for reading JSONL files with error handling"""
    
    def __init__(self, file_path: str, encoding: str = 'utf-8'):
        self.file_path = file_path
        self.encoding = encoding
        self.logger = logging.getLogger(__name__)
    
    def read_records(self) -> Generator[Dict, None, None]:
        """Read records from JSONL file"""
        if not Path(self.file_path).exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")
        
        with open(self.file_path, 'r', encoding=self.encoding) as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield json.loads(line.strip())
                    except json.JSONDecodeError as e:
                        self.logger.warning(f"Invalid JSON on line {line_num} in {self.file_path}: {e}")
                        continue
    
    def read_all_records(self) -> List[Dict]:
        """Read all records into a list"""
        return list(self.read_records())
    
    def count_records(self) -> int:
        """Count records without loading all into memory"""
        return sum(1 for _ in self.read_records())


class JSONLWriter:
    """Service for writing JSONL files"""
    
    def __init__(self, file_path: str, encoding: str = 'utf-8'):
        self.file_path = file_path
        self.encoding = encoding
        self.records_written = 0
        self.logger = logging.getLogger(__name__)
        
        # Ensure directory exists
        Path(self.file_path).parent.mkdir(parents=True, exist_ok=True)
    
    def write_record(self, record: Dict) -> None:
        """Write single record to JSONL file"""
        with open(self.file_path, 'a', encoding=self.encoding) as f:
            f.write(json.dumps(record) + '\n')
        self.records_written += 1
    
    def write_records(self, records: List[Dict]) -> None:
        """Write multiple records to JSONL file"""
        with open(self.file_path, 'a', encoding=self.encoding) as f:
            for record in records:
                f.write(json.dumps(record) + '\n')
                self.records_written += 1
    
    def get_records_count(self) -> int:
        """Get number of records written"""
        return self.records_written


class StatsCollector:
    """Base class for statistics collection"""
    
    def __init__(self):
        self.stats = {}
        self.logger = logging.getLogger(__name__)
    
    def increment(self, key: str, value: int = 1) -> None:
        """Increment a statistic"""
        if key not in self.stats:
            self.stats[key] = 0
        self.stats[key] += value
    
    def set(self, key: str, value: Any) -> None:
        """Set a statistic value"""
        self.stats[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a statistic value"""
        return self.stats.get(key, default)
    
    def get_all(self) -> Dict:
        """Get all statistics"""
        return self.stats.copy()
    
    def merge(self, other_stats: Dict) -> None:
        """Merge statistics from another source"""
        for key, value in other_stats.items():
            if isinstance(value, (int, float)):
                self.increment(key, value)
            else:
                self.set(key, value)


class FileValidator:
    """Service for file validation"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def validate_file_exists(self, file_path: str) -> bool:
        """Check if file exists"""
        exists = Path(file_path).exists()
        if not exists:
            self.logger.error(f"File not found: {file_path}")
        return exists
    
    def validate_file_not_empty(self, file_path: str) -> bool:
        """Check if file is not empty"""
        if not self.validate_file_exists(file_path):
            return False
        
        size = Path(file_path).stat().st_size
        if size == 0:
            self.logger.error(f"File is empty: {file_path}")
            return False
        
        return True
    
    def get_file_info(self, file_path: str) -> Dict:
        """Get file information"""
        path = Path(file_path)
        if not path.exists():
            return {'exists': False}
        
        stats = path.stat()
        return {
            'exists': True,
            'size_bytes': stats.st_size,
            'size_mb': stats.st_size / (1024 * 1024),
            'modified': stats.st_mtime,
            'path': str(path.absolute())
        }


class ErrorHandler:
    """Service for standardized error handling"""
    
    def __init__(self, context: str = ""):
        self.context = context
        self.logger = logging.getLogger(__name__)
    
    def handle_error(self, error: Exception, item_id: str = None, fatal: bool = False) -> None:
        """Handle an error with consistent logging"""
        error_msg = f"{self.context}: {str(error)}"
        if item_id:
            error_msg = f"{error_msg} (item: {item_id})"
        
        if fatal:
            self.logger.error(f"❌ FATAL: {error_msg}")
            raise error
        else:
            self.logger.warning(f"⚠️  {error_msg}")
    
    def log_and_continue(self, error: Exception, item_id: str = None) -> None:
        """Log error and continue processing"""
        self.handle_error(error, item_id, fatal=False)
    
    def log_and_raise(self, error: Exception, item_id: str = None) -> None:
        """Log error and re-raise"""
        self.handle_error(error, item_id, fatal=True)


class ProgressReporter:
    """Service for progress reporting"""
    
    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.description = description
        self.current = 0
        self.logger = logging.getLogger(__name__)
    
    def update(self, increment: int = 1) -> None:
        """Update progress"""
        self.current += increment
        if self.current % max(1, self.total // 20) == 0:  # Report every 5%
            percentage = (self.current / self.total) * 100
            self.logger.info(f"   {self.description}: {self.current:,}/{self.total:,} ({percentage:.1f}%)")
    
    def complete(self) -> None:
        """Mark as complete"""
        self.logger.info(f"   ✅ {self.description} complete: {self.total:,} items")


class DirectoryManager:
    """Service for directory management"""
    
    @staticmethod
    def create_directory(directory: str) -> Path:
        """Create directory if it doesn't exist"""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @staticmethod
    def cleanup_directory(directory: str, pattern: str = "*") -> None:
        """Clean up files in directory matching pattern"""
        path = Path(directory)
        if path.exists():
            for file_path in path.glob(pattern):
                if file_path.is_file():
                    file_path.unlink(missing_ok=True)
    
    @staticmethod
    def get_files(directory: str, pattern: str = "*") -> List[Path]:
        """Get files in directory matching pattern"""
        path = Path(directory)
        if not path.exists():
            return []
        return list(path.glob(pattern))
