"""
hOCR Parser - Extract paragraphs, words, and bounding boxes from hOCR documents
"""

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup


@dataclass
class Word:
    """Word with bounding box coordinates"""
    text: str
    bbox: Tuple[int, int, int, int]
    confidence: float = 1.0
    word_index: int = 0


@dataclass
class Paragraph:
    """Paragraph with words and metadata"""
    para_id: str
    words: List[Word]
    text: str
    page_number: int
    bbox: Optional[Tuple[int, int, int, int]] = None
    
    def get_word_range_bbox(self, start_idx: int, end_idx: int) -> Tuple[int, int, int, int]:
        """Get bounding box for a range of words"""
        if not self.words or start_idx >= len(self.words):
            return (0, 0, 0, 0)
        
        end_idx = min(end_idx, len(self.words))
        words_in_range = self.words[start_idx:end_idx]
        
        if not words_in_range:
            return (0, 0, 0, 0)
        
        x1 = min(w.bbox[0] for w in words_in_range)
        y1 = min(w.bbox[1] for w in words_in_range)
        x2 = max(w.bbox[2] for w in words_in_range)
        y2 = max(w.bbox[3] for w in words_in_range)
        
        return (x1, y1, x2, y2)


@dataclass
class PageStructure:
    """Page structure with paragraphs and dimensions"""
    page_number: int
    paragraphs: List[Paragraph]
    page_width: int
    page_height: int


class BBoxExtractor:
    """Extract bounding boxes from hOCR"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def extract_bbox(self, title: str) -> Optional[Tuple[int, int, int, int]]:
        """Extract bbox from title attribute"""
        bbox_match = re.search(r'bbox\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)', title)
        if bbox_match:
            return tuple(map(int, bbox_match.groups()))
        return None
    
    def extract_page_dimensions(self, title: str) -> Optional[Tuple[int, int]]:
        """Extract page dimensions"""
        bbox_match = re.search(r'bbox\s+\d+\s+\d+\s+(\d+)\s+(\d+)', title)
        if bbox_match:
            return (int(bbox_match.group(1)), int(bbox_match.group(2)))
        return None


class WordExtractor:
    """Extract words with coordinates"""
    
    def __init__(self):
        self.bbox_extractor = BBoxExtractor()
        self.logger = logging.getLogger(__name__)
    
    def extract_words_from_element(self, element) -> List[Word]:
        """Extract words with coordinates from element"""
        words = []
        word_elements = element.find_all('span', class_='ocrx_word')
        
        for word_idx, word_elem in enumerate(word_elements):
            word = self._parse_word_element(word_elem, word_idx)
            if word:
                words.append(word)
        
        return words
    
    def _parse_word_element(self, word_span, word_idx: int) -> Optional[Word]:
        """Parse single word element"""
        word_text = word_span.get_text().strip()
        if not word_text:
            return None
        
        title = word_span.get('title', '')
        
        # Extract confidence
        conf_match = re.search(r'x_wconf (\d+)', title)
        confidence = int(conf_match.group(1)) if conf_match else 100
        confidence = confidence / 100.0
        
        # Skip very low confidence
        if confidence < 0.30:
            return None
        
        # Extract bbox
        bbox = self.bbox_extractor.extract_bbox(title)
        if not bbox:
            bbox = (0, 0, 0, 0)
        
        return Word(
            text=word_text,
            bbox=bbox,
            confidence=confidence,
            word_index=word_idx
        )


class HOCRParser:
    """Parse hOCR documents"""
    
    def __init__(self):
        self.word_extractor = WordExtractor()
        self.bbox_extractor = BBoxExtractor()
        self.logger = logging.getLogger(__name__)
    
    def parse_hocr(self, hocr_content: str) -> Dict[int, PageStructure]:
        """Parse hOCR content into page structures"""
        try:
            pages_structure = self._extract_all_pages(hocr_content)
            
            if pages_structure:
                total_pages = len(pages_structure)
                total_paragraphs = sum(len(ps.paragraphs) for ps in pages_structure.values())
                total_words = sum(len(p.words) for ps in pages_structure.values() for p in ps.paragraphs)
                
                self.logger.info(f"Extracted {total_pages} pages, {total_paragraphs} paragraphs, {total_words} words")
            
            return pages_structure
            
        except Exception as e:
            self.logger.error(f"Failed to parse hOCR: {e}")
            raise

    def extract_paragraphs_from_hocr(self, hocr_content: str, chart_id: str) -> Dict[int, PageStructure]:
        """
        Extract paragraphs from hOCR content.
        
        Alias for parse_hocr() with chart_id parameter for compatibility.
        
        Args:
            hocr_content: hOCR HTML content
            chart_id: Chart identifier (for logging)
        
        Returns:
            Dictionary mapping page numbers to PageStructure objects
        """
        self.logger.debug(f"Extracting paragraphs from hOCR for chart: {chart_id}")
        return self.parse_hocr(hocr_content)
    
    def _extract_all_pages(self, hocr_content: str) -> Dict[int, PageStructure]:
        """Extract all pages"""
        pages_structure = {}
        
        page_pattern = r'<page(\d+)>(.*?)</page\d+>'
        page_matches = re.finditer(page_pattern, hocr_content, re.DOTALL)
        
        for match in page_matches:
            page_number = int(match.group(1))
            page_content = match.group(2)
            
            page_soup = BeautifulSoup(page_content, 'html.parser')
            page_div = page_soup.find('div', class_='ocr_page')
            
            if not page_div:
                self.logger.warning(f"No ocr_page div found in page {page_number}")
                continue
            
            page_structure = self._extract_page_structure(page_div, page_number)
            
            if page_structure.paragraphs:
                pages_structure[page_number] = page_structure
        
        return pages_structure
    
    def _extract_page_structure(self, page_elem, page_number: int) -> PageStructure:
        """Extract paragraphs and dimensions from page"""
        
        # Get page dimensions
        page_title = page_elem.get('title', '')
        page_dims = self.bbox_extractor.extract_page_dimensions(page_title)
        
        if page_dims:
            page_width, page_height = page_dims
        else:
            page_width, page_height = 2550, 3300
        
        page_structure = PageStructure(
            page_number=page_number,
            paragraphs=[],
            page_width=page_width,
            page_height=page_height
        )
        
        # Find paragraphs
        para_elements = page_elem.find_all('p', class_='ocr_par')
        
        if not para_elements:
            carea_elements = page_elem.find_all('div', class_='ocr_carea')
            for carea in carea_elements:
                carea_paras = carea.find_all('p', class_='ocr_par')
                para_elements.extend(carea_paras)
                
                if not carea_paras:
                    words = self.word_extractor.extract_words_from_element(carea)
                    if words:
                        carea_id = carea.get('id', f'page_{page_number}_carea_{len(page_structure.paragraphs)}')
                        text = ' '.join([w.text for w in words])
                        text = self._normalize_text(text)
                        
                        carea_bbox = self._calculate_bbox_from_words(words)
                        
                        paragraph = Paragraph(
                            para_id=f"{carea_id}_para_0",
                            words=words,
                            text=text,
                            page_number=page_number,
                            bbox=carea_bbox
                        )
                        page_structure.paragraphs.append(paragraph)
        
        # Process paragraphs
        for para_idx, para_elem in enumerate(para_elements):
            paragraph = self._extract_paragraph(para_elem, page_number, para_idx)
            if paragraph and paragraph.words:
                page_structure.paragraphs.append(paragraph)
        
        return page_structure
    
    def _extract_paragraph(self, para_elem, page_number: int, para_idx: int) -> Optional[Paragraph]:
        """Extract paragraph with words"""
        
        para_id = para_elem.get('id', f'page_{page_number}_para_{para_idx}')
        
        para_title = para_elem.get('title', '')
        para_bbox = self.bbox_extractor.extract_bbox(para_title)
        
        words = self.word_extractor.extract_words_from_element(para_elem)
        
        if words:
            text = ' '.join([w.text for w in words])
            text = self._normalize_text(text)
            
            if not para_bbox:
                para_bbox = self._calculate_bbox_from_words(words)
            
            return Paragraph(
                para_id=para_id,
                words=words,
                text=text,
                page_number=page_number,
                bbox=para_bbox
            )
        
        return None
    
    def _calculate_bbox_from_words(self, words: List[Word]) -> Optional[Tuple[int, int, int, int]]:
        """Calculate bounding box from words"""
        if not words:
            return None
        
        valid_bboxes = [w.bbox for w in words if w.bbox != (0, 0, 0, 0)]
        
        if not valid_bboxes:
            return None
        
        x1 = min(bbox[0] for bbox in valid_bboxes)
        y1 = min(bbox[1] for bbox in valid_bboxes)
        x2 = max(bbox[2] for bbox in valid_bboxes)
        y2 = max(bbox[3] for bbox in valid_bboxes)
        
        return (x1, y1, x2, y2)
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text"""
        text = ' '.join(text.split())
        text = text.replace(' ,', ',').replace(' .', '.').replace(' )', ')').replace(' ]', ']')
        text = text.replace(' :', ':').replace(' ;', ';').replace(' !', '!').replace(' ?', '?')
        text = text.replace('( ', '(').replace('[ ', '[')
        text = re.sub(r'([,;:])([^\s])', r'\1 \2', text)
        text = re.sub(r'([.!?])([A-Z])', r'\1 \2', text)
        return text
