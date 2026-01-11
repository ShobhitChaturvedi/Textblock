"""
PDF Parser Module - Layout-Aware Heading Detection

Uses PyMuPDF to extract text blocks with font metadata and detect
headings based on font size and weight heuristics.
"""

import fitz  # PyMuPDF
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class TextBlock:
    """Represents a text block extracted from a PDF page."""
    text: str
    page_num: int
    bbox: Tuple[float, float, float, float]  # (x0, y0, x1, y1)
    font_size: float
    font_name: str
    is_bold: bool
    
    @property
    def x0(self) -> float:
        return self.bbox[0]
    
    @property
    def y0(self) -> float:
        return self.bbox[1]
    
    @property
    def x1(self) -> float:
        return self.bbox[2]
    
    @property
    def y1(self) -> float:
        return self.bbox[3]


@dataclass
class Heading:
    """Represents a detected heading in the PDF."""
    text: str
    page_num: int
    font_size: float
    is_bold: bool
    level: int  # 1 = largest, 2 = second largest, etc.
    bbox: Tuple[float, float, float, float]


def extract_blocks(pdf_path: str) -> List[TextBlock]:
    """
    Extract all text blocks from a PDF with font metadata.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        List of TextBlock objects with font information
    """
    blocks = []
    
    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            # Get text blocks with detailed information
            dict_blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
            
            for block in dict_blocks.get("blocks", []):
                if block.get("type") != 0:  # Skip non-text blocks (images, etc.)
                    continue
                    
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue
                            
                        font_name = span.get("font", "")
                        font_size = span.get("size", 0)
                        flags = span.get("flags", 0)
                        
                        # Check if bold (bit 4 in flags, or font name contains "Bold")
                        is_bold = bool(flags & 16) or "bold" in font_name.lower()
                        
                        blocks.append(TextBlock(
                            text=text,
                            page_num=page_num,
                            bbox=tuple(span.get("bbox", (0, 0, 0, 0))),
                            font_size=font_size,
                            font_name=font_name,
                            is_bold=is_bold
                        ))
    
    return blocks


def _get_column_for_block(block: TextBlock, page_width: float, num_columns: int = 2) -> int:
    """
    Determine which column a block belongs to based on its x-coordinate.
    
    Args:
        block: The text block
        page_width: Width of the page
        num_columns: Number of columns to consider
        
    Returns:
        Column index (0-based)
    """
    column_width = page_width / num_columns
    return int(block.x0 / column_width)


def sort_blocks_by_reading_order(blocks: List[TextBlock], page_width: float = 612) -> List[TextBlock]:
    """
    Sort blocks in reading order, handling multi-column layouts.
    
    Sorts by: page number, then column, then y-position.
    
    Args:
        blocks: List of text blocks
        page_width: Width of the page (default: 612 = letter size)
        
    Returns:
        Sorted list of text blocks
    """
    def sort_key(block: TextBlock) -> Tuple[int, int, float, float]:
        column = _get_column_for_block(block, page_width)
        return (block.page_num, column, block.y0, block.x0)
    
    return sorted(blocks, key=sort_key)


def _is_valid_heading_text(text: str) -> bool:
    """
    Check if text is a valid heading (not noise).
    
    Filters out:
    - Text shorter than 3 characters
    - Text that's mostly dots (TOC entries)
    - Pure numbers (page numbers)
    - Text that's just punctuation
    - Roman numerals with colons (II:, III:, IV:)
    - List markers like (i), (ii), (iii), (a), (b)
    - Single common words that are TOC fragments
    """
    import re
    
    text = text.strip()
    
    # Too short
    if len(text) < 3:
        return False
    
    # Mostly dots (TOC entries like "Introduction ............")
    dot_ratio = text.count('.') / len(text)
    if dot_ratio > 0.3:
        return False
    
    # Pure numbers (page numbers)
    if text.isdigit():
        return False
    
    # Just punctuation or whitespace
    if re.match(r'^[\s\W]+$', text):
        return False
    
    # Roman numerals with optional colon (I:, II:, III:, IV:, V:, VI:, etc.)
    if re.match(r'^[IVXLCDM]+:?$', text, re.IGNORECASE):
        return False
    
    # List markers like (i), (ii), (iii), (a), (b), (1), (2)
    if re.match(r'^\([ivxlcdm]+\)$', text, re.IGNORECASE):
        return False
    if re.match(r'^\([a-z]\)$', text, re.IGNORECASE):
        return False
    if re.match(r'^\(\d+\)$', text):
        return False
    
    # Single common words that are TOC fragments (not real headings)
    common_fragments = {
        'and', 'the', 'of', 'to', 'for', 'in', 'on', 'at', 'by',
        'financial', 'statement', 'statements', 'notes', 'report',
        'discussion', 'analysis', 'page', 'table', 'figure',
        'section', 'part', 'chapter', 'annex', 'appendix'
    }
    # Only filter if it's a single word AND matches common fragments
    words = text.split()
    if len(words) == 1 and text.lower() in common_fragments:
        return False
    
    return True


def detect_headings(
    blocks: List[TextBlock],
    min_font_size_ratio: float = 1.2,
    require_bold: bool = False,
    min_text_length: int = 3
) -> List[Heading]:
    """
    Detect headings from text blocks based on font characteristics.
    
    Headings are identified by:
    1. Being larger than the median font size (by at least 20%)
    2. Optionally being bold
    3. Being relatively short (less than 200 characters)
    4. Not being noise (TOC dots, page numbers, single chars)
    
    Args:
        blocks: List of text blocks from extract_blocks()
        min_font_size_ratio: Minimum ratio vs median font size to be a heading (default 1.2 = 20% larger)
        require_bold: If True, only bold text can be headings
        min_text_length: Minimum text length to be considered a heading
        
    Returns:
        List of Heading objects, sorted by reading order
    """
    if not blocks:
        return []
    
    # Calculate median font size (body text baseline)
    font_sizes = [b.font_size for b in blocks if b.font_size > 0]
    if not font_sizes:
        return []
    
    sorted_sizes = sorted(font_sizes)
    median_size = sorted_sizes[len(sorted_sizes) // 2]
    
    # Find unique font sizes above median for heading level detection
    heading_sizes = sorted(set(s for s in font_sizes if s >= median_size * min_font_size_ratio), reverse=True)
    size_to_level = {size: i + 1 for i, size in enumerate(heading_sizes)}
    
    headings = []
    for block in blocks:
        text = block.text.strip()
        
        # Skip invalid heading text (noise filtering)
        if not _is_valid_heading_text(text):
            continue
        
        # Skip if too long (likely body text)
        if len(text) > 200:
            continue
        
        # Skip if too short
        if len(text) < min_text_length:
            continue
            
        # Skip if not meeting size requirement
        if block.font_size < median_size * min_font_size_ratio:
            continue
            
        # Skip if requiring bold and not bold
        if require_bold and not block.is_bold:
            continue
        
        level = size_to_level.get(block.font_size, len(heading_sizes))
        
        headings.append(Heading(
            text=text,
            page_num=block.page_num,
            font_size=block.font_size,
            is_bold=block.is_bold,
            level=level,
            bbox=block.bbox
        ))
    
    # Sort by reading order
    def sort_key(h: Heading) -> Tuple[int, float, float]:
        return (h.page_num, h.bbox[1], h.bbox[0])  # page, y0, x0
    
    return sorted(headings, key=sort_key)


def get_section_content(
    blocks: List[TextBlock],
    heading: Heading,
    next_heading: Optional[Heading] = None
) -> str:
    """
    Extract all text content from a heading to the next heading.
    
    Args:
        blocks: List of all text blocks
        heading: The starting heading
        next_heading: The ending heading (exclusive), or None for end of document
        
    Returns:
        Concatenated text content of the section
    """
    section_blocks = []
    
    for block in blocks:
        # Skip blocks before our heading
        if block.page_num < heading.page_num:
            continue
        if block.page_num == heading.page_num and block.y0 < heading.bbox[1]:
            continue
            
        # Stop at next heading
        if next_heading:
            if block.page_num > next_heading.page_num:
                break
            if block.page_num == next_heading.page_num and block.y0 >= next_heading.bbox[1]:
                break
        
        section_blocks.append(block)
    
    return " ".join(b.text for b in section_blocks)


def parse_pdf_headings(pdf_path: str) -> List[Heading]:
    """
    Main entry point: Parse a PDF and return detected headings.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        List of detected Heading objects
    """
    blocks = extract_blocks(pdf_path)
    sorted_blocks = sort_blocks_by_reading_order(blocks)
    headings = detect_headings(sorted_blocks)
    return headings
