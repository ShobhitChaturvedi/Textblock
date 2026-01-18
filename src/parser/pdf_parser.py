"""
PDF Parser Module - Layout-Aware Heading Detection

Uses PyMuPDF to extract text blocks with font metadata and detect
headings based on font size and weight heuristics.
"""

import fitz  # PyMuPDF
import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Tuple, Set


@dataclass
class TextBlock:
    """Represents a text block extracted from a PDF page."""
    text: str
    page_num: int
    bbox: Tuple[float, float, float, float]  # (x0, y0, x1, y1)
    font_size: float
    font_name: str
    is_bold: bool
    is_italic: bool = False  # New: support for italic detection
    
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
    is_italic: bool = False  # New: support for italic detection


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
                        
                        # Check if italic (bit 1 in flags, or font name contains "Italic" or "Oblique")
                        is_italic = bool(flags & 2) or "italic" in font_name.lower() or "oblique" in font_name.lower()
                        
                        blocks.append(TextBlock(
                            text=text,
                            page_num=page_num,
                            bbox=tuple(span.get("bbox", (0, 0, 0, 0))),
                            font_size=font_size,
                            font_name=font_name,
                            is_bold=is_bold,
                            is_italic=is_italic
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
    
    # Parenthetical metadata like "(PCAOB ID: 42)" or "(continued)"
    if re.match(r'^\([^)]+\)$', text):
        return False
    
    # INDEX page headings like "INDEX TO FINANCIAL STATEMENTS"
    if 'index to' in text.lower():
        return False
    
    return True


def _detect_repetitive_headers(blocks: List[TextBlock], min_occurrences: int = 3) -> Set[str]:
    """
    Detect text that appears on multiple pages (likely page headers/footers).
    
    Args:
        blocks: List of text blocks
        min_occurrences: Minimum times text must appear to be considered repetitive
        
    Returns:
        Set of repetitive text strings to filter out
    """
    # Count how many different pages each text appears on
    text_to_pages = {}
    for block in blocks:
        text = block.text.strip().lower()
        if len(text) < 3 or len(text) > 100:  # Skip very short or very long text
            continue
        if text not in text_to_pages:
            text_to_pages[text] = set()
        text_to_pages[text].add(block.page_num)
    
    # Text appearing on 3+ different pages is likely a header/footer
    repetitive = set()
    for text, pages in text_to_pages.items():
        if len(pages) >= min_occurrences:
            repetitive.add(text)
    
    return repetitive


def _is_toc_or_index_page(blocks: List[TextBlock], page_num: int) -> bool:
    """
    Check if a page is likely a table of contents or index page.
    
    TOC pages typically have:
    - Many dots (page number leaders like ......... 45)
    - Heading text like "TABLE OF CONTENTS" as the main heading
    - High ratio of short entries with page numbers
    
    STRICT version to avoid false positives on SEC filings.
    
    Args:
        blocks: All text blocks
        page_num: Page number to check
        
    Returns:
        True if the page appears to be TOC/index
    """
    page_blocks = [b for b in blocks if b.page_num == page_num]
    if not page_blocks:
        return False
    
    page_text = " ".join(b.text for b in page_blocks).lower()
    
    # STRICT: Only mark as TOC if "table of contents" appears as a MAIN heading
    # (not just a repeated header at top of page)
    # Check if a block with "table of contents" is bold or large
    is_toc_heading_page = False
    for b in page_blocks:
        text_lower = b.text.lower().strip()
        if text_lower in ['table of contents', 'contents'] and b.is_bold:
            is_toc_heading_page = True
            break
    
    # Count dot sequences (TOC leaders like "Chapter 1 .......... 5")
    dot_sequences = len(re.findall(r'\.{5,}', page_text))  # Require at least 5 dots
    
    # STRICT: Only mark as TOC if we have BOTH the heading AND many dot leaders
    if is_toc_heading_page and dot_sequences >= 3:
        return True
    
    # If there are MANY dot sequences (10+), it's definitely TOC
    if dot_sequences >= 10:
        return True
    
    return False


def _is_in_header_footer_zone(block: TextBlock, page_height: float = 792) -> bool:
    """
    Check if a block is in the typical header/footer zone of a page.
    
    Args:
        block: Text block to check
        page_height: Height of the page (default: letter size)
        
    Returns:
        True if block is in header (top 8%) or footer (bottom 8%) zone
    """
    header_zone = page_height * 0.08  # Top 8%
    footer_zone = page_height * 0.92  # Bottom 8%
    
    return block.y0 < header_zone or block.y1 > footer_zone


def _is_likely_table_content(text: str) -> bool:
    """
    Check if text appears to be from a table (numeric data, short cells).
    
    Args:
        text: Text to check
        
    Returns:
        True if text appears to be table content
    """
    if not text or len(text) < 5:
        return False
    
    # High numeric ratio
    numeric_chars = len(re.findall(r'[\d.,€$£¥%()\-]', text))
    if len(text) > 0 and numeric_chars / len(text) > 0.5:
        return True
    
    # Currency patterns
    if re.search(r'[€$£¥]\s*[\d,]+', text):
        words = text.split()
        if len(words) <= 3:  # Short currency values = table cell
            return True
    
    # Percentage patterns alone
    if re.match(r'^[\d.,]+\s*%$', text.strip()):
        return True
    
    # Year ranges or fiscal years
    if re.match(r'^(FY)?\s*20\d{2}(/\d{2})?$', text.strip(), re.IGNORECASE):
        return True
    
    return False


def _calculate_heading_score(
    block: TextBlock,
    median_font_size: float,
    min_font_size_ratio: float = 1.15
) -> int:
    """
    Calculate a heading score based on multiple signals.
    
    Signals and weights:
    - Bold text: +3
    - ALL CAPS: +2
    - Short line (<100 chars): +2
    - Numbered prefix (Item 1, Section 2, PART I): +2
    - Font size > median: +1
    - Known SEC heading patterns: +2
    
    Args:
        block: Text block to score
        median_font_size: Median font size of all blocks
        min_font_size_ratio: Font size ratio threshold
        
    Returns:
        Heading score (higher = more likely a heading)
    """
    text = block.text.strip()
    score = 0
    
    # Signal 1: Bold text (+3)
    if block.is_bold:
        score += 3
    
    # Signal 2: ALL CAPS (+2)
    alpha_chars = [c for c in text if c.isalpha()]
    if alpha_chars and all(c.isupper() for c in alpha_chars):
        score += 2
    
    # Signal 3: Short line - likely not a paragraph (+2)
    if len(text) < 100:
        score += 2
    
    # Signal 4: Numbered prefix patterns (+2)
    numbered_patterns = [
        r'^Item\s+\d+[A-Z]?\.?\s*[-–—]?',      # Item 1, Item 1A, Item 1.
        r'^ITEM\s+\d+[A-Z]?\.?\s*[-–—]?',      # ITEM 1, ITEM 1A
        r'^Section\s+\d+',                      # Section 1, Section 2
        r'^SECTION\s+\d+',                      # SECTION 1
        r'^\d+\.\s+[A-Z]',                      # 1. Title, 2. Summary
        r'^[IVX]+\.\s+',                        # I. First, II. Second
        r'^Part\s+[IVX\d]+',                    # Part I, Part 1
        r'^PART\s+[IVX\d]+',                    # PART I, PART 1
        r'^Note\s+\d+',                         # Note 1, Note 2
        r'^NOTE\s+\d+',                         # NOTE 1, NOTE 2
    ]
    for pattern in numbered_patterns:
        if re.match(pattern, text, re.IGNORECASE):
            score += 2
            break
    
    # Signal 5: Font size larger than median (+1)
    if block.font_size >= median_font_size * min_font_size_ratio:
        score += 1
    
    # Signal 6: Known SEC filing heading patterns (+2)
    sec_patterns = [
        r'^PART\s+[IVX]+\s*[-–—:]?',                    # PART I, PART II
        r'^SIGNATURES?\s*$',                             # SIGNATURES
        r'^FINANCIAL\s+STATEMENTS',                      # FINANCIAL STATEMENTS
        r'^NOTES?\s+TO\s+(CONSOLIDATED\s+)?FINANCIAL',   # Notes to Financial
        r'^MANAGEMENT.S\s+DISCUSSION',                   # Management's Discussion
        r'^RISK\s+FACTORS',                              # RISK FACTORS
        r'^FORWARD.LOOKING\s+STATEMENTS',                # Forward-Looking
        r'^BUSINESS\s*$',                                # BUSINESS
        r'^PROPERTIES\s*$',                              # PROPERTIES
        r'^LEGAL\s+PROCEEDINGS',                         # LEGAL PROCEEDINGS
        r'^EXECUTIVE\s+(OFFICERS|COMPENSATION)',         # Executive Officers
        r'^SELECTED\s+FINANCIAL',                        # Selected Financial Data
        r'^QUANTITATIVE.*DISCLOSURES',                   # Market Risk Disclosures
        r'^CONTROLS?\s+AND\s+PROCEDURES',                # Controls and Procedures
        r'^DIRECTORS.*GOVERNANCE',                       # Directors, Governance
        r'^EXHIBITS?\s*(AND\s+)?',                       # Exhibits
    ]
    for pattern in sec_patterns:
        if re.match(pattern, text, re.IGNORECASE):
            score += 2
            break
    
    return score


def detect_headings(
    blocks: List[TextBlock],
    min_font_size_ratio: float = 1.15,
    require_bold: bool = False,
    min_text_length: int = 3,
    filter_repetitive: bool = True,
    filter_toc_pages: bool = True,
    filter_header_footer: bool = True,
    heading_score_threshold: int = 3
) -> List[Heading]:
    """
    Detect headings from text blocks using multi-signal scoring.
    
    Signals: Bold (+3), ALL CAPS (+2), Short line (+2), Numbered prefix (+2),
    Font size > median (+1), SEC patterns (+2). Threshold: 3.
    
    Args:
        blocks: List of text blocks from extract_blocks()
        min_font_size_ratio: Minimum ratio vs median font size for font signal
        require_bold: If True, only bold text can be headings
        min_text_length: Minimum text length to be considered a heading
        filter_repetitive: If True, filter out text that repeats across many pages
        filter_toc_pages: If True, skip headings on TOC/index pages
        filter_header_footer: If True, skip blocks in header/footer zones
        heading_score_threshold: Minimum score to qualify as heading (default: 3)
        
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
    
    # Detect repetitive headers/footers
    repetitive_texts = set()
    if filter_repetitive:
        repetitive_texts = _detect_repetitive_headers(blocks, min_occurrences=3)
    
    # Detect TOC/index pages
    toc_pages = set()
    if filter_toc_pages:
        all_pages = set(b.page_num for b in blocks)
        for page_num in all_pages:
            if _is_toc_or_index_page(blocks, page_num):
                toc_pages.add(page_num)
    
    headings = []
    for block in blocks:
        text = block.text.strip()
        
        # Skip blocks on TOC/index pages
        if block.page_num in toc_pages:
            continue
        
        # Skip repetitive page headers/footers
        if text.lower() in repetitive_texts:
            continue
        
        # Skip table content
        if _is_likely_table_content(text):
            continue
        
        # Skip invalid heading text (noise filtering)
        if not _is_valid_heading_text(text):
            continue
        
        # Skip if too long (likely body text)
        if len(text) > 200:
            continue
        
        # Skip if too short
        if len(text) < min_text_length:
            continue
        
        # Calculate heading score using multi-signal approach
        score = _calculate_heading_score(block, median_size, min_font_size_ratio)
        
        # Skip blocks in header/footer zones ONLY if they have LOW scores
        # High-scoring headings (>=5) can be at the top of a page (e.g., "About TCS")
        if filter_header_footer and _is_in_header_footer_zone(block):
            if score < 5:  # Only filter low-scoring items in header/footer zones
                continue
        
        # Skip if score below threshold
        if score < heading_score_threshold:
            continue
            
        # Skip if requiring bold and not bold
        if require_bold and not block.is_bold:
            continue
        
        level = size_to_level.get(block.font_size, len(heading_sizes) + 1)
        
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
    next_heading: Optional[Heading] = None,
    filter_tables: bool = True,
    filter_header_footer: bool = True
) -> str:
    """
    Extract text content from a heading to the next heading.
    
    Filters out:
    - Table content (numeric data)
    - Header/footer zones
    - Very short text fragments
    
    Args:
        blocks: List of all text blocks
        heading: The starting heading
        next_heading: The ending heading (exclusive), or None for end of document
        filter_tables: If True, filter out table-like content
        filter_header_footer: If True, filter out header/footer zones
        
    Returns:
        Concatenated text content of the section (paragraphs only)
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
        
        # Filter out header/footer zones
        if filter_header_footer and _is_in_header_footer_zone(block):
            continue
        
        # Filter out table content
        if filter_tables and _is_likely_table_content(block.text):
            continue
        
        # Skip very short fragments (likely table cells or noise)
        if len(block.text.strip()) < 10:
            continue
        
        section_blocks.append(block)
    
    # Join with spaces, collapse multiple spaces
    content = " ".join(b.text for b in section_blocks)
    content = re.sub(r'\s+', ' ', content).strip()
    
    return content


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
