"""Debug: Find ALL text blocks on page 6 and show their heading scores"""
import sys
sys.path.insert(0, '.')

from src.parser.pdf_parser import (
    extract_blocks, sort_blocks_by_reading_order, 
    _calculate_heading_score, _is_valid_heading_text
)
import statistics

PDF_PATH = r'C:\Users\shobh\Downloads\autoinput\annual-report-2024-2025.pdf'

print("="*60)
print("Step 1: Extracting ALL text blocks from PDF")
print("="*60)
blocks = extract_blocks(PDF_PATH)

# Calculate median font size
font_sizes = [b.font_size for b in blocks if b.font_size > 0]
median_font_size = statistics.median(font_sizes) if font_sizes else 12.0
print(f"Median font size: {median_font_size}")

print("\n" + "="*60)
print("Step 2: ALL text blocks on pages 5-7 with their heading scores")
print("="*60)

for b in blocks:
    if 5 <= b.page_num <= 7:
        score = _calculate_heading_score(b, median_font_size)
        is_valid = _is_valid_heading_text(b.text)
        # Look for "About" specifically
        highlight = " <<<< ABOUT!" if 'about' in b.text.lower() else ""
        print(f"Page {b.page_num} | Score={score:2d} | Valid={is_valid:5} | Bold={b.is_bold:5} | Size={b.font_size:5.1f} | '{b.text[:60]}'...{highlight}" if len(b.text) > 60 else f"Page {b.page_num} | Score={score:2d} | Valid={is_valid:5} | Bold={b.is_bold:5} | Size={b.font_size:5.1f} | '{b.text}'{highlight}")

print("\n" + "="*60)
print("Step 3: Looking for 'About TCS' specifically anywhere in PDF")
print("="*60)
for b in blocks:
    if 'about tcs' in b.text.lower() or (b.text.lower().startswith('about') and len(b.text) < 50):
        score = _calculate_heading_score(b, median_font_size)
        is_valid = _is_valid_heading_text(b.text)
        print(f"\nFound 'About' text on page {b.page_num}:")
        print(f"  Text: '{b.text}'")
        print(f"  Font size: {b.font_size}")
        print(f"  Is Bold: {b.is_bold}")
        print(f"  Heading Score: {score} (need >=3 to be detected)")
        print(f"  Is Valid Text: {is_valid}")
