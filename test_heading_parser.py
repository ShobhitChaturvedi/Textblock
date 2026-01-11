"""
Test Script: PDF Heading Parser

This script tests the heading extraction functionality on a sample PDF.
Run with: python test_heading_parser.py
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.parser.pdf_parser import parse_pdf_headings, extract_blocks, detect_headings


def main():
    """Parse sample PDF and print detected headings."""
    
    # Sample PDF path
    pdf_path = Path(__file__).parent / "wipo_pub_rn2021_18e.pdf"
    
    if not pdf_path.exists():
        print(f"Error: Sample PDF not found at {pdf_path}")
        print("Please ensure 'wipo_pub_rn2021_18e.pdf' is in the project directory.")
        return 1
    
    print(f"Parsing PDF: {pdf_path.name}")
    print("=" * 60)
    
    # Extract and detect headings
    headings = parse_pdf_headings(str(pdf_path))
    
    print(f"\nFound {len(headings)} headings:\n")
    print(f"{'Page':<6} {'Level':<6} {'Bold':<6} {'Size':<8} {'Text'}")
    print("-" * 80)
    
    for h in headings[:50]:  # Limit to first 50 headings for readability
        bold_marker = "✓" if h.is_bold else ""
        # Truncate long headings
        text = h.text[:60] + "..." if len(h.text) > 60 else h.text
        print(f"{h.page_num:<6} {h.level:<6} {bold_marker:<6} {h.font_size:<8.1f} {text}")
    
    if len(headings) > 50:
        print(f"\n... and {len(headings) - 50} more headings")
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("Summary Statistics:")
    print(f"  Total headings detected: {len(headings)}")
    
    if headings:
        font_sizes = set(h.font_size for h in headings)
        print(f"  Unique font sizes: {sorted(font_sizes, reverse=True)}")
        
        bold_count = sum(1 for h in headings if h.is_bold)
        print(f"  Bold headings: {bold_count} ({100*bold_count/len(headings):.1f}%)")
        
        pages_with_headings = len(set(h.page_num for h in headings))
        print(f"  Pages with headings: {pages_with_headings}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
