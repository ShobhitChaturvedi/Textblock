"""Quick test to view detected headings"""
import sys
sys.path.insert(0, '.')

from src.parser.pdf_parser import extract_blocks, sort_blocks_by_reading_order, detect_headings

pdf_path = r'C:\Users\shobh\Downloads\autoinput\Netflix-10-K-01272025.pdf'

print("Extracting blocks...")
blocks = extract_blocks(pdf_path)
print(f"Extracted {len(blocks)} blocks")

sorted_blocks = sort_blocks_by_reading_order(blocks)
headings = detect_headings(sorted_blocks)

print(f"\nTotal headings detected: {len(headings)}")
print("\nFirst 30 headings:")
print("-" * 80)
for h in headings[:30]:
    print(f"Pg {h.page_num:2d}: {h.text[:75]}")
