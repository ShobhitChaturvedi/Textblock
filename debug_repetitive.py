"""Debug: Check if 'About TCS' is filtered by repetitive header detection"""
import sys
sys.path.insert(0, '.')

from src.parser.pdf_parser import (
    extract_blocks, _detect_repetitive_headers, _is_in_header_footer_zone
)

PDF_PATH = r'C:\Users\shobh\Downloads\autoinput\annual-report-2024-2025.pdf'

print("="*60)
print("Step 1: Detecting repetitive headers")
print("="*60)
blocks = extract_blocks(PDF_PATH)

repetitive = _detect_repetitive_headers(blocks, min_occurrences=3)
print(f"Found {len(repetitive)} repetitive texts that will be filtered")

# Check for "about tcs"
if 'about tcs' in repetitive:
    print("\n*** 'about tcs' IS in the repetitive list - THIS IS WHY IT'S FILTERED! ***")
else:
    print("\n'about tcs' is NOT in the repetitive list")

# Show some examples of what IS repetitive
print("\nSample repetitive texts (filtered out):")
for text in list(repetitive)[:20]:
    print(f"  '{text}'")

# Check header/footer zone
print("\n" + "="*60)
print("Step 2: Check header/footer zone for 'About TCS' on page 6")
print("="*60)

for b in blocks:
    if 'about tcs' in b.text.lower() and b.page_num == 6 and b.font_size > 20:
        in_hf = _is_in_header_footer_zone(b)
        print(f"'About TCS' block on page 6:")
        print(f"  y0={b.bbox[1]:.1f}, y1={b.bbox[3]:.1f}")
        print(f"  In header/footer zone: {in_hf}")
