"""Debug: Test classifier on 'Description of Business' section"""
import sys
sys.path.insert(0, '.')

from src.parser.pdf_parser import extract_blocks, sort_blocks_by_reading_order, detect_headings, get_section_content
from src.classifier.few_shot import FewShotClassifier

PDF_PATH = r'C:\Users\shobh\Downloads\autoinput\Netflix-10-K-01272025.pdf'
EXAMPLES_PATH = 'examples.yaml'

print("="*60)
print("Getting 'Description of Business' section content")
print("="*60)
blocks = extract_blocks(PDF_PATH)
sorted_blocks = sort_blocks_by_reading_order(blocks)
headings = detect_headings(sorted_blocks)

# Find the Description of Business heading and the next heading
dob_heading = None
next_heading = None
for i, h in enumerate(headings):
    if 'description of business' in h.text.lower():
        dob_heading = h
        if i + 1 < len(headings):
            next_heading = headings[i + 1]
        break

if not dob_heading:
    print("ERROR: Could not find 'Description of Business' heading!")
    exit()

print(f"Found heading: '{dob_heading.text}' on page {dob_heading.page_num}")
print(f"Next heading: '{next_heading.text if next_heading else 'None'}'")

# Get section content
content = get_section_content(sorted_blocks, dob_heading, next_heading)
print(f"\nSection content ({len(content)} chars):")
print("-" * 60)
print(content[:600])
print("-" * 60)

print("\n" + "="*60)
print("Classifying with Few-Shot classifier")
print("="*60)
classifier = FewShotClassifier(EXAMPLES_PATH)
result = classifier.classify(content[:2000])  # Truncate like main.py does

print(f"\nPredicted label: {result.predicted_label}")
print(f"Confidence: {result.confidence:.4f}")
print(f"Is valid (threshold 0.35): {result.confidence >= 0.35}")

print("\nAll category scores:")
for cat, score in sorted(result.all_scores.items(), key=lambda x: -x[1])[:8]:
    print(f"  {cat:35} {score:.4f}")

print("\nSimilar examples found:")
for label, text, score in result.similar_examples[:3]:
    print(f"  [{label}] score={score:.3f} '{text[:50]}...'")

# Check specifically for 'overview' score
overview_score = result.all_scores.get('overview', 0)
print(f"\n*** Overview score: {overview_score:.4f} ***")
print(f"*** Is 'overview' the top prediction? {result.predicted_label == 'overview'} ***")
