"""Debug: Check why 'About TCS' is not being classified as overview"""
import sys
sys.path.insert(0, '.')

from src.parser.pdf_parser import extract_blocks, sort_blocks_by_reading_order, detect_headings, get_section_content
from src.classifier.few_shot import FewShotClassifier
from src.matcher import load_keywords_from_yaml, KeywordMatcher

PDF_PATH = r'C:\Users\shobh\Downloads\autoinput\annual-report-2024-2025.pdf'
EXAMPLES_PATH = 'examples.yaml'
KEYWORDS_PATH = 'keywords.yaml'

print("="*60)
print("Step 1: Extracting headings from PDF")
print("="*60)
blocks = extract_blocks(PDF_PATH)
sorted_blocks = sort_blocks_by_reading_order(blocks)
headings = detect_headings(sorted_blocks)

print(f"Total headings detected: {len(headings)}")

# Look for "About TCS" in headings
print("\n" + "="*60)
print("Step 2: Searching for 'About TCS' in headings (page 6 area)")
print("="*60)

about_heading = None
for i, h in enumerate(headings):
    # Check if heading contains "about" (case insensitive)
    if 'about' in h.text.lower():
        print(f"  Found 'about' heading: '{h.text}' on page {h.page_num}")
        if 'tcs' in h.text.lower():
            about_heading = h
            next_h = headings[i + 1] if i + 1 < len(headings) else None

# Also list headings around page 6
print("\nHeadings on pages 5-7:")
for h in headings:
    if 5 <= h.page_num <= 7:
        print(f"  Page {h.page_num}: '{h.text[:60]}...' " if len(h.text) > 60 else f"  Page {h.page_num}: '{h.text}'")

if about_heading:
    print(f"\n*** Found 'About TCS' heading: '{about_heading.text}' on page {about_heading.page_num} ***")
    
    # Step 3: Check keyword matching
    print("\n" + "="*60)
    print("Step 3: Checking keyword matching")
    print("="*60)
    keywords = load_keywords_from_yaml(KEYWORDS_PATH)
    matcher = KeywordMatcher(keywords)
    
    heading_matches = matcher.find_matches(about_heading.text)
    print(f"Keyword matches in heading '{about_heading.text}':")
    for m in heading_matches:
        print(f"  - {m.canonical}: synonym='{m.synonym_found}'")
    
    if not heading_matches:
        print("  *** NO KEYWORD MATCHES FOUND IN HEADING ***")
    
    # Step 4: Get section content and classify
    print("\n" + "="*60)
    print("Step 4: Classifying section content")
    print("="*60)
    
    content = get_section_content(sorted_blocks, about_heading, next_h)
    print(f"Section content ({len(content)} chars):")
    print("-" * 40)
    print(content[:400])
    print("-" * 40)
    
    classifier = FewShotClassifier(EXAMPLES_PATH)
    result = classifier.classify(content[:2000])
    
    print(f"\nPredicted label: {result.predicted_label}")
    print(f"Confidence: {result.confidence:.4f}")
    
    print("\nTop 5 category scores:")
    for cat, score in sorted(result.all_scores.items(), key=lambda x: -x[1])[:5]:
        print(f"  {cat:35} {score:.4f}")
    
    overview_score = result.all_scores.get('overview', 0)
    print(f"\n*** Overview score: {overview_score:.4f} ***")
    print(f"*** Would pass threshold 0.4? {overview_score >= 0.4} ***")
else:
    print("\n*** 'About TCS' heading NOT FOUND in detected headings! ***")
    print("This means the heading detection is missing it.")
