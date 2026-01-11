"""
Main Pipeline Script - Semantic Annual Report Labeling

Orchestrates the full workflow:
1. Parse PDF to detect headings
2. Extract section content for each heading
3. Search for keyword synonyms in sections
4. Validate matches with zero-shot classifier
5. Output structured results.json
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass, asdict

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.parser.pdf_parser import (
    extract_blocks, 
    sort_blocks_by_reading_order,
    detect_headings, 
    get_section_content,
    Heading
)
from src.matcher import (
    load_keywords_from_yaml,
    KeywordMatcher,
    get_canonical_labels
)
from src.classifier.zero_shot import (
    ZeroShotClassifier,
    get_human_readable_labels,
    clear_gpu_memory,
    reset_gpu
)


@dataclass
class LabeledSection:
    """A section that has been labeled with a topic."""
    text_block: str           # canonical topic name
    synonym_found: str        # the synonym that triggered the match
    page_number: int
    heading_text: str         # the heading of the section
    full_content: str         # heading-to-heading content
    confidence_score: float   # classifier confidence
    is_valid: bool           # whether confidence >= threshold


def _is_table_content(text: str, numeric_threshold: float = 0.4) -> bool:
    """
    Check if content is mostly tabular/numeric data.
    
    Tables typically have:
    - High ratio of numbers
    - Many short words (column values)
    - Repeating patterns
    
    Args:
        text: The section content
        numeric_threshold: Max ratio of numeric characters allowed
        
    Returns:
        True if content appears to be a table
    """
    import re
    
    if not text or len(text) < 20:
        return False
    
    # Count numeric characters (digits, currency symbols, decimals)
    numeric_chars = len(re.findall(r'[\d.,€$£¥%()]', text))
    numeric_ratio = numeric_chars / len(text)
    
    # If more than 40% of content is numeric, likely a table
    if numeric_ratio > numeric_threshold:
        return True
    
    # Check for many short "words" (typical of table cells)
    words = text.split()
    if words:
        avg_word_len = sum(len(w) for w in words) / len(words)
        short_word_ratio = sum(1 for w in words if len(w) <= 3) / len(words)
        
        # Tables often have many short entries and numbers
        if avg_word_len < 4 and short_word_ratio > 0.5:
            return True
    
    return False


def run_pipeline(
    pdf_path: str,
    keywords_path: str,
    output_path: str,
    confidence_threshold: float = 0.3,  # Lowered from 0.8 based on testing
    use_classifier: bool = True,
    max_content_length: int = 2000  # Limit content for classifier
) -> List[LabeledSection]:
    """
    Run the full labeling pipeline.
    
    Args:
        pdf_path: Path to the PDF file
        keywords_path: Path to keywords.yaml
        output_path: Path for output JSON
        confidence_threshold: Minimum confidence for valid match
        use_classifier: Whether to use zero-shot classifier for validation
        max_content_length: Maximum characters to send to classifier
        
    Returns:
        List of LabeledSection results
    """
    print(f"Processing: {pdf_path}")
    print("=" * 60)
    
    # Step 1: Load keywords
    print("\n[1/5] Loading keywords...")
    keywords = load_keywords_from_yaml(keywords_path)
    matcher = KeywordMatcher(keywords)
    canonical_labels = get_canonical_labels(keywords)
    print(f"  Loaded {len(keywords)} keyword categories")
    
    # Step 2: Parse PDF
    print("\n[2/5] Parsing PDF...")
    blocks = extract_blocks(pdf_path)
    sorted_blocks = sort_blocks_by_reading_order(blocks)
    headings = detect_headings(sorted_blocks)
    print(f"  Extracted {len(blocks)} text blocks")
    print(f"  Detected {len(headings)} headings")
    
    # Step 3: Initialize classifier (if enabled)
    classifier = None
    human_labels = None
    if use_classifier:
        print("\n[3/5] Initializing classifier...")
        classifier = ZeroShotClassifier(confidence_threshold=confidence_threshold)
        human_labels = list(get_human_readable_labels().values())
        label_map = dict(zip(human_labels, get_human_readable_labels().keys()))
    else:
        print("\n[3/5] Classifier disabled, skipping...")
    
    # Step 4: Process each heading section
    print("\n[4/5] Processing sections...")
    results: List[LabeledSection] = []
    
    for i, heading in enumerate(headings):
        # Get next heading for section boundary
        next_heading = headings[i + 1] if i + 1 < len(headings) else None
        
        # Extract section content
        section_content = get_section_content(sorted_blocks, heading, next_heading)
        
        # Skip if content is too short (likely just a heading)
        if len(section_content.strip()) < 50:
            continue
        
        # Check if content is mostly tabular/numeric (tables)
        if _is_table_content(section_content):
            continue
        
        # Search for keyword matches in heading text only (more precise)
        heading_matches = matcher.find_matches(heading.text)
        
        # Also check section content for matches
        content_matches = matcher.find_matches(section_content[:500])  # First 500 chars
        
        # Combine matches (prefer heading matches)
        all_matches = heading_matches + content_matches
        
        # Deduplicate by canonical name
        seen_canonicals = set()
        unique_matches = []
        for m in all_matches:
            if m.canonical not in seen_canonicals:
                seen_canonicals.add(m.canonical)
                unique_matches.append(m)
        
        for match in unique_matches:
            # Validate with classifier
            confidence = 1.0
            is_valid = True
            
            if classifier and human_labels:
                # Truncate content for classifier
                content_for_classifier = section_content[:max_content_length]
                
                result = classifier.classify(content_for_classifier, human_labels)
                
                # Get confidence for the matched canonical
                human_label = get_human_readable_labels().get(match.canonical, match.canonical)
                confidence = result.all_scores.get(human_label, 0.0)
                
                # Additional validation: check if classifier agrees OR if it's top prediction
                is_top_prediction = result.predicted_label == human_label
                is_valid = confidence >= confidence_threshold or (is_top_prediction and confidence >= 0.15)
            
            results.append(LabeledSection(
                text_block=match.canonical,
                synonym_found=match.synonym_found,
                page_number=heading.page_num,
                heading_text=heading.text,
                full_content=section_content[:max_content_length],  # Limit for JSON size
                confidence_score=round(confidence, 4),
                is_valid=is_valid
            ))
    
    # Step 5: Save results
    print(f"\n[5/5] Saving results...")
    
    # Convert to JSON-serializable format
    output_data = {
        "metadata": {
            "pdf_file": Path(pdf_path).name,
            "total_headings": len(headings),
            "total_matches": len(results),
            "valid_matches": sum(1 for r in results if r.is_valid),
            "confidence_threshold": confidence_threshold
        },
        "results": [asdict(r) for r in results]
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"  Saved {len(results)} matches to {output_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Total headings: {len(headings)}")
    print(f"  Total keyword matches: {len(results)}")
    print(f"  Valid matches (confidence >= {confidence_threshold}): {sum(1 for r in results if r.is_valid)}")
    
    if results:
        print("\n  Matches by category:")
        from collections import Counter
        category_counts = Counter(r.text_block for r in results if r.is_valid)
        for cat, count in category_counts.most_common():
            print(f"    {cat}: {count}")
    
    return results


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Process PDFs and extract labeled sections using semantic classification."
    )
    parser.add_argument(
        "--input-folder",
        "-i",
        type=str,
        help="Path to folder containing PDF files to process"
    )
    parser.add_argument(
        "--output-folder",
        "-o",
        type=str,
        help="Path to folder where output JSON files will be saved"
    )
    parser.add_argument(
        "--keywords",
        "-k",
        type=str,
        default=None,
        help="Path to keywords.yaml file (defaults to keywords.yaml in script directory)"
    )
    parser.add_argument(
        "--confidence-threshold",
        "-c",
        type=float,
        default=0.3,
        help="Confidence threshold for validation (default: 0.3)"
    )
    parser.add_argument(
        "--no-classifier",
        action="store_true",
        help="Disable zero-shot classifier validation"
    )
    
    args = parser.parse_args()
    
    # Default paths
    keywords_path = Path(args.keywords) if args.keywords else Path(__file__).parent / "keywords.yaml"
    
    # Check keywords file exists
    if not keywords_path.exists():
        print(f"Error: Keywords file not found: {keywords_path}")
        return 1
    
    # If input/output folders provided, process in batch mode
    if args.input_folder and args.output_folder:
        input_folder = Path(args.input_folder)
        output_folder = Path(args.output_folder)
        
        # Validate input folder
        if not input_folder.exists():
            print(f"Error: Input folder not found: {input_folder}")
            return 1
        
        if not input_folder.is_dir():
            print(f"Error: Input path is not a folder: {input_folder}")
            return 1
        
        # Create output folder if it doesn't exist
        output_folder.mkdir(parents=True, exist_ok=True)
        
        # Find all PDF files
        pdf_files = list(input_folder.glob("*.pdf")) + list(input_folder.glob("*.PDF"))
        
        if not pdf_files:
            print(f"Error: No PDF files found in: {input_folder}")
            return 1
        
        print(f"Found {len(pdf_files)} PDF files to process")
        print("=" * 60)
        
        # Process each PDF
        success_count = 0
        failed_files = []
        
        for pdf_path in pdf_files:
            # Generate output filename: filename_output.json
            output_filename = f"{pdf_path.stem}_output.json"
            output_path = output_folder / output_filename
            
            print(f"\n{'=' * 60}")
            print(f"Processing: {pdf_path.name}")
            print(f"Output: {output_filename}")
            print("=" * 60)
            
            try:
                run_pipeline(
                    pdf_path=str(pdf_path),
                    keywords_path=str(keywords_path),
                    output_path=str(output_path),
                    confidence_threshold=args.confidence_threshold,
                    use_classifier=not args.no_classifier
                )
                success_count += 1
            except Exception as e:
                error_str = str(e)
                print(f"Error processing {pdf_path.name}: {e}")
                
                # Check if it's a CUDA error
                if "CUDA" in error_str or "cuda" in error_str:
                    print("Clearing GPU memory and retrying...")
                    reset_gpu()
                    
                    # Retry on GPU after cleanup
                    try:
                        print(f"Retrying {pdf_path.name} on GPU...")
                        run_pipeline(
                            pdf_path=str(pdf_path),
                            keywords_path=str(keywords_path),
                            output_path=str(output_path),
                            confidence_threshold=args.confidence_threshold,
                            use_classifier=not args.no_classifier
                        )
                        success_count += 1
                        print(f"Successfully processed {pdf_path.name} on retry")
                    except Exception as retry_e:
                        print(f"Retry also failed: {retry_e}")
                        print(f"Skipping {pdf_path.name}")
                        failed_files.append(pdf_path.name)
                        reset_gpu()  # Clean up after failure
                else:
                    failed_files.append(pdf_path.name)
            
            # Clear GPU memory after each PDF to prevent accumulation
            clear_gpu_memory()
        
        # Final summary
        print("\n" + "=" * 60)
        print("BATCH PROCESSING COMPLETE")
        print("=" * 60)
        print(f"  Total PDFs: {len(pdf_files)}")
        print(f"  Successful: {success_count}")
        print(f"  Failed: {len(failed_files)}")
        
        if failed_files:
            print(f"\n  Failed files:")
            for f in failed_files:
                print(f"    - {f}")
        
        return 0 if not failed_files else 1
    
    # Single file mode (backward compatibility)
    pdf_path = Path(__file__).parent / "wipo_pub_rn2021_18e.pdf"
    output_path = Path(__file__).parent / "results.json"
    
    # Check PDF exists
    if not pdf_path.exists():
        print(f"Error: PDF not found: {pdf_path}")
        print("\nUsage for batch processing:")
        print("  python main.py --input-folder <path_to_pdfs> --output-folder <output_path>")
        return 1
    
    # Run pipeline on single file
    results = run_pipeline(
        pdf_path=str(pdf_path),
        keywords_path=str(keywords_path),
        output_path=str(output_path),
        confidence_threshold=args.confidence_threshold,
        use_classifier=not args.no_classifier
    )
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
