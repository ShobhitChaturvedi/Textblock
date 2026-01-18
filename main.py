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
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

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
from src.classifier.hybrid import HybridClassifier
from src.classifier.few_shot import FewShotClassifier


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
    - Financial statement line items
    
    Args:
        text: The section content
        numeric_threshold: Max ratio of numeric characters allowed
        
    Returns:
        True if content appears to be a table
    """
    import re
    
    if not text or len(text) < 20:
        return False
    
    text_lower = text.lower()
    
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
    
    # Financial statement patterns (Cash Flow, Balance Sheet, Income Statement)
    financial_patterns = [
        'cash flows from', 'cash provided by', 'cash used in',
        'net income', 'net cash', 'operating activities',
        'investing activities', 'financing activities',
        'depreciation and amortization', 'stock-based compensation',
        'deferred income taxes', 'changes in operating assets',
        'accounts payable', 'accrued expenses', 'deferred revenue',
        'total assets', 'total liabilities', 'stockholders equity',
        'shares outstanding', 'earnings per share', 'basic and diluted'
    ]
    pattern_matches = sum(1 for p in financial_patterns if p in text_lower)
    if pattern_matches >= 3:  # Multiple financial line items = financial statement table
        return True
    
    return False


def process_single_pdf(
    pdf_path: str,
    keywords_path: str,
    output_path: str,
    confidence_threshold: float,
    use_classifier: bool,
    classifier_mode: str,
    examples_path: Optional[str],
    worker_id: int = 0
) -> Tuple[str, bool, Optional[str]]:
    """
    Process a single PDF file - designed to run in a separate process.
    
    Args:
        pdf_path: Path to the PDF file
        keywords_path: Path to keywords.yaml  
        output_path: Path for output JSON
        confidence_threshold: Minimum confidence for valid match
        use_classifier: Whether to use classifier
        classifier_mode: "hybrid", "few_shot", or "zero_shot"
        examples_path: Path to examples.yaml
        worker_id: Worker process ID for logging
        
    Returns:
        Tuple of (pdf_name, success, error_message)
    """
    pdf_name = Path(pdf_path).name
    
    try:
        # Run the pipeline
        run_pipeline(
            pdf_path=pdf_path,
            keywords_path=keywords_path,
            output_path=output_path,
            confidence_threshold=confidence_threshold,
            use_classifier=use_classifier,
            classifier_mode=classifier_mode,
            examples_path=examples_path
        )
        return (pdf_name, True, None)
        
    except Exception as e:
        error_msg = str(e)
        
        # Try to recover from CUDA errors
        if "CUDA" in error_msg or "cuda" in error_msg:
            try:
                reset_gpu()
                run_pipeline(
                    pdf_path=pdf_path,
                    keywords_path=keywords_path,
                    output_path=output_path,
                    confidence_threshold=confidence_threshold,
                    use_classifier=use_classifier,
                    classifier_mode=classifier_mode,
                    examples_path=examples_path
                )
                return (pdf_name, True, None)
            except Exception as retry_e:
                reset_gpu()
                return (pdf_name, False, f"CUDA retry failed: {retry_e}")
        
        return (pdf_name, False, error_msg)


def run_pipeline(
    pdf_path: str,
    keywords_path: str,
    output_path: str,
    confidence_threshold: float = 0.35,
    use_classifier: bool = True,
    max_content_length: int = 2000,  # Limit content for classifier
    classifier_mode: str = "hybrid",  # "hybrid", "few_shot", or "zero_shot"
    examples_path: str = None  # Path to examples.yaml for few-shot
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
    human_labels_map = None
    is_hybrid_or_fewshot = classifier_mode in ["hybrid", "few_shot"]
    
    if use_classifier:
        print(f"\n[3/5] Initializing {classifier_mode} classifier...")
        
        # Determine examples path
        if examples_path is None:
            examples_path = str(Path(keywords_path).parent / "examples.yaml")
        
        if classifier_mode == "hybrid":
            classifier = HybridClassifier(
                examples_path=examples_path,
                confidence_threshold=confidence_threshold
            )
        elif classifier_mode == "few_shot":
            classifier = FewShotClassifier(
                examples_path=examples_path,
                similarity_threshold=confidence_threshold
            )
        else:  # zero_shot
            classifier = ZeroShotClassifier(confidence_threshold=confidence_threshold)
            
        # Always prepare human-readable labels for validation/zero-shot
        human_labels_dict = get_human_readable_labels()
        human_labels_map = {v: k for k, v in human_labels_dict.items()}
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
        
        # Remove heading text from the start of content if it appears there
        # This helps the classifier focus on actual content, not the heading name
        heading_text_lower = heading.text.lower().strip()
        content_start = section_content.lower()[:len(heading_text_lower) + 20]  # Check start
        if content_start.startswith(heading_text_lower):
            section_content = section_content[len(heading.text):].strip()
        
        # Skip if content is too short (likely just a heading or noise)
        stripped_content = section_content.strip()
        if len(stripped_content) < 60:
            continue
        
        # Check if content is mostly tabular/numeric (tables)
        if _is_table_content(section_content, numeric_threshold=0.35): # Slightly stricter
            continue
        
        # Search for keyword matches in heading text only (more precise)
        heading_matches = matcher.find_matches(heading.text)
        
        # Also check section content for matches (but only for specific categories)
        content_matches = matcher.find_matches(section_content[:1000])  # Increased lookahead
        
        # Combine matches (prefer heading matches)
        all_matches = heading_matches + content_matches
        
        # Track which canonicals came from heading matches (for stricter validation of content-only matches)
        heading_match_canonicals = set(m.canonical for m in heading_matches)
        
        # Deduplicate and prioritize heading matches
        unique_matches = []
        seen_canonicals = set()
        for m in all_matches:
            if m.canonical not in seen_canonicals:
                seen_canonicals.add(m.canonical)
                unique_matches.append(m)
        
        # Skip sections with no keyword matches early (before classification)
        if not unique_matches:
            continue
        
        # Cache: classify this section ONCE, reuse result for all matches
        cached_result = None
        
        for match in unique_matches:
            # Validate with classifier
            confidence = 1.0
            is_valid = True
            
            # Additional heuristic: if it's "Note 1" etc., it MUST have high semantic confidence
            # because "Note 1" is very generic.
            is_generic_synonym = match.synonym_found.lower() in ["note 1", "note", "general", "overview"]
            
            if classifier:
                # Truncate content for classifier
                content_for_classifier = section_content[:max_content_length]
                
                if is_hybrid_or_fewshot:
                    # Use cached result if available, otherwise classify
                    if cached_result is None:
                        cached_result = classifier.classify(content_for_classifier)
                    result = cached_result
                    
                    # Check if predicted label matches the keyword match
                    category_score = result.all_scores.get(match.canonical, 0.0)
                    is_top_prediction = result.predicted_label == match.canonical
                    
                    # BALANCED VALIDATION:
                    # - For 'strategy': require strict classifier agreement (prevents "Strategic risks" → "strategy")
                    # - For other categories: allow if classifier is somewhat confident about this category
                    effective_threshold = confidence_threshold
                    if is_generic_synonym:
                        effective_threshold = max(0.6, confidence_threshold + 0.1)
                    
                    # Check if this match came from heading or content
                    is_heading_match = match.canonical in heading_match_canonicals
                    
                    # Special handling for 'strategy' - it's often confused with risk topics
                    if match.canonical == "strategy":
                        # STRICT: Must be TOP prediction for 'strategy'
                        is_valid = is_top_prediction and result.confidence >= effective_threshold
                        if not is_top_prediction:
                            print(f"  [REJECTED] 'strategy' in '{heading.text[:40]}...' - Classifier predicts '{result.predicted_label}' instead")
                    elif is_heading_match:
                        # HEADING MATCHES: Slightly lenient - accept if top prediction OR category has good score
                        is_valid = (is_top_prediction and result.confidence >= effective_threshold) or \
                                   (category_score >= 0.4)  # Raised from 0.3 to 0.4
                        
                        # Debug: show all overview matches
                        if match.canonical == "overview":
                            print(f"  [DEBUG-OVERVIEW] '{heading.text[:40]}' - Top:{result.predicted_label}, Conf:{result.confidence:.3f}, OverviewScore:{category_score:.3f}, Valid:{is_valid}")
                    else:
                        # CONTENT-ONLY MATCHES: STRICT - must have classifier agreement
                        is_valid = is_top_prediction and result.confidence >= effective_threshold
                        if not is_valid and match.canonical == "risk_factors":
                            print(f"  [REJECTED] Content-only 'risk_factors' in '{heading.text[:40]}...' - Classifier predicts '{result.predicted_label}' instead")
                    
                    # Use the classifier's confidence
                    confidence = result.confidence if is_top_prediction else category_score
                else:
                    # Zero-Shot: needs candidate labels (also use caching)
                    if cached_result is None:
                        candidate_human_labels = list(human_labels_map.keys())
                        cached_result = classifier.classify(content_for_classifier, candidate_human_labels)
                    result = cached_result
                    
                    # Get canonical label from human-readable prediction
                    predicted_canonical = human_labels_map.get(result.predicted_label)
                    
                    # Get confidence for the specific matched canonical
                    human_label = get_human_readable_labels().get(match.canonical, match.canonical)
                    category_score = result.all_scores.get(human_label, 0.0)
                    
                    is_top_prediction = predicted_canonical == match.canonical
                    
                    effective_threshold = confidence_threshold
                    if is_generic_synonym:
                        effective_threshold = max(0.8, confidence_threshold + 0.2)
                        
                    is_valid = (is_top_prediction and category_score >= effective_threshold) or \
                               category_score >= max(0.9, effective_threshold + 0.3)
                    
                    confidence = category_score
            
            if is_valid and match.canonical != "irrelevant":
                results.append(LabeledSection(
                    text_block=match.canonical,
                    synonym_found=match.synonym_found,
                    page_number=heading.page_num,
                    heading_text=heading.text,
                    full_content=section_content[:max_content_length],
                    confidence_score=round(float(confidence), 4),
                    is_valid=True
                ))
    
    # Show progress
    sections_with_matches = len([1 for h in headings if matcher.find_matches(h.text)])
    print(f"  Processed {len(headings)} headings, {sections_with_matches} had keyword matches")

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
        default=0.35,
        help="Confidence threshold for validation (default: 0.35)"
    )
    parser.add_argument(
        "--classifier-mode",
        "-m",
        type=str,
        choices=["hybrid", "few_shot", "zero_shot"],
        default="hybrid",
        help="Classifier mode: hybrid (default), few_shot, or zero_shot"
    )
    parser.add_argument(
        "--examples",
        "-e",
        type=str,
        default=None,
        help="Path to examples.yaml for few-shot classification (defaults to examples.yaml in script directory)"
    )
    parser.add_argument(
        "--no-classifier",
        action="store_true",
        help="Disable classifier validation"
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=1,
        help="Number of parallel workers for batch processing (default: 1, use -1 for auto)"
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
        
        # Determine number of workers
        num_workers = args.workers
        if num_workers == -1:
            # Auto-detect: use CPU count but cap at 4 for GPU-bound tasks
            num_workers = min(multiprocessing.cpu_count(), 4)
        elif num_workers < 1:
            num_workers = 1
            
        # Prepare job arguments
        jobs = []
        for pdf_path in pdf_files:
            output_filename = f"{pdf_path.stem}_output.json"
            output_path = output_folder / output_filename
            jobs.append({
                'pdf_path': str(pdf_path),
                'keywords_path': str(keywords_path),
                'output_path': str(output_path),
                'confidence_threshold': args.confidence_threshold,
                'use_classifier': not args.no_classifier,
                'classifier_mode': args.classifier_mode,
                'examples_path': args.examples
            })
        
        success_count = 0
        failed_files = []
        start_time = time.time()
        
        if num_workers == 1:
            # Sequential processing (original behavior)
            print(f"\nProcessing {len(jobs)} PDFs sequentially...")
            
            for i, job in enumerate(jobs):
                pdf_name = Path(job['pdf_path']).name
                print(f"\n[{i+1}/{len(jobs)}] Processing: {pdf_name}")
                
                result = process_single_pdf(
                    pdf_path=job['pdf_path'],
                    keywords_path=job['keywords_path'],
                    output_path=job['output_path'],
                    confidence_threshold=job['confidence_threshold'],
                    use_classifier=job['use_classifier'],
                    classifier_mode=job['classifier_mode'],
                    examples_path=job['examples_path'],
                    worker_id=0
                )
                
                pdf_name, success, error = result
                if success:
                    success_count += 1
                    print(f"  [OK] {pdf_name}")
                else:
                    failed_files.append((pdf_name, error))
                    print(f"  [FAILED] {pdf_name}: {error}")
                
                # Clear GPU memory after each PDF
                clear_gpu_memory()
        else:
            # Parallel processing
            print(f"\nProcessing {len(jobs)} PDFs with {num_workers} parallel workers...")
            print("Note: GPU memory is shared across workers; reduce workers if you see OOM errors.")
            
            # Use ThreadPoolExecutor for GPU-based tasks (ProcessPool would duplicate GPU memory)
            from concurrent.futures import ThreadPoolExecutor
            
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                # Submit all jobs
                future_to_job = {}
                for i, job in enumerate(jobs):
                    future = executor.submit(
                        process_single_pdf,
                        pdf_path=job['pdf_path'],
                        keywords_path=job['keywords_path'],
                        output_path=job['output_path'],
                        confidence_threshold=job['confidence_threshold'],
                        use_classifier=job['use_classifier'],
                        classifier_mode=job['classifier_mode'],
                        examples_path=job['examples_path'],
                        worker_id=i % num_workers
                    )
                    future_to_job[future] = job['pdf_path']
                
                # Process results as they complete
                completed = 0
                for future in as_completed(future_to_job):
                    completed += 1
                    pdf_path = future_to_job[future]
                    pdf_name = Path(pdf_path).name
                    
                    try:
                        result_name, success, error = future.result()
                        if success:
                            success_count += 1
                            print(f"  [{completed}/{len(jobs)}] [OK] {result_name}")
                        else:
                            failed_files.append((result_name, error))
                            print(f"  [{completed}/{len(jobs)}] [FAILED] {result_name}: {error}")
                    except Exception as e:
                        failed_files.append((pdf_name, str(e)))
                        print(f"  [{completed}/{len(jobs)}] [ERROR] {pdf_name}: {e}")
        
        elapsed_time = time.time() - start_time
        
        # Final summary
        print("\n" + "=" * 60)
        print("BATCH PROCESSING COMPLETE")
        print("=" * 60)
        print(f"  Total PDFs: {len(pdf_files)}")
        print(f"  Successful: {success_count}")
        print(f"  Failed: {len(failed_files)}")
        print(f"  Total time: {elapsed_time:.1f}s")
        print(f"  Avg per PDF: {elapsed_time/len(pdf_files):.1f}s")
        if num_workers > 1:
            print(f"  Workers used: {num_workers}")
        
        if failed_files:
            print(f"\n  Failed files:")
            for f, err in failed_files:
                print(f"    - {f}: {err[:50]}...")
        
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
        use_classifier=not args.no_classifier,
        classifier_mode=args.classifier_mode,
        examples_path=args.examples
    )
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
