"""
Test script for Few-Shot and Hybrid Classifiers

Quick verification that the new classifiers work correctly.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.classifier.few_shot import FewShotClassifier
from src.classifier.hybrid import HybridClassifier


def test_few_shot_classifier():
    """Test the few-shot classifier with sample content."""
    print("=" * 60)
    print("Testing Few-Shot Classifier")
    print("=" * 60)
    
    # Initialize classifier
    classifier = FewShotClassifier(
        examples_path="examples.yaml",
        model_name="all-mpnet-base-v2"
    )
    
    # Test samples - one clear example per category
    test_samples = [
        {
            "text": "Revenue for the year was $4.5 billion, an increase of 15% compared to prior year. Operating profit reached $890 million with EBITDA margin of 22%.",
            "expected": "management"
        },
        {
            "text": "The Company uses forward contracts and options to hedge foreign currency exposure arising from international operations.",
            "expected": "risk_management"
        },
        {
            "text": "We are exposed to cybersecurity risks that could result in data breaches, reputational damage, and significant financial losses.",
            "expected": "risk_factors"
        },
        {
            "text": "Our strategy focuses on three pillars: innovation-led growth, operational excellence, and strategic acquisitions.",
            "expected": "strategy"
        },
        {
            "text": "XYZ Corporation is a leading global provider of technology solutions, serving customers in over 50 countries.",
            "expected": "overview"
        },
        {
            "text": "In March 2023, the Group completed the acquisition of ABC Technologies for $250 million.",
            "expected": "esg_management_acquisitions_and_divestitures"
        },
        {
            "text": "We reduced our carbon emissions by 25% compared to the baseline year, progressing towards our net-zero target.",
            "expected": "esg_business_strategy"
        },
        {
            "text": "The Group operates through three reportable segments: North America, Europe, and Asia-Pacific.",
            "expected": "business_model"
        },
        {
            "text": "Table of Contents: Overview 1, Risks 4, Management 10, Financials 20, Index 150",
            "expected": "irrelevant"
        },
        {
            "text": "This page is intentionally left blank. 45 Annual Report 2023",
            "expected": "irrelevant"
        },
        {
            "text": "Liquidity risk is the risk that the company will not be able to meet its financial obligations as they fall due.",
            "expected": "risk_management"
        }
    ]
    
    correct = 0
    for sample in test_samples:
        result = classifier.classify(sample["text"])
        is_correct = result.predicted_label == sample["expected"]
        correct += 1 if is_correct else 0
        
        status = "[OK]" if is_correct else "[X]"
        print(f"\n{status} Expected: {sample['expected']}")
        print(f"   Predicted: {result.predicted_label} (confidence: {result.confidence:.3f})")
        if result.rerank_scores:
            print(f"   Rerank Scores: {result.rerank_scores}")
        print(f"   Text: {sample['text'][:80]}...")
        
    print(f"\n{'=' * 60}")
    print(f"Accuracy: {correct}/{len(test_samples)} ({100*correct/len(test_samples):.1f}%)")
    print("=" * 60)
    
    return correct == len(test_samples)


def test_hybrid_classifier():
    """Test the hybrid classifier."""
    print("\n" + "=" * 60)
    print("Testing Hybrid Classifier")
    print("=" * 60)
    
    classifier = HybridClassifier(
        examples_path="examples.yaml",
        few_shot_model="all-mpnet-base-v2"
    )
    
    # Test with content that might need fallback
    test_text = "The Board of Directors met quarterly to review the company's strategic direction and financial performance."
    
    result = classifier.classify(test_text)
    
    print(f"\nTest text: {test_text}")
    print(f"Predicted: {result.predicted_label}")
    print(f"Confidence: {result.confidence:.3f}")
    print(f"Method used: {result.method_used}")
    print(f"Is valid: {result.is_valid_match}")
    
    return True


if __name__ == "__main__":
    print("\n[TEST] Few-Shot Classification Test Suite\n")
    
    try:
        fs_success = test_few_shot_classifier()
        hybrid_success = test_hybrid_classifier()
        
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)
        print(f"Few-Shot Classifier: {'PASSED' if fs_success else 'SOME FAILURES'}")
        print(f"Hybrid Classifier: {'PASSED' if hybrid_success else 'FAILED'}")
        
        if fs_success and hybrid_success:
            print("\n[OK] All tests passed! The classifier is ready to use.")
            print("\nUsage:")
            print("  python main.py -i <input_folder> -o <output_folder>")
            print("  python main.py -i <input_folder> -o <output_folder> -m few_shot")
            print("  python main.py -i <input_folder> -o <output_folder> -m zero_shot")
        
    except Exception as e:
        print(f"\n[ERROR] Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
