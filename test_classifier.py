"""
Test Script: Zero-Shot Classifier

Tests the classifier module with sample texts against the 14 canonical labels.
Run with: python test_classifier.py
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.classifier.zero_shot import ZeroShotClassifier, DEFAULT_LABELS, get_human_readable_labels


def main():
    """Test the zero-shot classifier with sample texts."""
    
    print("Zero-Shot Classifier Test")
    print("=" * 60)
    
    # Sample texts from typical annual report sections
    test_cases = [
        ("We are committed to reducing carbon emissions by 50% by 2030.", "esg_business_strategy"),
        ("The company faces litigation related to patent infringement.", "legal_risk"),
        ("Revenue increased by 15% compared to the prior year.", "management"),
        ("Our risk management framework includes hedging strategies.", "risk_management"),
        ("The board of directors met quarterly to oversee governance.", "esg_management_analysis_overview"),
        ("We acquired XYZ Corporation for $500 million.", "esg_management_acquisitions_and_divestitures"),
        ("Market competition has intensified in the Asia-Pacific region.", "market_position"),
    ]
    
    # Use human-readable labels for better classification
    human_labels = list(get_human_readable_labels().values())
    canonical_labels = list(get_human_readable_labels().keys())
    
    print(f"\nUsing model: facebook/bart-large-mnli")
    print(f"Confidence threshold: 0.8")
    print(f"Number of labels: {len(human_labels)}")
    print("\n" + "-" * 60)
    
    # Initialize classifier
    classifier = ZeroShotClassifier(confidence_threshold=0.8)
    
    correct = 0
    total = len(test_cases)
    
    for text, expected in test_cases:
        print(f"\nText: \"{text[:60]}...\"" if len(text) > 60 else f"\nText: \"{text}\"")
        print(f"Expected: {expected}")
        
        # Classify using human-readable labels
        result = classifier.classify(text, human_labels)
        
        # Map back to canonical label
        label_map = dict(zip(human_labels, canonical_labels))
        predicted_canonical = label_map.get(result.predicted_label, result.predicted_label)
        
        print(f"Predicted: {predicted_canonical} ({result.confidence:.2%})")
        print(f"Valid match: {'✓' if result.is_valid_match else '✗'}")
        
        if predicted_canonical == expected:
            correct += 1
            print("Result: ✓ CORRECT")
        else:
            print(f"Result: ✗ INCORRECT")
    
    print("\n" + "=" * 60)
    print(f"Accuracy: {correct}/{total} ({100*correct/total:.1f}%)")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
