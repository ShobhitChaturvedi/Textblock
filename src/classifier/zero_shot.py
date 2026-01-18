"""
Zero-Shot Classifier Module

Uses HuggingFace transformers zero-shot-classification pipeline
to validate keyword matches against canonical business topics.
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ClassificationResult:
    """Result of zero-shot classification."""
    text: str
    predicted_label: str
    confidence: float
    all_scores: Dict[str, float]
    is_valid_match: bool  # True if confidence >= threshold


def detect_device() -> int:
    """
    Auto-detect the best available device.
    
    Returns:
        0 for GPU (CUDA), -1 for CPU
    """
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            print(f"GPU detected: {device_name}")
            return 0
        else:
            print("No GPU detected, using CPU")
            return -1
    except ImportError:
        print("PyTorch not available, using CPU")
        return -1


def clear_gpu_memory():
    """
    Clear GPU memory cache to prevent OOM errors between large operations.
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def reset_gpu():
    """
    Reset GPU state after a CUDA error.
    This clears the cache and resets the device.
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            print("GPU memory cleared and reset.")
    except Exception as e:
        print(f"Could not reset GPU: {e}")


class ZeroShotClassifier:
    """
    Zero-shot classifier using HuggingFace transformers.
    
    Uses facebook/bart-large-mnli by default for semantic classification
    against the 14 canonical business topic labels.
    """
    
    def __init__(
        self,
        model_name: str = "facebook/bart-large-mnli",
        confidence_threshold: float = 0.8,
        hypothesis_template: str = "This text is about {}.",
        device: Optional[int] = None  # None = auto-detect, -1 for CPU, 0+ for GPU
    ):
        """
        Initialize the classifier.
        
        Args:
            model_name: HuggingFace model name for zero-shot classification
            confidence_threshold: Minimum confidence to consider a match valid
            hypothesis_template: Template used by BART (must contain {})
            device: Device to run on (None=auto, -1=CPU, 0+=GPU)
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.hypothesis_template = hypothesis_template
        # Auto-detect device if not specified
        self.device = device if device is not None else detect_device()
        self._pipeline = None
    
    def _ensure_pipeline(self):
        """Lazy-load the pipeline on first use."""
        if self._pipeline is None:
            from transformers import pipeline
            device_str = "GPU" if self.device >= 0 else "CPU"
            print(f"Loading model: {self.model_name} on {device_str}...")
            self._pipeline = pipeline(
                "zero-shot-classification",
                model=self.model_name,
                device=self.device
            )
            print("Model loaded successfully.")
    
    def classify(
        self,
        text: str,
        candidate_labels: List[str],
        multi_label: bool = False
    ) -> ClassificationResult:
        """
        Classify text against candidate labels.
        
        Args:
            text: Text to classify
            candidate_labels: List of possible labels
            multi_label: If True, allow multiple labels per text
            
        Returns:
            ClassificationResult with predicted label and confidence
        """
        self._ensure_pipeline()
        
        result = self._pipeline(
            text,
            candidate_labels=candidate_labels,
            multi_label=multi_label,
            hypothesis_template=self.hypothesis_template
        )
        
        # Extract top prediction
        predicted_label = result["labels"][0]
        confidence = result["scores"][0]
        
        # Build scores dict
        all_scores = dict(zip(result["labels"], result["scores"]))
        
        return ClassificationResult(
            text=text,
            predicted_label=predicted_label,
            confidence=confidence,
            all_scores=all_scores,
            is_valid_match=confidence >= self.confidence_threshold
        )
    
    def validate_match(
        self,
        text: str,
        expected_label: str,
        all_labels: List[str]
    ) -> Tuple[bool, float]:
        """
        Validate if text semantically matches the expected label.
        
        Args:
            text: Text content to validate
            expected_label: The label we expect this text to match
            all_labels: All possible labels for comparison
            
        Returns:
            Tuple of (is_valid, confidence_score)
        """
        result = self.classify(text, all_labels)
        
        # Check if the expected label is the top prediction
        is_top_match = result.predicted_label == expected_label
        expected_score = result.all_scores.get(expected_label, 0.0)
        
        # Valid if expected label has high confidence
        is_valid = expected_score >= self.confidence_threshold
        
        return is_valid, expected_score
    
    def batch_classify(
        self,
        texts: List[str],
        candidate_labels: List[str]
    ) -> List[ClassificationResult]:
        """
        Classify multiple texts.
        
        Args:
            texts: List of texts to classify
            candidate_labels: List of possible labels
            
        Returns:
            List of ClassificationResult objects
        """
        return [self.classify(text, candidate_labels) for text in texts]


# Default labels from keywords.yaml canonical names
DEFAULT_LABELS = [
    "overview",
    "risk_factors",
    "risk_management", 
    "legal_risk",
    "strategy",
    "management",
    "auditor_report",
    "esg_management_analysis_overview",
    "esg_business_strategy",
    "esg_management_acquisitions_and_divestitures",
    "company_outlook",
    "supplier_concentration",
    "market_position",
    "business_model"
]


def get_human_readable_labels() -> Dict[str, str]:
    """
    Get human-readable versions of the canonical labels.
    
    These are used as hypothesis templates for zero-shot classification.
    """
    return {
        "overview": "company overview and profile",
        "risk_factors": "risk factors and potential risks",
        "risk_management": "risk management and mitigation strategies",
        "legal_risk": "legal risks, litigation and disputes",
        "strategy": "business strategy and mission",
        "management": "management discussion and analysis",
        "auditor_report": "auditor report and independent audit",
        "esg_management_analysis_overview": "ESG governance and board oversight",
        "esg_business_strategy": "environmental sustainability and climate",
        "esg_management_acquisitions_and_divestitures": "acquisitions and divestitures",
        "company_outlook": "company outlook and future projections",
        "supplier_concentration": "supplier relationships and supply chain",
        "market_position": "market position and competition",
        "business_model": "business model and segment reporting"
    }
