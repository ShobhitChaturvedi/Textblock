"""
Hybrid Classifier Module

Combines few-shot and zero-shot classification for robust predictions.
Uses few-shot as primary classifier with zero-shot fallback.
"""

from typing import List, Dict, Optional, Tuple, Union
from dataclasses import dataclass

from .few_shot import FewShotClassifier, FewShotResult
from .zero_shot import ZeroShotClassifier, ClassificationResult


@dataclass
class HybridResult:
    """Result of hybrid classification."""
    text: str
    predicted_label: str
    confidence: float
    method_used: str  # 'few_shot', 'zero_shot', or 'combined'
    few_shot_result: Optional[FewShotResult]
    zero_shot_result: Optional[ClassificationResult]
    is_valid_match: bool
    all_scores: Dict[str, float]


class HybridClassifier:
    """
    Hybrid classifier combining few-shot and zero-shot approaches.
    
    Strategy:
    1. Run few-shot classification first
    2. If confidence is above threshold, use few-shot result
    3. If confidence is low, run zero-shot as fallback
    4. Optionally combine scores from both methods
    """
    
    def __init__(
        self,
        examples_path: str = "examples.yaml",
        few_shot_model: str = "all-mpnet-base-v2",
        cross_encoder_name: Optional[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        zero_shot_model: str = "facebook/bart-large-mnli",
        few_shot_weight: float = 0.7,
        fallback_threshold: float = 0.35,
        confidence_threshold: float = 0.45,
        use_combined_scoring: bool = False,
        device: Optional[str] = None
    ):
        """
        Initialize the hybrid classifier.
        
        Args:
            examples_path: Path to few-shot examples YAML
            few_shot_model: Sentence-transformers model for few-shot
            cross_encoder_name: Model for cross-encoder reranking
            zero_shot_model: HuggingFace model for zero-shot
            few_shot_weight: Weight for few-shot in combined scoring (0-1)
            fallback_threshold: Use zero-shot if few-shot confidence below this
            confidence_threshold: Minimum confidence for valid match
            use_combined_scoring: Whether to combine both scores
            device: Device to run on (None=auto)
        """
        self.examples_path = examples_path
        self.few_shot_weight = few_shot_weight
        self.fallback_threshold = fallback_threshold
        self.confidence_threshold = confidence_threshold
        self.use_combined_scoring = use_combined_scoring
        
        # Lazy-loaded classifiers
        self._few_shot: Optional[FewShotClassifier] = None
        self._zero_shot: Optional[ZeroShotClassifier] = None
        
        self._few_shot_model = few_shot_model
        self._cross_encoder_name = cross_encoder_name
        self._zero_shot_model = zero_shot_model
        self._device = device
        
    def _ensure_few_shot(self):
        """Lazy-load few-shot classifier."""
        if self._few_shot is None:
            self._few_shot = FewShotClassifier(
                examples_path=self.examples_path,
                model_name=self._few_shot_model,
                cross_encoder_name=self._cross_encoder_name,
                similarity_threshold=self.confidence_threshold,
                device=self._device
            )
            
    def _ensure_zero_shot(self):
        """Lazy-load zero-shot classifier."""
        if self._zero_shot is None:
            # Convert device string to int for zero-shot
            device_int = None
            if self._device == 'cuda':
                device_int = 0
            elif self._device == 'cpu':
                device_int = -1
                
            self._zero_shot = ZeroShotClassifier(
                model_name=self._zero_shot_model,
                confidence_threshold=self.confidence_threshold,
                device=device_int
            )
            
    def classify(
        self,
        text: str,
        candidate_labels: Optional[List[str]] = None
    ) -> HybridResult:
        """
        Classify text using hybrid approach.
        
        Args:
            text: Text to classify
            candidate_labels: Labels for zero-shot (uses few-shot categories if None)
            
        Returns:
            HybridResult with prediction and metadata
        """
        self._ensure_few_shot()
        
        # Step 1: Run few-shot classification
        few_shot_result = self._few_shot.classify(text)
        
        # Step 2: Check if we need zero-shot fallback
        zero_shot_result = None
        method_used = "few_shot"
        
        if few_shot_result.confidence < self.fallback_threshold or self.use_combined_scoring:
            self._ensure_zero_shot()
            
            # Get candidate labels from few-shot categories if not provided
            if candidate_labels is None:
                candidate_labels = self._few_shot.get_categories()
                
            zero_shot_result = self._zero_shot.classify(text, candidate_labels)
            
            if self.use_combined_scoring:
                method_used = "combined"
            elif few_shot_result.confidence < self.fallback_threshold:
                method_used = "zero_shot"
                
        # Step 3: Determine final prediction
        if method_used == "few_shot":
            predicted_label = few_shot_result.predicted_label
            confidence = few_shot_result.confidence
            all_scores = few_shot_result.all_scores
            
        elif method_used == "zero_shot":
            predicted_label = zero_shot_result.predicted_label
            confidence = zero_shot_result.confidence
            all_scores = zero_shot_result.all_scores
            
        else:  # combined
            # Weighted average of scores
            all_scores = {}
            for label in few_shot_result.all_scores:
                fs_score = few_shot_result.all_scores.get(label, 0)
                zs_score = zero_shot_result.all_scores.get(label, 0)
                all_scores[label] = (
                    self.few_shot_weight * fs_score +
                    (1 - self.few_shot_weight) * zs_score
                )
                
            predicted_label = max(all_scores, key=all_scores.get)
            confidence = all_scores[predicted_label]
            
        return HybridResult(
            text=text[:200] + "..." if len(text) > 200 else text,
            predicted_label=predicted_label,
            confidence=confidence,
            method_used=method_used,
            few_shot_result=few_shot_result,
            zero_shot_result=zero_shot_result,
            is_valid_match=confidence >= self.confidence_threshold,
            all_scores=all_scores
        )
        
    def batch_classify(
        self,
        texts: List[str],
        candidate_labels: Optional[List[str]] = None
    ) -> List[HybridResult]:
        """
        Classify multiple texts.
        
        For efficiency, runs few-shot batch first, then zero-shot only
        for items that need fallback.
        
        Args:
            texts: List of texts to classify
            candidate_labels: Labels for zero-shot
            
        Returns:
            List of HybridResult objects
        """
        self._ensure_few_shot()
        
        # Step 1: Batch few-shot classification
        few_shot_results = self._few_shot.batch_classify(texts)
        
        # Step 2: Identify which need zero-shot
        needs_zero_shot = []
        for i, fs_result in enumerate(few_shot_results):
            if fs_result.confidence < self.fallback_threshold or self.use_combined_scoring:
                needs_zero_shot.append((i, texts[i]))
                
        # Step 3: Run zero-shot for those that need it
        zero_shot_results: Dict[int, ClassificationResult] = {}
        if needs_zero_shot:
            self._ensure_zero_shot()
            
            if candidate_labels is None:
                candidate_labels = self._few_shot.get_categories()
                
            for idx, text in needs_zero_shot:
                zero_shot_results[idx] = self._zero_shot.classify(text, candidate_labels)
                
        # Step 4: Build final results
        results = []
        for i, (text, fs_result) in enumerate(zip(texts, few_shot_results)):
            zs_result = zero_shot_results.get(i)
            
            if zs_result is None:
                method_used = "few_shot"
                predicted_label = fs_result.predicted_label
                confidence = fs_result.confidence
                all_scores = fs_result.all_scores
            elif self.use_combined_scoring:
                method_used = "combined"
                all_scores = {}
                for label in fs_result.all_scores:
                    fs_score = fs_result.all_scores.get(label, 0)
                    zs_score = zs_result.all_scores.get(label, 0)
                    all_scores[label] = (
                        self.few_shot_weight * fs_score +
                        (1 - self.few_shot_weight) * zs_score
                    )
                predicted_label = max(all_scores, key=all_scores.get)
                confidence = all_scores[predicted_label]
            else:
                method_used = "zero_shot"
                predicted_label = zs_result.predicted_label
                confidence = zs_result.confidence
                all_scores = zs_result.all_scores
                
            results.append(HybridResult(
                text=text[:200] + "..." if len(text) > 200 else text,
                predicted_label=predicted_label,
                confidence=confidence,
                method_used=method_used,
                few_shot_result=fs_result,
                zero_shot_result=zs_result,
                is_valid_match=confidence >= self.confidence_threshold,
                all_scores=all_scores
            ))
            
        return results
        
    def get_categories(self) -> List[str]:
        """Get available categories from few-shot examples."""
        self._ensure_few_shot()
        return self._few_shot.get_categories()
