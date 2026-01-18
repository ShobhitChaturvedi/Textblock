"""
Few-Shot Classifier Module

Uses sentence-transformers to compute embeddings and classify text
based on similarity to example content for each category.
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
from pathlib import Path
import yaml


@dataclass
class FewShotResult:
    """Result of few-shot classification."""
    text: str
    predicted_label: str
    confidence: float
    similar_examples: List[Tuple[str, str, float]]  # [(category, example_text, similarity)]
    all_scores: Dict[str, float]
    is_valid_match: bool
    rerank_scores: Optional[Dict[str, float]] = None


def detect_device() -> str:
    """
    Auto-detect the best available device for sentence-transformers.
    
    Returns:
        'cuda' for GPU, 'cpu' for CPU
    """
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            print(f"GPU detected: {device_name}")
            return 'cuda'
        else:
            print("No GPU detected, using CPU")
            return 'cpu'
    except ImportError:
        print("PyTorch not available, using CPU")
        return 'cpu'


class FewShotClassifier:
    """
    Embedding-based few-shot classifier using sentence-transformers.
    
    Uses pre-computed embeddings of example content to classify new text
    via K-NN voting based on cosine similarity.
    """
    
    def __init__(
        self,
        examples_path: str = "examples.yaml",
        model_name: str = "all-mpnet-base-v2",  # Best accuracy
        cross_encoder_name: Optional[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2", # For reranking
        k_neighbors: int = 5,
        similarity_threshold: float = 0.45,
        device: Optional[str] = None
    ):
        """
        Initialize the few-shot classifier.
        
        Args:
            examples_path: Path to examples.yaml file
            model_name: Sentence-transformers model name (Bi-Encoder)
            cross_encoder_name: Model name for Cross-Encoder reranking (None to disable)
            k_neighbors: Number of neighbors for K-NN voting
            similarity_threshold: Minimum similarity to consider valid
            device: Device to run on (None=auto, 'cuda', 'cpu')
        """
        self.examples_path = examples_path
        self.model_name = model_name
        self.cross_encoder_name = cross_encoder_name
        self.k_neighbors = k_neighbors
        self.similarity_threshold = similarity_threshold
        self.device = device if device is not None else detect_device()
        
        self._model = None
        self._cross_model = None
        self._examples: Dict[str, List[str]] = {}
        self._example_embeddings: Optional[np.ndarray] = None
        self._example_labels: List[str] = []
        self._example_texts: List[str] = []
        self._categories: List[str] = []
        
    def _ensure_model(self):
        """Lazy-load the sentence-transformer models."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            print(f"Loading Bi-Encoder model: {self.model_name} on {self.device}...")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            print("Bi-Encoder loaded successfully.")
            
        if self.cross_encoder_name and self._cross_model is None:
            from sentence_transformers import CrossEncoder
            print(f"Loading Cross-Encoder model: {self.cross_encoder_name} on {self.device}...")
            # Map 'cuda' to 0 for CrossEncoder if needed, but 'cuda' usually works
            self._cross_model = CrossEncoder(self.cross_encoder_name, device=self.device)
            print("Cross-Encoder loaded successfully.")
            
    def _load_examples(self):
        """Load examples from YAML file and compute embeddings."""
        if self._example_embeddings is not None:
            return  # Already loaded
            
        self._ensure_model()
        
        # Load examples from YAML
        examples_file = Path(self.examples_path)
        if not examples_file.exists():
            raise FileNotFoundError(f"Examples file not found: {self.examples_path}")
            
        with open(examples_file, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
            
        examples_data = data.get('examples', {})
        settings = data.get('settings', {})
        
        # Override settings if provided in YAML
        if 'similarity_threshold' in settings:
            self.similarity_threshold = settings['similarity_threshold']
        if 'k_neighbors' in settings:
            self.k_neighbors = settings['k_neighbors']
        
        # Extract examples
        all_texts = []
        all_labels = []
        
        for category, category_data in examples_data.items():
            self._categories.append(category)
            content_examples = category_data.get('content_examples', [])
            self._examples[category] = content_examples
            
            for example_text in content_examples:
                all_texts.append(example_text)
                all_labels.append(category)
                
        self._example_texts = all_texts
        self._example_labels = all_labels
        
        # Compute embeddings for all examples
        print(f"Computing embeddings for {len(all_texts)} examples...")
        self._example_embeddings = self._model.encode(
            all_texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True  # For cosine similarity via dot product
        )
        print(f"Embeddings computed. Shape: {self._example_embeddings.shape}")
        
    def classify(
        self,
        text: str,
        return_all_scores: bool = True
    ) -> FewShotResult:
        """
        Classify text based on similarity to examples.
        
        Args:
            text: Text to classify
            return_all_scores: Whether to compute scores for all categories
            
        Returns:
            FewShotResult with predicted label and confidence
        """
        self._load_examples()
        
        # Compute embedding for input text
        text_embedding = self._model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        # Compute cosine similarities (dot product since normalized)
        similarities = np.dot(self._example_embeddings, text_embedding)
        
        # Get top-K similar examples
        top_k_indices = np.argsort(similarities)[-self.k_neighbors:][::-1]
        
        similar_examples = [
            (self._example_labels[i], self._example_texts[i], float(similarities[i]))
            for i in top_k_indices
        ]
        
        # Weighted voting: weight by similarity score
        category_scores: Dict[str, float] = {cat: 0.0 for cat in self._categories}
        category_counts: Dict[str, int] = {cat: 0 for cat in self._categories}
        
        for idx in top_k_indices:
            category = self._example_labels[idx]
            similarity = similarities[idx]
            category_scores[category] += similarity
            category_counts[category] += 1
            
        # Normalize scores (average similarity per category)
        for cat in category_scores:
            if category_counts[cat] > 0:
                category_scores[cat] /= category_counts[cat]
                
        # Get best category
        best_category = max(category_scores, key=category_scores.get)
        
        # Determine confidence
        # Use a weighted combination of top similarity and average category score
        top_similarity = float(similarities[top_k_indices[0]])
        confidence = (0.7 * top_similarity) + (0.3 * category_scores[best_category])
        
        rerank_scores = None
        
        # Step 4: Optional Cross-Encoder Reranking
        if self._cross_model and confidence >= self.similarity_threshold * 0.7:
            # Prepare pairs for cross-encoder (text, example_text)
            # Only rerank the categories that appeared in top-K
            top_categories = list(set([ex[0] for ex in similar_examples]))
            
            # For each category in top-K, pick its best example from the top-K
            cat_to_best_ex = {}
            for cat, ex_text, sim in similar_examples:
                if cat not in cat_to_best_ex or sim > cat_to_best_ex[cat][1]:
                    cat_to_best_ex[cat] = (ex_text, sim)
            
            pairs = [(text, cat_to_best_ex[cat][0]) for cat in top_categories]
            
            if pairs:
                cross_scores = self._cross_model.predict(pairs)
                rerank_scores = {cat: float(score) for cat, score in zip(top_categories, cross_scores)}
                
                # Normalize cross-scores to 0-1 (CrossEncoder output can vary)
                # For many cross-encoders, it's a logit or a score that can be > 1 or < 0
                # We use sigmoid for normalization if they look like logits
                def sigmoid(x):
                    return 1 / (1 + np.exp(-x))
                
                rerank_scores = {cat: float(sigmoid(score)) for cat, score in rerank_scores.items()}
                
                # Pick the category with best cross-encoder score
                best_rerank_cat = max(rerank_scores, key=rerank_scores.get)
                
                # If cross-encoder is very confident about a different category, switch
                if rerank_scores[best_rerank_cat] > 0.8 and best_rerank_cat != best_category:
                    best_category = best_rerank_cat
                    confidence = rerank_scores[best_rerank_cat]
                else:
                    # Blend cross-encoder score into confidence
                    confidence = (0.6 * confidence) + (0.4 * rerank_scores[best_category])
        
        return FewShotResult(
            text=text[:200] + "..." if len(text) > 200 else text,
            predicted_label=best_category,
            confidence=confidence,
            similar_examples=similar_examples,
            all_scores=category_scores,
            is_valid_match=confidence >= self.similarity_threshold,
            rerank_scores=rerank_scores
        )
        
    def batch_classify(
        self,
        texts: List[str]
    ) -> List[FewShotResult]:
        """
        Classify multiple texts efficiently.
        
        Args:
            texts: List of texts to classify
            
        Returns:
            List of FewShotResult objects
        """
        self._load_examples()
        
        # Batch encode all texts
        print(f"Encoding {len(texts)} texts...")
        text_embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        
        results = []
        for i, text in enumerate(texts):
            text_embedding = text_embeddings[i]
            
            # Compute similarities
            similarities = np.dot(self._example_embeddings, text_embedding)
            
            # Get top-K
            top_k_indices = np.argsort(similarities)[-self.k_neighbors:][::-1]
            
            similar_examples = [
                (self._example_labels[idx], self._example_texts[idx], float(similarities[idx]))
                for idx in top_k_indices
            ]
            
            # Weighted voting
            category_scores: Dict[str, float] = {cat: 0.0 for cat in self._categories}
            category_counts: Dict[str, int] = {cat: 0 for cat in self._categories}
            
            for idx in top_k_indices:
                category = self._example_labels[idx]
                similarity = similarities[idx]
                category_scores[category] += similarity
                category_counts[category] += 1
                
            for cat in category_scores:
                if category_counts[cat] > 0:
                    category_scores[cat] /= category_counts[cat]
                    
            best_category = max(category_scores, key=category_scores.get)
            
            # Determine initial confidence
            top_similarity = float(similarities[top_k_indices[0]])
            confidence = (0.7 * top_similarity) + (0.3 * category_scores[best_category])
            
            rerank_scores = None
            
            # Step 4: Optional Cross-Encoder Reranking
            if self._cross_model and confidence >= self.similarity_threshold * 0.7:
                top_categories = list(set([ex[0] for ex in similar_examples]))
                cat_to_best_ex = {}
                for cat, ex_text, sim in similar_examples:
                    if cat not in cat_to_best_ex or sim > cat_to_best_ex[cat][1]:
                        cat_to_best_ex[cat] = (ex_text, sim)
                
                pairs = [(text, cat_to_best_ex[cat][0]) for cat in top_categories]
                
                if pairs:
                    cross_scores = self._cross_model.predict(pairs)
                    def sigmoid(x):
                        return 1 / (1 + np.exp(-x))
                    
                    rerank_scores = {cat: float(sigmoid(score)) for cat, score in zip(top_categories, cross_scores)}
                    best_rerank_cat = max(rerank_scores, key=rerank_scores.get)
                    
                    if rerank_scores[best_rerank_cat] > 0.8 and best_rerank_cat != best_category:
                        best_category = best_rerank_cat
                        confidence = rerank_scores[best_rerank_cat]
                    else:
                        confidence = (0.6 * confidence) + (0.4 * rerank_scores[best_category])
            
            results.append(FewShotResult(
                text=text[:200] + "..." if len(text) > 200 else text,
                predicted_label=best_category,
                confidence=confidence,
                similar_examples=similar_examples,
                all_scores=category_scores,
                is_valid_match=confidence >= self.similarity_threshold,
                rerank_scores=rerank_scores
            ))
            
        return results
        
    def get_categories(self) -> List[str]:
        """Get list of available categories."""
        self._load_examples()
        return self._categories.copy()
        
    def add_example(self, category: str, text: str):
        """
        Dynamically add an example (for fine-tuning during use).
        Note: This doesn't persist to YAML, only updates in-memory.
        
        Args:
            category: Category for the example
            text: Example text
        """
        self._load_examples()
        
        # Add to in-memory structures
        self._example_texts.append(text)
        self._example_labels.append(category)
        
        # Compute and add embedding
        new_embedding = self._model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        self._example_embeddings = np.vstack([self._example_embeddings, new_embedding])
        
        if category not in self._examples:
            self._examples[category] = []
            self._categories.append(category)
        self._examples[category].append(text)


# Convenience function for quick classification
def classify_text(
    text: str,
    examples_path: str = "examples.yaml",
    model_name: str = "all-mpnet-base-v2"
) -> FewShotResult:
    """
    Quick classification of a single text.
    
    Args:
        text: Text to classify
        examples_path: Path to examples YAML
        model_name: Sentence-transformers model
        
    Returns:
        FewShotResult
    """
    classifier = FewShotClassifier(
        examples_path=examples_path,
        model_name=model_name
    )
    return classifier.classify(text)
