"""
Keyword Matcher Module

Loads keywords from YAML configuration and provides
matching functionality for finding synonyms in text.
"""

import yaml
import re
from pathlib import Path
from typing import List, Dict, Optional, Set
from dataclasses import dataclass


@dataclass
class KeywordConfig:
    """Configuration for a single keyword category."""
    canonical: str
    synonyms: List[str]
    fuzzy_threshold: int = 95
    case_sensitive: bool = False
    whole_word: bool = True
    section_constraint: Optional[str] = None


@dataclass
class KeywordMatch:
    """Represents a found keyword match."""
    canonical: str
    synonym_found: str
    match_text: str  # The actual text that matched
    position: int    # Character position in text


def load_keywords_from_yaml(yaml_path: str) -> List[KeywordConfig]:
    """
    Load keyword configurations from a YAML file.
    
    Args:
        yaml_path: Path to the keywords.yaml file
        
    Returns:
        List of KeywordConfig objects
    """
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    keywords = []
    for item in data.get('keywords', []):
        config = KeywordConfig(
            canonical=item['canonical'],
            synonyms=item.get('synonyms', []),
            fuzzy_threshold=item.get('match_config', {}).get('fuzzy_threshold', 95),
            case_sensitive=item.get('match_config', {}).get('case_sensitive', False),
            whole_word=item.get('match_config', {}).get('whole_word', True),
            section_constraint=item.get('section_constraint')
        )
        keywords.append(config)
    
    return keywords


def get_canonical_labels(keywords: List[KeywordConfig]) -> List[str]:
    """Get list of all canonical label names."""
    return [k.canonical for k in keywords]


class KeywordMatcher:
    """
    Matches text against configured keywords and synonyms.
    """
    
    def __init__(self, keywords: List[KeywordConfig]):
        """
        Initialize the matcher.
        
        Args:
            keywords: List of KeywordConfig objects
        """
        self.keywords = keywords
        self._build_synonym_map()
    
    def _build_synonym_map(self):
        """Build a mapping from synonyms to canonical names."""
        self.synonym_to_canonical: Dict[str, str] = {}
        for kw in self.keywords:
            for syn in kw.synonyms:
                # Store lowercase for case-insensitive matching
                self.synonym_to_canonical[syn.lower()] = kw.canonical
    
    def find_matches(
        self,
        text: str,
        whole_word: bool = True
    ) -> List[KeywordMatch]:
        """
        Find all keyword matches in the given text.
        
        Args:
            text: Text to search in
            whole_word: If True, only match whole words
            
        Returns:
            List of KeywordMatch objects
        """
        matches = []
        text_lower = text.lower()
        
        for kw in self.keywords:
            for synonym in kw.synonyms:
                syn_lower = synonym.lower()
                
                if whole_word or kw.whole_word:
                    # Use word boundary regex
                    pattern = r'\b' + re.escape(syn_lower) + r'\b'
                    for match in re.finditer(pattern, text_lower):
                        matches.append(KeywordMatch(
                            canonical=kw.canonical,
                            synonym_found=synonym,
                            match_text=text[match.start():match.end()],
                            position=match.start()
                        ))
                else:
                    # Simple substring search
                    pos = 0
                    while True:
                        pos = text_lower.find(syn_lower, pos)
                        if pos == -1:
                            break
                        matches.append(KeywordMatch(
                            canonical=kw.canonical,
                            synonym_found=synonym,
                            match_text=text[pos:pos + len(synonym)],
                            position=pos
                        ))
                        pos += 1
        
        # Remove duplicates (same canonical at same position)
        seen = set()
        unique_matches = []
        for m in matches:
            key = (m.canonical, m.position)
            if key not in seen:
                seen.add(key)
                unique_matches.append(m)
        
        return sorted(unique_matches, key=lambda x: x.position)
    
    def has_match(self, text: str, canonical: Optional[str] = None) -> bool:
        """
        Check if text contains any keyword match.
        
        Args:
            text: Text to search
            canonical: If provided, only check for this specific canonical name
            
        Returns:
            True if match found
        """
        matches = self.find_matches(text)
        if canonical:
            return any(m.canonical == canonical for m in matches)
        return len(matches) > 0
    
    def get_matched_canonicals(self, text: str) -> Set[str]:
        """Get set of all canonical names matched in text."""
        matches = self.find_matches(text)
        return {m.canonical for m in matches}
