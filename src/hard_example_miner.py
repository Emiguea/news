import os
import sys
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CONFIDENCE_THRESHOLD,
    HARD_EXAMPLE_MIN_CONFIDENCE,
    HARD_EXAMPLE_MAX_CONFIDENCE,
    HARD_EXAMPLE_MARGIN,
    MIN_HARD_EXAMPLE_SAMPLES
)


@dataclass
class HardExample:
    id: Optional[int]
    title: Optional[str]
    content: str
    predicted_category: str
    confidence: float
    actual_category: Optional[str] = None
    is_ambiguous: bool = False
    is_misclassified: bool = False
    margin: float = 0.0
    created_at: Optional[datetime] = None


class HardExampleMiner:
    def __init__(
        self,
        min_confidence: float = None,
        max_confidence: float = None,
        margin_threshold: float = None
    ):
        self.min_confidence = min_confidence or HARD_EXAMPLE_MIN_CONFIDENCE
        self.max_confidence = max_confidence or HARD_EXAMPLE_MAX_CONFIDENCE
        self.margin_threshold = margin_threshold or HARD_EXAMPLE_MARGIN
        
        self.hard_examples: List[HardExample] = []
    
    def is_hard_example(
        self,
        confidence: float,
        predicted_category: str,
        actual_category: Optional[str] = None,
        all_probabilities: Optional[Dict[str, float]] = None
    ) -> Tuple[bool, Dict[str, Any]]:
        metadata = {}
        is_hard = False
        
        if confidence < self.min_confidence:
            is_hard = True
            metadata['reason'] = 'low_confidence'
            metadata['confidence_level'] = 'very_low'
        
        elif confidence < self.max_confidence:
            is_hard = True
            metadata['reason'] = 'medium_confidence'
            metadata['confidence_level'] = 'uncertain'
        
        if all_probabilities and len(all_probabilities) >= 2:
            sorted_probs = sorted(all_probabilities.items(), key=lambda x: x[1], reverse=True)
            if len(sorted_probs) >= 2:
                top1_prob = sorted_probs[0][1]
                top2_prob = sorted_probs[1][1]
                margin = top1_prob - top2_prob
                metadata['margin'] = margin
                
                if margin < self.margin_threshold:
                    is_hard = True
                    metadata['reason'] = metadata.get('reason', 'small_margin')
                    metadata['margin_issue'] = True
        
        if actual_category is not None:
            if predicted_category != actual_category:
                is_hard = True
                metadata['reason'] = metadata.get('reason', 'misclassification')
                metadata['is_misclassified'] = True
            else:
                metadata['is_correct'] = True
        
        return is_hard, metadata
    
    def analyze_prediction(
        self,
        title: Optional[str],
        content: str,
        predicted_category: str,
        confidence: float,
        actual_category: Optional[str] = None,
        all_probabilities: Optional[Dict[str, float]] = None,
        prediction_id: Optional[int] = None
    ) -> Optional[HardExample]:
        is_hard, metadata = self.is_hard_example(
            confidence=confidence,
            predicted_category=predicted_category,
            actual_category=actual_category,
            all_probabilities=all_probabilities
        )
        
        if is_hard:
            example = HardExample(
                id=prediction_id,
                title=title,
                content=content,
                predicted_category=predicted_category,
                confidence=confidence,
                actual_category=actual_category,
                is_ambiguous=metadata.get('confidence_level') in ['uncertain', 'very_low'],
                is_misclassified=metadata.get('is_misclassified', False),
                margin=metadata.get('margin', 0.0),
                created_at=datetime.utcnow()
            )
            self.hard_examples.append(example)
            return example
        
        return None
    
    def get_hard_examples(
        self,
        filter_type: Optional[str] = None,
        min_confidence: Optional[float] = None,
        max_confidence: Optional[float] = None
    ) -> List[HardExample]:
        examples = self.hard_examples
        
        if filter_type == 'misclassified':
            examples = [e for e in examples if e.is_misclassified]
        elif filter_type == 'ambiguous':
            examples = [e for e in examples if e.is_ambiguous and not e.is_misclassified]
        
        if min_confidence is not None:
            examples = [e for e in examples if e.confidence >= min_confidence]
        if max_confidence is not None:
            examples = [e for e in examples if e.confidence <= max_confidence]
        
        return examples
    
    def get_statistics(self) -> Dict[str, Any]:
        if not self.hard_examples:
            return {
                'total_hard_examples': 0,
                'misclassified': 0,
                'ambiguous': 0,
                'avg_confidence': 0.0,
                'avg_margin': 0.0
            }
        
        misclassified = [e for e in self.hard_examples if e.is_misclassified]
        ambiguous = [e for e in self.hard_examples if e.is_ambiguous and not e.is_misclassified]
        
        return {
            'total_hard_examples': len(self.hard_examples),
            'misclassified': len(misclassified),
            'ambiguous': len(ambiguous),
            'avg_confidence': np.mean([e.confidence for e in self.hard_examples]),
            'avg_margin': np.mean([e.margin for e in self.hard_examples if e.margin > 0]),
            'confidence_distribution': {
                'very_low': len([e for e in self.hard_examples if e.confidence < self.min_confidence]),
                'medium': len([e for e in self.hard_examples if self.min_confidence <= e.confidence < self.max_confidence]),
                'high_but_misclassified': len([e for e in self.hard_examples if e.confidence >= self.max_confidence and e.is_misclassified])
            }
        }
    
    def clear(self):
        self.hard_examples = []


class IncrementalLearner:
    def __init__(self, classifier, feature_extractor=None):
        self.classifier = classifier
        self.feature_extractor = feature_extractor
        self.training_buffer: List[Dict[str, Any]] = []
        self.min_samples_for_update = MIN_HARD_EXAMPLE_SAMPLES
    
    def add_to_buffer(
        self,
        title: Optional[str],
        content: str,
        actual_category: str,
        predicted_category: Optional[str] = None,
        confidence: Optional[float] = None,
        is_hard_example: bool = False
    ):
        self.training_buffer.append({
            'title': title,
            'content': content,
            'actual_category': actual_category,
            'predicted_category': predicted_category,
            'confidence': confidence,
            'is_hard_example': is_hard_example,
            'added_at': datetime.utcnow()
        })
    
    def add_hard_examples(self, hard_examples: List[HardExample]):
        for example in hard_examples:
            if example.actual_category:
                self.add_to_buffer(
                    title=example.title,
                    content=example.content,
                    actual_category=example.actual_category,
                    predicted_category=example.predicted_category,
                    confidence=example.confidence,
                    is_hard_example=True
                )
    
    def should_update(self) -> bool:
        return len(self.training_buffer) >= self.min_samples_for_update
    
    def get_buffer_statistics(self) -> Dict[str, Any]:
        if not self.training_buffer:
            return {
                'buffer_size': 0,
                'hard_examples_count': 0,
                'categories': {}
            }
        
        categories = {}
        hard_count = 0
        
        for item in self.training_buffer:
            cat = item['actual_category']
            categories[cat] = categories.get(cat, 0) + 1
            if item['is_hard_example']:
                hard_count += 1
        
        return {
            'buffer_size': len(self.training_buffer),
            'hard_examples_count': hard_count,
            'categories': categories,
            'min_samples_for_update': self.min_samples_for_update,
            'should_update': self.should_update()
        }
    
    def clear_buffer(self):
        self.training_buffer = []
    
    def prepare_training_data(self) -> Tuple[List[Optional[str]], List[str], List[str]]:
        titles = []
        contents = []
        labels = []
        
        for item in self.training_buffer:
            titles.append(item['title'])
            contents.append(item['content'])
            labels.append(item['actual_category'])
        
        return titles, contents, labels
