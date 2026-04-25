import os
import sys
import numpy as np
import torch
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    BERT_MODEL_NAME,
    BERT_MAX_LENGTH,
    BERT_EMBEDDING_DIM,
    BERT_MODEL_PATH,
    TITLE_WEIGHT
)


class BERTFeatureExtractor:
    def __init__(self, model_name: str = None, max_length: int = None, device: str = None):
        self.model_name = model_name or BERT_MODEL_NAME
        self.max_length = max_length or BERT_MAX_LENGTH
        self.embedding_dim = BERT_EMBEDDING_DIM
        
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        self.tokenizer = None
        self.model = None
        self._is_loaded = False
    
    def load_model(self):
        if self._is_loaded:
            return
        
        from transformers import AutoTokenizer, AutoModel
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        if os.path.exists(BERT_MODEL_PATH):
            self.model = AutoModel.from_pretrained(BERT_MODEL_PATH)
        else:
            self.model = AutoModel.from_pretrained(self.model_name)
        
        self.model.to(self.device)
        self.model.eval()
        self._is_loaded = True
    
    def _encode_text(self, text: str) -> torch.Tensor:
        if not self._is_loaded:
            self.load_model()
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {k: v.to(self.device) for k, v in encoding.items()}
    
    def _get_embedding(self, encoding: dict) -> np.ndarray:
        if not self._is_loaded:
            self.load_model()
        
        with torch.no_grad():
            outputs = self.model(**encoding)
            cls_embedding = outputs.last_hidden_state[:, 0, :]
            return cls_embedding.cpu().numpy()
    
    def extract(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            return np.zeros(self.embedding_dim, dtype=np.float32)
        
        encoding = self._encode_text(text)
        embedding = self._get_embedding(encoding)
        return embedding.flatten()
    
    def extract_with_title_weight(
        self,
        title: Optional[str],
        content: str,
        title_weight: float = None
    ) -> np.ndarray:
        weight = title_weight or TITLE_WEIGHT
        
        if title and title.strip():
            title_embedding = self.extract(title)
            content_embedding = self.extract(content)
            
            weighted_title = title_embedding * weight
            total_weight = weight + 1.0
            combined_embedding = (weighted_title + content_embedding) / total_weight
            
            return combined_embedding
        else:
            return self.extract(content)
    
    def extract_batch(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([])
        
        if not self._is_loaded:
            self.load_model()
        
        encodings = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        encodings = {k: v.to(self.device) for k, v in encodings.items()}
        
        with torch.no_grad():
            outputs = self.model(**encodings)
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
            return cls_embeddings.cpu().numpy()
    
    def extract_batch_with_title_weight(
        self,
        titles: List[Optional[str]],
        contents: List[str],
        title_weight: float = None
    ) -> np.ndarray:
        if len(titles) != len(contents):
            raise ValueError("Titles and contents must have the same length")
        
        weight = title_weight or TITLE_WEIGHT
        embeddings = []
        
        for title, content in zip(titles, contents):
            embedding = self.extract_with_title_weight(title, content, weight)
            embeddings.append(embedding)
        
        return np.array(embeddings)
    
    def save(self, filepath: str = None):
        filepath = filepath or BERT_MODEL_PATH
        
        if self.model is None:
            raise ValueError("Model not loaded")
        
        os.makedirs(filepath, exist_ok=True)
        self.model.save_pretrained(filepath)
        self.tokenizer.save_pretrained(filepath)
        return filepath
    
    def load(self, filepath: str = None):
        filepath = filepath or BERT_MODEL_PATH
        
        from transformers import AutoTokenizer, AutoModel
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"BERT model not found at {filepath}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(filepath)
        self.model = AutoModel.from_pretrained(filepath)
        self.model.to(self.device)
        self.model.eval()
        self._is_loaded = True
        return self


class HybridFeatureExtractor:
    def __init__(self, use_bert: bool = True, use_tfidf: bool = False):
        self.use_bert = use_bert
        self.use_tfidf = use_tfidf
        self.bert_extractor = None
        self.tfidf_extractor = None
        self.tfidf_feature_dim = 0
    
    def load_bert(self):
        if self.bert_extractor is None:
            self.bert_extractor = BERTFeatureExtractor()
        self.bert_extractor.load_model()
    
    def load_tfidf(self, vectorizer):
        from src.feature_extractor import FeatureExtractor
        self.tfidf_extractor = FeatureExtractor()
        self.tfidf_extractor.vectorizer = vectorizer
        self.tfidf_feature_dim = len(vectorizer.get_feature_names_out())
    
    def extract(
        self,
        text: str,
        title: Optional[str] = None
    ) -> np.ndarray:
        features = []
        
        if self.use_bert:
            if self.bert_extractor is None:
                self.load_bert()
            
            if title:
                bert_feature = self.bert_extractor.extract_with_title_weight(title, text)
            else:
                bert_feature = self.bert_extractor.extract(text)
            features.append(bert_feature)
        
        if self.use_tfidf and self.tfidf_extractor is not None:
            from src.preprocessor import TextPreprocessor
            preprocessor = TextPreprocessor()
            full_text = f"{title or ''} {text}".strip()
            processed = preprocessor.tokenize_for_tfidf(full_text)
            tfidf_feature = self.tfidf_extractor.transform([processed]).toarray().flatten()
            features.append(tfidf_feature)
        
        if not features:
            raise ValueError("No feature extractor configured")
        
        return np.concatenate(features)
    
    def extract_batch(
        self,
        texts: List[str],
        titles: Optional[List[Optional[str]]] = None
    ) -> np.ndarray:
        if titles is None:
            titles = [None] * len(texts)
        
        features_list = []
        
        for text, title in zip(texts, titles):
            features = self.extract(text, title)
            features_list.append(features)
        
        return np.array(features_list)
    
    @property
    def feature_dim(self) -> int:
        dim = 0
        if self.use_bert:
            dim += BERT_EMBEDDING_DIM
        if self.use_tfidf:
            dim += self.tfidf_feature_dim
        return dim
