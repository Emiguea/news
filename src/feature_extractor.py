import os
import sys
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    TFIDF_MAX_FEATURES, 
    TFIDF_NGRAM_RANGE, 
    TFIDF_MIN_DF,
    TFIDF_MAX_DF,
    TFIDF_MODEL_PATH
)


class FeatureExtractor:
    def __init__(self, max_features=TFIDF_MAX_FEATURES, ngram_range=TFIDF_NGRAM_RANGE,
                 min_df=TFIDF_MIN_DF, max_df=TFIDF_MAX_DF):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.vectorizer = None

    def fit(self, texts):
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            token_pattern=r'(?u)\b\w+\b'
        )
        self.vectorizer.fit(texts)
        return self.vectorizer

    def transform(self, texts):
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first or load a saved model.")
        return self.vectorizer.transform(texts)

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)

    def save(self, filepath=None):
        filepath = filepath or TFIDF_MODEL_PATH
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.vectorizer, filepath)
        return filepath

    def load(self, filepath=None):
        filepath = filepath or TFIDF_MODEL_PATH
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"TF-IDF model not found at {filepath}")
        self.vectorizer = joblib.load(filepath)
        return self

    def get_feature_names(self):
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted.")
        return self.vectorizer.get_feature_names_out()

    def get_vocabulary(self):
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted.")
        return self.vectorizer.vocabulary_
