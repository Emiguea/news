import jieba
import re
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import STOPWORDS_PATH


class TextPreprocessor:
    def __init__(self, stopwords_path=None):
        self.stopwords_path = stopwords_path or STOPWORDS_PATH
        self.stopwords = self._load_stopwords()

    def _load_stopwords(self):
        stopwords = set()
        if os.path.exists(self.stopwords_path):
            with open(self.stopwords_path, 'r', encoding='utf-8') as f:
                for line in f:
                    stopwords.add(line.strip())
        return stopwords

    def clean_text(self, text):
        if not text:
            return ''
        text = str(text)
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text

    def tokenize(self, text, use_stopwords=True):
        text = self.clean_text(text)
        if not text:
            return []
        tokens = list(jieba.cut(text))
        if use_stopwords:
            tokens = [token for token in tokens if token not in self.stopwords and len(token) > 1]
        return tokens

    def tokenize_for_tfidf(self, text):
        tokens = self.tokenize(text, use_stopwords=True)
        return ' '.join(tokens)

    def preprocess_corpus(self, texts):
        return [self.tokenize_for_tfidf(text) for text in texts]
