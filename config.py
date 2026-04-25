import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CATEGORIES = ['政治', '经济', '体育', '娱乐', '科技', '教育']

DATABASE_URL = os.environ.get('DATABASE_URL', f'sqlite:///{os.path.join(BASE_DIR, "news.db")}')

STOPWORDS_PATH = os.path.join(BASE_DIR, 'data', 'stopwords.txt')

MODEL_PATH = os.path.join(BASE_DIR, 'models')
TFIDF_MODEL_PATH = os.path.join(MODEL_PATH, 'tfidf_vectorizer.pkl')
CLASSIFIER_MODEL_PATH = os.path.join(MODEL_PATH, 'classifier.pkl')

TFIDF_MAX_FEATURES = 8000
TFIDF_NGRAM_RANGE = (1, 3)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.85

DEFAULT_CLASSIFIER = 'svm'

RANDOM_STATE = 42
