import os
import sys
import joblib
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CATEGORIES, 
    DEFAULT_CLASSIFIER, 
    CLASSIFIER_MODEL_PATH, 
    RANDOM_STATE
)


class NewsClassifier:
    def __init__(self, classifier_type=DEFAULT_CLASSIFIER):
        self.classifier_type = classifier_type
        self.classifier = None
        self.classes_ = None

    def _init_classifier(self):
        if self.classifier_type == 'naive_bayes':
            return MultinomialNB()
        elif self.classifier_type == 'svm':
            return SVC(probability=True, random_state=RANDOM_STATE)
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")

    def train(self, X, y, test_size=0.2, validation=True):
        self.classifier = self._init_classifier()

        if validation:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
            )
            self.classifier.fit(X_train, y_train)
            y_pred = self.classifier.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred)
            self.classes_ = self.classifier.classes_
            return {
                'accuracy': accuracy,
                'classification_report': report,
                'train_size': X_train.shape[0],
                'test_size': X_test.shape[0]
            }
        else:
            self.classifier.fit(X, y)
            self.classes_ = self.classifier.classes_
            return {'train_size': X.shape[0]}

    def predict(self, X):
        if self.classifier is None:
            raise ValueError("Classifier not trained. Call train() first or load a saved model.")
        return self.classifier.predict(X)

    def predict_proba(self, X):
        if self.classifier is None:
            raise ValueError("Classifier not trained. Call train() first or load a saved model.")
        probabilities = self.classifier.predict_proba(X)
        return probabilities

    def predict_with_confidence(self, X):
        if self.classifier is None:
            raise ValueError("Classifier not trained. Call train() first or load a saved model.")
        
        predictions = self.classifier.predict(X)
        probabilities = self.classifier.predict_proba(X)
        results = []
        
        for i, pred in enumerate(predictions):
            confidence = probabilities[i][np.where(self.classes_ == pred)[0][0]]
            results.append({
                'category': pred,
                'confidence': float(confidence),
                'category_index': int(np.where(self.classes_ == pred)[0][0])
            })
        
        return results

    def cross_validate(self, X, y, cv=5):
        if self.classifier is None:
            self.classifier = self._init_classifier()
        scores = cross_val_score(self.classifier, X, y, cv=cv)
        return {
            'scores': scores.tolist(),
            'mean_score': float(scores.mean()),
            'std_score': float(scores.std())
        }

    def save(self, filepath=None):
        filepath = filepath or CLASSIFIER_MODEL_PATH
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        model_data = {
            'classifier': self.classifier,
            'classifier_type': self.classifier_type,
            'classes_': self.classes_
        }
        joblib.dump(model_data, filepath)
        return filepath

    def load(self, filepath=None):
        filepath = filepath or CLASSIFIER_MODEL_PATH
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Classifier model not found at {filepath}")
        model_data = joblib.load(filepath)
        self.classifier = model_data['classifier']
        self.classifier_type = model_data.get('classifier_type', DEFAULT_CLASSIFIER)
        self.classes_ = model_data['classes_']
        return self
