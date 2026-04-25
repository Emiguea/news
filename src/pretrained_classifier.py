import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import List, Optional, Dict, Any, Tuple
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CATEGORIES,
    NUM_CLASSES,
    PRETRAINED_MODEL_PATH,
    PRETRAINED_MAX_LENGTH,
    PRETRAINED_BATCH_SIZE,
    PRETRAINED_EPOCHS,
    PRETRAINED_LEARNING_RATE,
    PRETRAINED_WARMUP_RATIO,
    PRETRAINED_WEIGHT_DECAY,
    CONFIDENCE_THRESHOLD,
    TITLE_WEIGHT,
    RANDOM_STATE
)


class NewsDataset(Dataset):
    def __init__(self, texts, labels=None, tokenizer=None, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0)
        }
        
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return item


class PretrainedNewsClassifier:
    def __init__(
        self,
        model_name: str = 'hfl/chinese-roberta-wwm-ext',
        num_classes: int = None,
        max_length: int = None,
        device: str = None
    ):
        self.model_name = model_name
        self.num_classes = num_classes or NUM_CLASSES
        self.max_length = max_length or PRETRAINED_MAX_LENGTH
        self.id2label = {i: label for i, label in enumerate(CATEGORIES)}
        self.label2id = {label: i for i, label in enumerate(CATEGORIES)}
        
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        self.tokenizer = None
        self.model = None
        self.is_trained = False
        self.training_history = []
    
    def load_model(self, model_path: str = None):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        
        model_path = model_path or PRETRAINED_MODEL_PATH
        
        if os.path.exists(model_path):
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=self.num_classes,
                id2label=self.id2label,
                label2id=self.label2id
            )
        
        self.model.to(self.device)
        self.is_trained = os.path.exists(model_path)
        return self
    
    def _prepare_data(
        self,
        titles: List[Optional[str]],
        contents: List[str],
        labels: Optional[List[str]] = None,
        title_weight: float = None
    ) -> Tuple[List[str], Optional[List[int]]]:
        weight = title_weight or TITLE_WEIGHT
        texts = []
        
        for title, content in zip(titles, contents):
            if title and title.strip():
                combined_text = f"{title} " * int(weight) + content
            else:
                combined_text = content
            texts.append(combined_text)
        
        label_ids = None
        if labels is not None:
            label_ids = [self.label2id[label] for label in labels]
        
        return texts, label_ids
    
    def train(
        self,
        titles: List[Optional[str]],
        contents: List[str],
        labels: List[str],
        validation_split: float = 0.2,
        epochs: int = None,
        batch_size: int = None,
        learning_rate: float = None,
        warmup_ratio: float = None,
        weight_decay: float = None
    ) -> Dict[str, Any]:
        if self.tokenizer is None or self.model is None:
            self.load_model()
        
        epochs = epochs or PRETRAINED_EPOCHS
        batch_size = batch_size or PRETRAINED_BATCH_SIZE
        learning_rate = learning_rate or PRETRAINED_LEARNING_RATE
        warmup_ratio = warmup_ratio or PRETRAINED_WARMUP_RATIO
        weight_decay = weight_decay or PRETRAINED_WEIGHT_DECAY
        
        texts, label_ids = self._prepare_data(titles, contents, labels)
        
        if validation_split > 0:
            train_texts, val_texts, train_labels, val_labels = train_test_split(
                texts, label_ids, test_size=validation_split,
                random_state=RANDOM_STATE, stratify=label_ids
            )
        else:
            train_texts, val_texts = texts, None
            train_labels, val_labels = label_ids, None
        
        train_dataset = NewsDataset(train_texts, train_labels, self.tokenizer, self.max_length)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        from transformers import AdamW, get_linear_schedule_with_warmup
        
        total_steps = len(train_loader) * epochs
        warmup_steps = int(total_steps * warmup_ratio)
        
        optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        best_val_accuracy = 0.0
        self.training_history = []
        
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            train_preds = []
            train_true = []
            
            for batch in train_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                self.model.zero_grad()
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                logits = outputs.logits
                
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                
                preds = torch.argmax(logits, dim=1)
                train_preds.extend(preds.cpu().numpy())
                train_true.extend(labels.cpu().numpy())
            
            avg_loss = total_loss / len(train_loader)
            train_accuracy = accuracy_score(train_true, train_preds)
            
            epoch_stats = {
                'epoch': epoch + 1,
                'train_loss': avg_loss,
                'train_accuracy': train_accuracy
            }
            
            if val_texts is not None and val_labels is not None:
                val_results = self._evaluate(val_texts, val_labels, batch_size)
                epoch_stats.update(val_results)
                
                if val_results['val_accuracy'] > best_val_accuracy:
                    best_val_accuracy = val_results['val_accuracy']
            
            self.training_history.append(epoch_stats)
            msg = (f"Epoch {epoch + 1}/{epochs} - "
                   f"Loss: {avg_loss:.4f}, "
                   f"Train Acc: {train_accuracy:.4f}")
            if 'val_accuracy' in epoch_stats:
                val_acc = epoch_stats['val_accuracy']
                msg += f", Val Acc: {val_acc:.4f}"
            print(msg)
        
        self.is_trained = True
        
        return {
            'history': self.training_history,
            'best_val_accuracy': best_val_accuracy,
            'train_size': len(train_texts),
            'val_size': len(val_texts) if val_texts else 0
        }
    
    def _evaluate(self, texts: List[str], labels: List[int], batch_size: int) -> Dict[str, float]:
        self.model.eval()
        
        dataset = NewsDataset(texts, labels, self.tokenizer, self.max_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels_batch = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels_batch.cpu().numpy())
        
        accuracy = accuracy_score(all_labels, all_preds)
        report = classification_report(all_labels, all_preds, target_names=CATEGORIES, output_dict=True)
        
        return {
            'val_accuracy': accuracy,
            'val_report': report
        }
    
    def predict(
        self,
        title: Optional[str],
        content: str
    ) -> Dict[str, Any]:
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first or load a saved model.")
        
        texts, _ = self._prepare_data([title], [content])
        
        self.model.eval()
        
        encoding = self.tokenizer(
            texts[0],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            
            pred_idx = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][pred_idx].item()
            category = self.id2label[pred_idx]
        
        return {
            'category': category,
            'category_index': pred_idx,
            'confidence': confidence,
            'probabilities': {self.id2label[i]: float(prob) for i, prob in enumerate(probabilities[0].cpu().numpy())}
        }
    
    def predict_batch(
        self,
        titles: List[Optional[str]],
        contents: List[str]
    ) -> List[Dict[str, Any]]:
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first or load a saved model.")
        
        texts, _ = self._prepare_data(titles, contents)
        
        self.model.eval()
        
        dataset = NewsDataset(texts, None, self.tokenizer, self.max_length)
        dataloader = DataLoader(dataset, batch_size=PRETRAINED_BATCH_SIZE, shuffle=False)
        
        all_results = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1)
                
                pred_indices = torch.argmax(probabilities, dim=1).cpu().numpy()
                confidences = torch.max(probabilities, dim=1).values.cpu().numpy()
                
                for i, (pred_idx, confidence) in enumerate(zip(pred_indices, confidences)):
                    all_results.append({
                        'category': self.id2label[pred_idx],
                        'category_index': int(pred_idx),
                        'confidence': float(confidence),
                        'probabilities': {self.id2label[j]: float(prob) for j, prob in enumerate(probabilities[i].cpu().numpy())}
                    })
        
        return all_results
    
    def predict_with_threshold(
        self,
        title: Optional[str],
        content: str,
        threshold: float = None
    ) -> Dict[str, Any]:
        threshold = threshold or CONFIDENCE_THRESHOLD
        result = self.predict(title, content)
        
        needs_review = result['confidence'] < threshold
        result['needs_review'] = needs_review
        result['threshold'] = threshold
        
        return result
    
    def save(self, filepath: str = None):
        filepath = filepath or PRETRAINED_MODEL_PATH
        
        if self.model is None:
            raise ValueError("Model not loaded")
        
        os.makedirs(filepath, exist_ok=True)
        self.model.save_pretrained(filepath)
        self.tokenizer.save_pretrained(filepath)
        return filepath
    
    def load(self, filepath: str = None):
        return self.load_model(filepath)
