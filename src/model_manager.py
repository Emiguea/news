import os
import sys
import time
import threading
import logging
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    BERT_MODEL_NAME,
    PRETRAINED_MODEL_PATH,
    BERT_MODEL_PATH,
    TFIDF_MODEL_PATH,
    CLASSIFIER_MODEL_PATH,
    DEFAULT_CLASSIFIER
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelStatus(Enum):
    NOT_LOADED = "not_loaded"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"


@dataclass
class LoadingProgress:
    model_name: str
    status: ModelStatus
    current_step: int = 0
    total_steps: int = 5
    message: str = ""
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    error: Optional[str] = None
    
    @property
    def duration(self) -> float:
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        elif self.start_time:
            return time.time() - self.start_time
        return 0.0
    
    @property
    def progress_percent(self) -> float:
        if self.total_steps > 0:
            return (self.current_step / self.total_steps) * 100
        return 0.0


class ModelManager:
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized') and self._initialized:
            return
        
        self._initialized = True
        self._loading_lock = threading.RLock()
        
        self._bert_extractor = None
        self._pretrained_classifier = None
        self._tfidf_vectorizer = None
        self._classifier = None
        
        self._status: Dict[str, ModelStatus] = {
            'bert': ModelStatus.NOT_LOADED,
            'pretrained': ModelStatus.NOT_LOADED,
            'tfidf': ModelStatus.NOT_LOADED,
            'classifier': ModelStatus.NOT_LOADED
        }
        
        self._progress: Dict[str, LoadingProgress] = {}
        self._warmup_done = False
        self._async_loading_thread = None
        
        self._on_load_callbacks: Dict[str, list] = {
            'bert': [],
            'pretrained': [],
            'tfidf': [],
            'classifier': []
        }
    
    def get_status(self, model_type: str = None) -> Dict[str, Any]:
        if model_type:
            status = self._status.get(model_type, ModelStatus.NOT_LOADED)
            progress = self._progress.get(model_type)
            return {
                'model': model_type,
                'status': status.value,
                'progress': progress.progress_percent if progress else 0.0,
                'message': progress.message if progress else '',
                'duration': progress.duration if progress else 0.0,
                'error': progress.error if progress else None
            }
        
        result = {
            'overall_ready': self._warmup_done and all(
                s == ModelStatus.READY for s in self._status.values()
            ),
            'models': {}
        }
        
        for model_type in self._status.keys():
            result['models'][model_type] = self.get_status(model_type)
        
        return result
    
    def is_ready(self, model_type: str) -> bool:
        return self._status.get(model_type) == ModelStatus.READY
    
    def wait_for_ready(self, model_type: str, timeout: float = 120.0) -> bool:
        start_time = time.time()
        check_interval = 0.1
        
        while time.time() - start_time < timeout:
            if self.is_ready(model_type):
                return True
            
            status = self._status.get(model_type)
            if status == ModelStatus.FAILED:
                return False
            
            time.sleep(check_interval)
        
        return False
    
    def _update_progress(self, model_type: str, step: int, message: str):
        if model_type in self._progress:
            self._progress[model_type].current_step = step
            self._progress[model_type].message = message
            logger.info(f"[{model_type}] {message} ({step}/{self._progress[model_type].total_steps})")
    
    def _load_bert_extractor(self) -> bool:
        model_type = 'bert'
        
        with self._loading_lock:
            if self._status[model_type] == ModelStatus.READY:
                return True
            if self._status[model_type] == ModelStatus.LOADING:
                return self.wait_for_ready(model_type)
            
            self._status[model_type] = ModelStatus.LOADING
            self._progress[model_type] = LoadingProgress(
                model_name='BERT Feature Extractor',
                status=ModelStatus.LOADING,
                total_steps=5,
                start_time=time.time()
            )
        
        try:
            self._update_progress(model_type, 1, "正在导入transformers库...")
            from transformers import AutoTokenizer, AutoModel
            
            self._update_progress(model_type, 2, "正在加载tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
            
            self._update_progress(model_type, 3, "正在加载BERT模型...")
            
            if os.path.exists(BERT_MODEL_PATH):
                model = AutoModel.from_pretrained(BERT_MODEL_PATH)
            else:
                model = AutoModel.from_pretrained(BERT_MODEL_NAME)
            
            self._update_progress(model_type, 4, "正在将模型移至设备...")
            import torch
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model.to(device)
            model.eval()
            
            self._update_progress(model_type, 5, "执行预热推理...")
            sample_input = tokenizer(
                "预热测试文本",
                max_length=16,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            ).to(device)
            
            with torch.no_grad():
                _ = model(**sample_input)
            
            with self._loading_lock:
                self._bert_extractor = (tokenizer, model, device)
                self._status[model_type] = ModelStatus.READY
                self._progress[model_type].status = ModelStatus.READY
                self._progress[model_type].end_time = time.time()
                self._progress[model_type].message = "加载完成"
            
            self._trigger_callbacks(model_type, success=True)
            logger.info(f"[{model_type}] BERT模型加载完成，耗时: {self._progress[model_type].duration:.2f}s")
            return True
            
        except Exception as e:
            with self._loading_lock:
                self._status[model_type] = ModelStatus.FAILED
                if model_type in self._progress:
                    self._progress[model_type].status = ModelStatus.FAILED
                    self._progress[model_type].error = str(e)
                    self._progress[model_type].end_time = time.time()
            
            logger.error(f"[{model_type}] BERT模型加载失败: {e}")
            self._trigger_callbacks(model_type, success=False, error=str(e))
            return False
    
    def _load_pretrained_classifier(self) -> bool:
        model_type = 'pretrained'
        
        with self._loading_lock:
            if self._status[model_type] == ModelStatus.READY:
                return True
            if self._status[model_type] == ModelStatus.LOADING:
                return self.wait_for_ready(model_type)
            
            self._status[model_type] = ModelStatus.LOADING
            self._progress[model_type] = LoadingProgress(
                model_name='Pretrained Classifier',
                status=ModelStatus.LOADING,
                total_steps=5,
                start_time=time.time()
            )
        
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch
            
            self._update_progress(model_type, 1, "正在检查本地模型...")
            
            model_path = PRETRAINED_MODEL_PATH
            model_exists = os.path.exists(model_path)
            
            if not model_exists:
                self._update_progress(model_type, 2, "本地模型不存在，将从HuggingFace下载基础模型...")
            else:
                self._update_progress(model_type, 2, "正在加载本地模型...")
            
            from config import CATEGORIES
            id2label = {i: label for i, label in enumerate(CATEGORIES)}
            label2id = {label: i for i, label in enumerate(CATEGORIES)}
            
            if model_exists:
                self._update_progress(model_type, 3, "加载tokenizer...")
                tokenizer = AutoTokenizer.from_pretrained(model_path)
                
                self._update_progress(model_type, 4, "加载分类模型...")
                model = AutoModelForSequenceClassification.from_pretrained(model_path)
            else:
                from config import NUM_CLASSES
                self._update_progress(model_type, 3, "从HuggingFace下载基础模型...")
                tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
                
                self._update_progress(model_type, 4, "初始化分类器...")
                model = AutoModelForSequenceClassification.from_pretrained(
                    BERT_MODEL_NAME,
                    num_labels=NUM_CLASSES,
                    id2label=id2label,
                    label2id=label2id
                )
            
            self._update_progress(model_type, 5, "模型部署与预热...")
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model.to(device)
            model.eval()
            
            sample_input = tokenizer(
                "预热测试",
                max_length=16,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            ).to(device)
            
            with torch.no_grad():
                _ = model(**sample_input)
            
            with self._loading_lock:
                self._pretrained_classifier = (tokenizer, model, device, id2label, label2id)
                self._status[model_type] = ModelStatus.READY
                self._progress[model_type].status = ModelStatus.READY
                self._progress[model_type].end_time = time.time()
                self._progress[model_type].message = "加载完成"
            
            self._trigger_callbacks(model_type, success=True)
            logger.info(f"[{model_type}] 预训练分类器加载完成，耗时: {self._progress[model_type].duration:.2f}s")
            return True
            
        except Exception as e:
            with self._loading_lock:
                self._status[model_type] = ModelStatus.FAILED
                if model_type in self._progress:
                    self._progress[model_type].status = ModelStatus.FAILED
                    self._progress[model_type].error = str(e)
                    self._progress[model_type].end_time = time.time()
            
            logger.error(f"[{model_type}] 预训练分类器加载失败: {e}")
            self._trigger_callbacks(model_type, success=False, error=str(e))
            return False
    
    def _load_tfidf_and_classifier(self) -> bool:
        tfidf_type = 'tfidf'
        classifier_type = 'classifier'
        
        with self._loading_lock:
            if self._status[tfidf_type] == ModelStatus.READY and self._status[classifier_type] == ModelStatus.READY:
                return True
            
            self._status[tfidf_type] = ModelStatus.LOADING
            self._status[classifier_type] = ModelStatus.LOADING
            
            self._progress[tfidf_type] = LoadingProgress(
                model_name='TF-IDF Vectorizer',
                status=ModelStatus.LOADING,
                total_steps=3,
                start_time=time.time()
            )
            self._progress[classifier_type] = LoadingProgress(
                model_name='Classifier',
                status=ModelStatus.LOADING,
                total_steps=3,
                start_time=time.time()
            )
        
        try:
            import joblib
            
            self._update_progress(tfidf_type, 1, "正在加载TF-IDF模型...")
            if os.path.exists(TFIDF_MODEL_PATH):
                self._tfidf_vectorizer = joblib.load(TFIDF_MODEL_PATH)
                with self._loading_lock:
                    self._status[tfidf_type] = ModelStatus.READY
                    self._progress[tfidf_type].status = ModelStatus.READY
                    self._progress[tfidf_type].end_time = time.time()
                self._update_progress(tfidf_type, 2, "TF-IDF加载完成")
                self._update_progress(classifier_type, 1, "正在加载分类器...")
            else:
                logger.warning("TF-IDF模型不存在，需要先训练")
                with self._loading_lock:
                    self._status[tfidf_type] = ModelStatus.NOT_LOADED
            
            if os.path.exists(CLASSIFIER_MODEL_PATH):
                classifier_data = joblib.load(CLASSIFIER_MODEL_PATH)
                self._classifier = classifier_data
                with self._loading_lock:
                    self._status[classifier_type] = ModelStatus.READY
                    self._progress[classifier_type].status = ModelStatus.READY
                    self._progress[classifier_type].end_time = time.time()
                self._update_progress(classifier_type, 2, "分类器加载完成")
            else:
                logger.warning("分类器模型不存在，需要先训练")
                with self._loading_lock:
                    self._status[classifier_type] = ModelStatus.NOT_LOADED
            
            self._trigger_callbacks(tfidf_type, success=True)
            self._trigger_callbacks(classifier_type, success=True)
            
            return True
            
        except Exception as e:
            logger.error(f"加载传统模型失败: {e}")
            with self._loading_lock:
                self._status[tfidf_type] = ModelStatus.FAILED
                self._status[classifier_type] = ModelStatus.FAILED
            return False
    
    def warmup(
        self,
        load_bert: bool = False,
        load_pretrained: bool = False,
        load_tfidf: bool = True,
        async_mode: bool = False,
        on_complete: Optional[Callable] = None
    ) -> Dict[str, Any]:
        logger.info("=" * 60)
        logger.info("开始模型预热...")
        logger.info("=" * 60)
        
        if async_mode:
            def _warmup_task():
                try:
                    self._do_warmup(load_bert, load_pretrained, load_tfidf)
                    if on_complete:
                        on_complete(success=True)
                except Exception as e:
                    logger.error(f"异步预热失败: {e}")
                    if on_complete:
                        on_complete(success=False, error=str(e))
            
            self._async_loading_thread = threading.Thread(target=_warmup_task, daemon=True)
            self._async_loading_thread.start()
            
            return {
                'mode': 'async',
                'message': '模型正在后台异步加载',
                'check_status': '使用 get_status() 查看加载进度'
            }
        else:
            self._do_warmup(load_bert, load_pretrained, load_tfidf)
            return self.get_status()
    
    def _do_warmup(self, load_bert: bool, load_pretrained: bool, load_tfidf: bool):
        if load_bert:
            logger.info("\n[1/3] 加载BERT特征提取器...")
            self._load_bert_extractor()
        
        if load_pretrained:
            logger.info("\n[2/3] 加载预训练分类器...")
            self._load_pretrained_classifier()
        
        if load_tfidf:
            logger.info("\n[3/3] 加载传统模型(TF-IDF + Classifier)...")
            self._load_tfidf_and_classifier()
        
        self._warmup_done = True
        
        logger.info("\n" + "=" * 60)
        logger.info("模型预热完成!")
        for model_type, status in self._status.items():
            if model_type in self._progress:
                dur = self._progress[model_type].duration
                logger.info(f"  - {model_type}: {status.value} (耗时: {dur:.2f}s)")
            else:
                logger.info(f"  - {model_type}: {status.value}")
        logger.info("=" * 60)
    
    def add_callback(self, model_type: str, callback: Callable):
        if model_type in self._on_load_callbacks:
            self._on_load_callbacks[model_type].append(callback)
    
    def _trigger_callbacks(self, model_type: str, success: bool, error: str = None):
        if model_type not in self._on_load_callbacks:
            return
        
        for callback in self._on_load_callbacks[model_type]:
            try:
                callback(success=success, error=error)
            except Exception as e:
                logger.error(f"Callback执行失败: {e}")
    
    def get_bert_extractor(self):
        if not self.is_ready('bert'):
            raise RuntimeError(
                f"BERT模型未就绪 (状态: {self._status['bert'].value}). "
                "请先调用 warmup(load_bert=True)"
            )
        return self._bert_extractor
    
    def get_pretrained_classifier(self):
        if not self.is_ready('pretrained'):
            raise RuntimeError(
                f"预训练分类器未就绪 (状态: {self._status['pretrained'].value}). "
                "请先调用 warmup(load_pretrained=True)"
            )
        return self._pretrained_classifier
    
    def get_tfidf_vectorizer(self):
        if not self.is_ready('tfidf'):
            raise RuntimeError(
                f"TF-IDF模型未就绪 (状态: {self._status['tfidf'].value}). "
                "请先训练模型"
            )
        return self._tfidf_vectorizer
    
    def get_classifier(self):
        if not self.is_ready('classifier'):
            raise RuntimeError(
                f"分类器未就绪 (状态: {self._status['classifier'].value}). "
                "请先训练模型"
            )
        return self._classifier


def create_warmup_manager():
    return ModelManager()
