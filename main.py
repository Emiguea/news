import os
import sys
import click
import threading
import numpy as np
import logging
from contextlib import contextmanager
from typing import Optional, Dict, Any

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.classifier import NewsClassifier
from src.bert_feature_extractor import BERTFeatureExtractor, HybridFeatureExtractor
from src.pretrained_classifier import PretrainedNewsClassifier
from src.hard_example_miner import HardExampleMiner, IncrementalLearner
from src.model_manager import ModelManager, ModelStatus
from src.database import Database
from config import (
    CATEGORIES,
    DEFAULT_CLASSIFIER,
    TFIDF_MODEL_PATH,
    CLASSIFIER_MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    PRETRAINED_MODEL_PATH,
    INCREMENTAL_LEARNING_ENABLED,
    MIN_HARD_EXAMPLE_SAMPLES
)

_global_model_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    global _global_model_manager
    if _global_model_manager is None:
        _global_model_manager = ModelManager()
    return _global_model_manager


class EnhancedNewsClassificationSystem:
    def __init__(self, classifier_type=DEFAULT_CLASSIFIER, use_bert=False, use_pretrained=False):
        self.classifier_type = classifier_type
        self.use_bert = use_bert
        self.use_pretrained = use_pretrained
        
        self.preprocessor = TextPreprocessor()
        self.feature_extractor = None
        self.bert_extractor = None
        self.classifier = None
        self.pretrained_classifier = None
        self.db = Database()
        self.hard_miner = HardExampleMiner()
        self.incremental_learner = None
        
        self.is_trained = False
        self._model_lock = threading.Lock()
        self._disposed = False
        
        self._init_components()
    
    def _init_components(self):
        if self.use_pretrained:
            self.pretrained_classifier = PretrainedNewsClassifier()
            self.incremental_learner = IncrementalLearner(self.pretrained_classifier)
        else:
            if self.use_bert:
                self.bert_extractor = BERTFeatureExtractor()
                self.feature_extractor = HybridFeatureExtractor(use_bert=True, use_tfidf=False)
                self.incremental_learner = IncrementalLearner(None)
            else:
                self.feature_extractor = FeatureExtractor()
            
            self.classifier = NewsClassifier(classifier_type=self.classifier_type)
            if self.classifier and self.incremental_learner is None:
                self.incremental_learner = IncrementalLearner(self.classifier)
    
    def _load_models(self):
        try:
            if self.use_pretrained:
                self.pretrained_classifier.load()
                self.is_trained = True
                return True
            else:
                if self.use_bert:
                    pass
                else:
                    self.feature_extractor.load()
                
                self.classifier.load()
                self.is_trained = True
                return True
        except FileNotFoundError:
            return False
    
    def _ensure_models_loaded(self):
        if not self.is_trained:
            with self._model_lock:
                if not self.is_trained:
                    manager = get_model_manager()
                    
                    model_type = None
                    if self.use_pretrained:
                        model_type = 'pretrained'
                    elif self.use_bert:
                        model_type = 'bert'
                    else:
                        model_type = 'classifier'
                    
                    status = manager.get_status(model_type)
                    current_status = status['status']
                    
                    if current_status == ModelStatus.LOADING.value:
                        click.echo(f"⏳ 模型正在加载中 ({model_type})，请稍候...")
                        click.echo(f"   当前进度: {status['progress']:.1f}% - {status['message']}")
                        click.echo(f"   建议: 使用 `python main.py warmup` 在服务启动前预热模型")
                        
                        if not manager.wait_for_ready(model_type, timeout=120.0):
                            raise TimeoutError(
                                f"模型加载超时 ({model_type})。"
                                f"当前状态: {manager.get_status(model_type)}"
                            )
                        self.is_trained = True
                        
                    elif current_status == ModelStatus.FAILED.value:
                        raise RuntimeError(
                            f"模型加载失败 ({model_type}): {status.get('error', '未知错误')}\n"
                            f"建议: 重新运行 `python main.py warmup`"
                        )
                        
                    elif current_status == ModelStatus.NOT_LOADED.value:
                        click.echo(f"\n⚠️  警告: 模型 {model_type} 未预热!")
                        click.echo(f"   这将导致首次请求阻塞数秒至数十秒（模型下载+初始化）")
                        click.echo(f"   强烈建议: 先运行 `python main.py warmup` 显式预热\n")
                        
                        if not self._load_models():
                            raise ValueError("模型未训练，请先执行 train 命令训练模型。")
                        self.is_trained = True
                        
                    elif current_status == ModelStatus.READY.value:
                        self.is_trained = True
    
    def train_from_database(self, classifier_type=None, epochs=None, batch_size=None):
        if classifier_type:
            self.classifier_type = classifier_type
            if not self.use_pretrained:
                self.classifier = NewsClassifier(classifier_type=classifier_type)
        
        click.echo("正在从数据库加载训练数据...")
        titles, contents, labels = self.db.get_training_data_with_titles()
        
        if len(contents) == 0:
            raise ValueError("数据库中没有训练数据，请先添加新闻语料。")
        
        click.echo(f"加载了 {len(contents)} 条训练数据")
        
        if self.use_pretrained:
            click.echo("正在使用预训练语言模型进行端到端微调...")
            results = self.pretrained_classifier.train(
                titles=titles,
                contents=contents,
                labels=labels,
                epochs=epochs,
                batch_size=batch_size
            )
            
            click.echo(f"\n训练完成!")
            click.echo(f"训练集大小: {results['train_size']}")
            click.echo(f"验证集大小: {results['val_size']}")
            if results['best_val_accuracy'] > 0:
                click.echo(f"最佳验证准确率: {results['best_val_accuracy']:.4f}")
            
            click.echo("\n训练历史:")
            for epoch_stats in results['history']:
                click.echo(f"  Epoch {epoch_stats['epoch']}: "
                          f"Loss={epoch_stats['train_loss']:.4f}, "
                          f"Train Acc={epoch_stats['train_accuracy']:.4f}"
                          f"{f', Val Acc={epoch_stats.get(\"val_accuracy\", 0):.4f}' if 'val_accuracy' in epoch_stats else ''}")
            
            click.echo("正在保存模型...")
            self.pretrained_classifier.save()
            click.echo(f"预训练模型已保存至: {PRETRAINED_MODEL_PATH}")
            
        else:
            click.echo("正在进行文本预处理...")
            processed_texts = []
            for title, content in zip(titles, contents):
                full_text = f"{title or ''} {content}".strip()
                processed = self.preprocessor.tokenize_for_tfidf(full_text)
                processed_texts.append(processed)
            
            if self.use_bert:
                click.echo("正在提取BERT语义向量特征...")
                from src.bert_feature_extractor import HybridFeatureExtractor
                self.feature_extractor = HybridFeatureExtractor(use_bert=True, use_tfidf=False)
                self.feature_extractor.load_bert()
                X = self.feature_extractor.extract_batch(contents, titles)
                click.echo(f"特征维度: {X.shape[1]}")
            else:
                click.echo("正在提取TF-IDF特征...")
                X = self.feature_extractor.fit_transform(processed_texts)
                click.echo(f"特征维度: {X.shape[1]}")
            
            click.echo(f"正在训练 {self.classifier_type} 模型...")
            results = self.classifier.train(X, labels, validation=True)
            
            click.echo(f"\n训练完成!")
            click.echo(f"训练集大小: {results['train_size']}")
            click.echo(f"测试集大小: {results['test_size']}")
            click.echo(f"测试集准确率: {results['accuracy']:.4f}")
            click.echo(f"\n分类报告:\n{results['classification_report']}")
            
            click.echo("正在保存模型...")
            if not self.use_bert:
                self.feature_extractor.save()
                click.echo(f"TF-IDF模型已保存至: {TFIDF_MODEL_PATH}")
            self.classifier.save()
            click.echo(f"分类器模型已保存至: {CLASSIFIER_MODEL_PATH}")
        
        self.is_trained = True
        return results
    
    def classify(self, text, title=None, threshold=None):
        self._ensure_models_loaded()
        
        threshold = threshold or CONFIDENCE_THRESHOLD
        margin = 0.0
        
        if self.use_pretrained:
            result = self.pretrained_classifier.predict_with_threshold(title, text, threshold)
            
            if 'probabilities' in result:
                probs = result['probabilities']
                if len(probs) >= 2:
                    sorted_probs = sorted(probs.values(), reverse=True)
                    margin = sorted_probs[0] - sorted_probs[1]
            
        else:
            if self.use_bert:
                features = self.feature_extractor.extract(text, title)
                X = features.reshape(1, -1)
            else:
                full_text = f"{title or ''} {text}".strip()
                processed = self.preprocessor.tokenize_for_tfidf(full_text)
                X = self.feature_extractor.transform([processed])
            
            results = self.classifier.predict_with_confidence(X)
            result = results[0]
            
            all_probs = self.classifier.predict_proba(X)
            if hasattr(self.classifier, 'classes_'):
                sorted_indices = np.argsort(all_probs[0])[::-1]
                if len(sorted_indices) >= 2:
                    margin = all_probs[0][sorted_indices[0]] - all_probs[0][sorted_indices[1]]
            
            needs_review = result['confidence'] < threshold
            result['needs_review'] = needs_review
            result['threshold'] = threshold
        
        is_hard, metadata = self.hard_miner.is_hard_example(
            confidence=result['confidence'],
            predicted_category=result['category'],
            all_probabilities=result.get('probabilities')
        )
        
        if margin > 0:
            result['margin'] = margin
        
        result['is_hard_example'] = is_hard
        
        self.db.add_classification_result_with_review(
            title=title,
            content=text,
            predicted_category=result['category'],
            confidence=result['confidence'],
            classifier_type='pretrained' if self.use_pretrained else self.classifier_type,
            needs_review=result['needs_review'],
            is_hard_example=is_hard,
            margin=margin if margin > 0 else None
        )
        
        return result
    
    def add_corpus(self, title, content, category, source=None):
        if category not in CATEGORIES:
            raise ValueError(f"无效的分类类别。有效类别: {CATEGORIES}")
        
        news_id = self.db.add_news_corpus(
            title=title,
            content=content,
            category=category,
            source=source
        )
        return news_id
    
    def get_pending_reviews(self, limit=100, priority=None):
        return self.db.get_pending_reviews(limit=limit, priority=priority)
    
    def submit_review(self, review_id, actual_category, reviewed_by=None, review_notes=None):
        if actual_category not in CATEGORIES:
            raise ValueError(f"无效的分类类别。有效类别: {CATEGORIES}")
        
        success = self.db.update_review_result(review_id, actual_category, reviewed_by, review_notes)
        
        if success and INCREMENTAL_LEARNING_ENABLED and self.incremental_learner:
            pending_reviews = self.db.get_pending_reviews(limit=1)
            if self.incremental_learner.should_update() or len(pending_reviews) >= MIN_HARD_EXAMPLE_SAMPLES:
                pass
        
        return success
    
    def get_review_statistics(self):
        return self.db.get_review_statistics()
    
    def get_statistics(self):
        return self.db.get_corpus_statistics()
    
    def get_recent_results(self, limit=10):
        return self.db.get_classification_results(limit=limit)
    
    def run_incremental_update(self):
        if not INCREMENTAL_LEARNING_ENABLED:
            click.echo("增量学习未启用")
            return None
        
        hard_examples = self.db.get_hard_examples_for_training()
        
        if not hard_examples:
            click.echo("没有已标注的难例用于增量学习")
            return None
        
        click.echo(f"发现 {len(hard_examples)} 个已标注的难例")
        
        if self.use_pretrained and self.pretrained_classifier:
            titles = [h['title'] for h in hard_examples]
            contents = [h['content'] for h in hard_examples]
            labels = [h['actual_category'] for h in hard_examples]
            
            click.echo("开始增量学习...")
            results = self.pretrained_classifier.train(
                titles=titles,
                contents=contents,
                labels=labels,
                validation_split=0.1,
                epochs=1
            )
            
            self.pretrained_classifier.save()
            click.echo(f"增量学习完成，模型已保存")
            return results
        
        return None
    
    def close(self):
        if not self._disposed:
            if hasattr(self, 'db') and self.db:
                self.db.close()
            self._disposed = True
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


@click.group()
def cli():
    """新闻文本自动分类系统 - 增强版"""
    pass


@cli.command()
@click.option('--classifier', '-c', default=DEFAULT_CLASSIFIER,
              type=click.Choice(['naive_bayes', 'svm']),
              help=f'分类器类型 (默认: {DEFAULT_CLASSIFIER})')
@click.option('--use-bert', '-b', is_flag=True,
              help='使用BERT语义向量代替TF-IDF')
@click.option('--use-pretrained', '-p', is_flag=True,
              help='使用预训练语言模型进行端到端微调')
@click.option('--epochs', '-e', default=None, type=int,
              help='训练轮数 (仅用于预训练模型)')
@click.option('--batch-size', '-bs', default=None, type=int,
              help='批大小 (仅用于预训练模型)')
def train(classifier, use_bert, use_pretrained, epochs, batch_size):
    """使用数据库中的语料训练模型"""
    with EnhancedNewsClassificationSystem(
        classifier_type=classifier,
        use_bert=use_bert,
        use_pretrained=use_pretrained
    ) as system:
        try:
            system.train_from_database(epochs=epochs, batch_size=batch_size)
        except Exception as e:
            click.echo(f"训练失败: {str(e)}", err=True)
            sys.exit(1)


@cli.command()
@click.option('--title', '-t', default=None, help='新闻标题')
@click.option('--content', '-c', required=True, help='新闻正文')
@click.option('--classifier', '-m', default=DEFAULT_CLASSIFIER,
              type=click.Choice(['naive_bayes', 'svm']),
              help=f'分类器类型 (默认: {DEFAULT_CLASSIFIER})')
@click.option('--use-bert', '-b', is_flag=True,
              help='使用BERT语义向量')
@click.option('--use-pretrained', '-p', is_flag=True,
              help='使用预训练语言模型')
@click.option('--threshold', '-th', default=None, type=float,
              help=f'置信度阈值 (默认: {CONFIDENCE_THRESHOLD})')
def classify(title, content, classifier, use_bert, use_pretrained, threshold):
    """对新闻文本进行分类"""
    with EnhancedNewsClassificationSystem(
        classifier_type=classifier,
        use_bert=use_bert,
        use_pretrained=use_pretrained
    ) as system:
        try:
            result = system.classify(content, title=title, threshold=threshold)
            click.echo("\n" + "="*60)
            click.echo("分类结果")
            click.echo("="*60)
            if title:
                click.echo(f"标题: {title}")
            click.echo(f"正文: {content[:100]}{'...' if len(content) > 100 else ''}")
            click.echo(f"\n预测类别: {result['category']}")
            click.echo(f"置信度: {result['confidence']:.2%}")
            
            if result.get('margin'):
                click.echo(f"类别边距: {result['margin']:.2%}")
            
            click.echo(f"\n置信度阈值: {result['threshold']:.2%}")
            
            if result['needs_review']:
                click.echo(f"状态: ⚠️  需要人工审核")
            else:
                click.echo(f"状态: ✓ 自动通过")
            
            if result['is_hard_example']:
                click.echo(f"难例标记: 是 (已记录用于后续优化)")
            
            click.echo("="*60)
        except Exception as e:
            click.echo(f"分类失败: {str(e)}", err=True)
            sys.exit(1)


@cli.command()
@click.option('--title', '-t', default=None, help='新闻标题')
@click.option('--content', '-c', required=True, help='新闻正文')
@click.option('--category', '-cat', required=True,
              type=click.Choice(CATEGORIES),
              help='新闻分类')
@click.option('--source', '-s', default=None, help='新闻来源')
def add(title, content, category, source):
    """添加新闻到训练语料库"""
    with EnhancedNewsClassificationSystem() as system:
        try:
            news_id = system.add_corpus(title, content, category, source)
            click.echo(f"成功添加新闻到语料库，ID: {news_id}")
        except Exception as e:
            click.echo(f"添加失败: {str(e)}", err=True)
            sys.exit(1)


@cli.group()
def review():
    """人工审核相关命令"""
    pass


@review.command()
@click.option('--limit', '-l', default=50, help='显示条数 (默认: 50)')
@click.option('--priority', '-p', default=None, type=int,
              help='按优先级筛选 (1=低, 2=中, 3=高)')
def list(limit, priority):
    """列出待审核的分类结果"""
    with EnhancedNewsClassificationSystem() as system:
        try:
            results = system.get_pending_reviews(limit=limit, priority=priority)
            
            if not results:
                click.echo("没有待审核的项目")
                return
            
            stats = system.get_review_statistics()
            click.echo(f"\n待审核统计: 共 {stats['pending']} 条, 已审核 {stats['reviewed']} 条")
            if stats['by_priority']:
                click.echo(f"按优先级: {stats['by_priority']}")
            
            click.echo("\n" + "="*80)
            click.echo("待审核列表")
            click.echo("="*80)
            
            for i, result in enumerate(results, 1):
                click.echo(f"\n[{i}] 审核ID: {result['id']}")
                click.echo(f"    优先级: {'高' if result['priority'] == 3 else '中' if result['priority'] == 2 else '低'}")
                if result.get('title'):
                    click.echo(f"    标题: {result['title']}")
                click.echo(f"    正文: {result['content'][:80]}...")
                click.echo(f"    预测: {result['predicted_category']} "
                          f"(置信度: {result['confidence']:.2%})")
                click.echo(f"    时间: {result['created_at']}")
            
            click.echo("="*80)
        except Exception as e:
            click.echo(f"获取待审核列表失败: {str(e)}", err=True)
            sys.exit(1)


@review.command()
@click.option('--review-id', '-id', required=True, type=int,
              help='审核项目ID')
@click.option('--actual-category', '-cat', required=True,
              type=click.Choice(CATEGORIES),
              help='实际分类')
@click.option('--reviewed-by', '-r', default=None, help='审核人')
@click.option('--notes', '-n', default=None, help='审核备注')
def submit(review_id, actual_category, reviewed_by, notes):
    """提交人工审核结果"""
    with EnhancedNewsClassificationSystem() as system:
        try:
            success = system.submit_review(review_id, actual_category, reviewed_by, notes)
            if success:
                click.echo(f"审核结果已提交: 审核ID={review_id}, 实际分类={actual_category}")
                click.echo("该样本将被用于后续模型优化")
            else:
                click.echo("提交失败")
        except Exception as e:
            click.echo(f"提交审核失败: {str(e)}", err=True)
            sys.exit(1)


@review.command()
def stats():
    """查看审核统计信息"""
    with EnhancedNewsClassificationSystem() as system:
        try:
            stats_data = system.get_review_statistics()
            click.echo("\n" + "="*50)
            click.echo("审核统计")
            click.echo("="*50)
            click.echo(f"待审核: {stats_data['pending']} 条")
            click.echo(f"已审核: {stats_data['reviewed']} 条")
            if stats_data['by_priority']:
                click.echo("\n待审核按优先级分布:")
                for priority, count in stats_data['by_priority'].items():
                    priority_name = '高' if priority == 3 else '中' if priority == 2 else '低'
                    click.echo(f"  {priority_name}优先级 ({priority}): {count} 条")
            click.echo("="*50)
        except Exception as e:
            click.echo(f"获取统计信息失败: {str(e)}", err=True)
            sys.exit(1)


@cli.command()
@click.option('--use-pretrained', '-p', is_flag=True,
              help='使用预训练语言模型进行增量学习')
def incremental_update(use_pretrained):
    """执行增量学习更新模型"""
    with EnhancedNewsClassificationSystem(use_pretrained=use_pretrained) as system:
        try:
            click.echo("开始执行增量学习...")
            results = system.run_incremental_update()
            if results:
                click.echo("增量学习完成")
            else:
                click.echo("暂无可用的增量学习数据")
        except Exception as e:
            click.echo(f"增量学习失败: {str(e)}", err=True)
            sys.exit(1)


@cli.command()
def stats():
    """查看语料库统计信息"""
    with EnhancedNewsClassificationSystem() as system:
        try:
            stats_data = system.get_statistics()
            click.echo("\n" + "="*50)
            click.echo("语料库统计")
            click.echo("="*50)
            click.echo(f"总条数: {stats_data['total']}")
            click.echo("\n按分类统计:")
            for category, count in stats_data['by_category'].items():
                click.echo(f"  {category}: {count} 条")
            click.echo("="*50)
        except Exception as e:
            click.echo(f"获取统计信息失败: {str(e)}", err=True)
            sys.exit(1)


@cli.command()
@click.option('--limit', '-l', default=10, help='显示条数 (默认: 10)')
def history(limit):
    """查看最近的分类记录"""
    with EnhancedNewsClassificationSystem() as system:
        try:
            results = system.get_recent_results(limit=limit)
            click.echo("\n" + "="*70)
            click.echo(f"最近 {len(results)} 条分类记录")
            click.echo("="*70)
            for i, result in enumerate(results, 1):
                click.echo(f"\n[{i}] ID: {result['id']}")
                if result.get('title'):
                    click.echo(f"    标题: {result['title']}")
                click.echo(f"    正文: {result['content'][:50]}...")
                click.echo(f"    预测: {result['predicted_category']} "
                          f"(置信度: {result['confidence']:.2%})")
                if result.get('actual_category'):
                    click.echo(f"    实际: {result['actual_category']}")
                if result.get('needs_review'):
                    status = f"待审核 ({result.get('review_status', 'pending')})"
                    click.echo(f"    审核状态: {status}")
                if result.get('is_hard_example'):
                    click.echo(f"    难例标记: 是")
                click.echo(f"    时间: {result['created_at']}")
            click.echo("="*70)
        except Exception as e:
            click.echo(f"获取历史记录失败: {str(e)}", err=True)
            sys.exit(1)


@cli.command()
@click.option('--bert', '-b', is_flag=True, help='预热BERT特征提取器')
@click.option('--pretrained', '-p', is_flag=True, help='预热预训练分类器')
@click.option('--tfidf', '-t', is_flag=True, default=True, help='预热TF-IDF+传统分类器 (默认开启)')
@click.option('--async', '-a', 'async_mode', is_flag=True, help='异步后台加载(不阻塞)')
@click.option('--timeout', '-to', default=120.0, type=float, help='同步加载超时时间(秒)')
def warmup(bert, pretrained, tfidf, async_mode, timeout):
    """显式预热模型，避免首次请求延迟
    
    使用示例:
      python main.py warmup --bert --pretrained  # 预热所有模型
      python main.py warmup --tfidf              # 仅预热传统模型
      python main.py warmup -b -p -a              # 后台异步预热
    """
    manager = get_model_manager()
    
    click.echo("\n" + "="*70)
    click.echo("模型预热管理器")
    click.echo("="*70)
    click.echo(f"设备: {'CUDA可用' if __import__('torch').cuda.is_available() else '仅CPU'}")
    click.echo(f"加载模式: {'异步后台' if async_mode else '同步阻塞'}")
    click.echo("="*70)
    
    click.echo("\n即将加载的模型:")
    if bert:
        click.echo("  ✓ BERT特征提取器")
    if pretrained:
        click.echo("  ✓ 预训练分类器")
    if tfidf:
        click.echo("  ✓ TF-IDF + 传统分类器")
    
    if not any([bert, pretrained, tfidf]):
        click.echo("\n⚠️  未指定任何模型，请使用 --bert, --pretrained, 或 --tfidf")
        sys.exit(1)
    
    click.echo("\n开始预热...")
    
    if async_mode:
        def on_complete(success, error=None):
            if success:
                click.echo("\n✓ 异步预热完成!")
                status = manager.get_status()
                for model, info in status['models'].items():
                    click.echo(f"  - {model}: {info['status']} (耗时: {info['duration']:.2f}s)")
            else:
                click.echo(f"\n✗ 异步预热失败: {error}")
        
        result = manager.warmup(
            load_bert=bert,
            load_pretrained=pretrained,
            load_tfidf=tfidf,
            async_mode=True,
            on_complete=on_complete
        )
        
        click.echo(f"\n{result['message']}")
        click.echo(f"提示: 使用 `python main.py health` 查看加载进度")
        
    else:
        result = manager.warmup(
            load_bert=bert,
            load_pretrained=pretrained,
            load_tfidf=tfidf,
            async_mode=False
        )
        
        click.echo("\n" + "="*70)
        click.echo("预热结果")
        click.echo("="*70)
        
        for model_type, info in result['models'].items():
            status = info['status']
            icon = "✓" if status == 'ready' else "⚠" if status == 'loading' else "✗"
            click.echo(f"  {icon} {model_type}: {status}")
            if info.get('duration'):
                click.echo(f"      耗时: {info['duration']:.2f}s")
            if info.get('message'):
                click.echo(f"      信息: {info['message']}")
            if info.get('error'):
                click.echo(f"      错误: {info['error']}")
        
        click.echo("="*70)
        
        all_ready = all(
            info['status'] == 'ready' 
            for mt, info in result['models'].items()
            if (mt == 'bert' and bert) or 
               (mt == 'pretrained' and pretrained) or 
               (mt in ['tfidf', 'classifier'] and tfidf)
        )
        
        if all_ready:
            click.echo("\n✓ 所有模型已就绪，可以开始处理请求!")
        else:
            click.echo("\n⚠  部分模型加载失败或未就绪")
            sys.exit(1)


@cli.command()
@click.option('--model', '-m', default=None, 
              type=click.Choice(['bert', 'pretrained', 'tfidf', 'classifier', 'all']),
              help='查看特定模型的健康状态')
def health(model):
    """查看模型健康状态和加载进度
    
    使用示例:
      python main.py health              # 查看所有模型状态
      python main.py health -m bert     # 仅查看BERT状态
    """
    manager = get_model_manager()
    
    if model and model != 'all':
        status = manager.get_status(model)
        click.echo("\n" + "="*60)
        click.echo(f"模型健康状态: {model}")
        click.echo("="*60)
        click.echo(f"状态: {status['status']}")
        click.echo(f"进度: {status['progress']:.1f}%")
        click.echo(f"当前消息: {status['message'] or '无'}")
        click.echo(f"已运行: {status['duration']:.2f}s")
        
        if status.get('error'):
            click.echo(f"\n错误: {status['error']}")
        
        click.echo("="*60)
        
        if status['status'] == 'ready':
            click.echo("\n✓ 模型已就绪!")
        elif status['status'] == 'loading':
            click.echo("\n⏳ 模型正在加载中...")
        else:
            click.echo("\n✗ 模型未加载或加载失败")
            click.echo(f"提示: 运行 `python main.py warmup -m {model}` 进行预热")
            
    else:
        status = manager.get_status()
        
        click.echo("\n" + "="*70)
        click.echo("系统健康状态")
        click.echo("="*70)
        click.echo(f"整体就绪: {'✓ 是' if status['overall_ready'] else '✗ 否'}")
        click.echo("\n各模型状态:")
        
        for model_type, info in status['models'].items():
            st = info['status']
            icon = "✓" if st == 'ready' else "⏳" if st == 'loading' else "○" if st == 'not_loaded' else "✗"
            click.echo(f"  {icon} {model_type:12s}: {st:12s} ", nl=False)
            
            if info.get('duration') and info['duration'] > 0:
                click.echo(f"({info['duration']:.1f}s) ", nl=False)
            if info.get('progress', 0) > 0 and info['status'] == 'loading':
                click.echo(f"[{info['progress']:.0f}%]")
            else:
                click.echo("")
        
        click.echo("="*70)
        
        any_loading = any(info['status'] == 'loading' for info in status['models'].values())
        if any_loading:
            click.echo("\n⏳ 模型正在后台加载中，稍后再次运行此命令查看进度")
        elif not status['overall_ready']:
            click.echo("\n💡 提示: 运行 `python main.py warmup --bert --pretrained` 预热模型")


if __name__ == '__main__':
    cli()
