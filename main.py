import os
import sys
import click
import threading
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.classifier import NewsClassifier
from src.database import Database
from config import (
    CATEGORIES, 
    DEFAULT_CLASSIFIER, 
    TFIDF_MODEL_PATH,
    CLASSIFIER_MODEL_PATH
)


class NewsClassificationSystem:
    def __init__(self, classifier_type=DEFAULT_CLASSIFIER):
        self.classifier_type = classifier_type
        self.preprocessor = TextPreprocessor()
        self.feature_extractor = FeatureExtractor()
        self.classifier = NewsClassifier(classifier_type=classifier_type)
        self.db = Database()
        self.is_trained = False
        self._model_lock = threading.Lock()
        self._disposed = False

    def _load_models(self):
        try:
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
                    if not self._load_models():
                        raise ValueError("模型未训练，请先执行 train 命令训练模型。")

    def train_from_database(self, classifier_type=None):
        if classifier_type:
            self.classifier_type = classifier_type
            self.classifier = NewsClassifier(classifier_type=classifier_type)

        click.echo("正在从数据库加载训练数据...")
        texts, labels = self.db.get_training_data()
        
        if len(texts) == 0:
            raise ValueError("数据库中没有训练数据，请先添加新闻语料。")
        
        click.echo(f"加载了 {len(texts)} 条训练数据")
        
        click.echo("正在进行文本预处理...")
        processed_texts = self.preprocessor.preprocess_corpus(texts)
        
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
        self.feature_extractor.save()
        self.classifier.save()
        click.echo(f"TF-IDF模型已保存至: {TFIDF_MODEL_PATH}")
        click.echo(f"分类器模型已保存至: {CLASSIFIER_MODEL_PATH}")
        
        self.is_trained = True
        return results

    def classify(self, text, title=None):
        self._ensure_models_loaded()
        
        full_text = f"{title or ''} {text}".strip()
        
        processed = self.preprocessor.tokenize_for_tfidf(full_text)
        X = self.feature_extractor.transform([processed])
        results = self.classifier.predict_with_confidence(X)
        
        result = results[0]
        
        self.db.add_classification_result(
            title=title,
            content=text,
            predicted_category=result['category'],
            confidence=result['confidence'],
            classifier_type=self.classifier_type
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

    def get_statistics(self):
        return self.db.get_corpus_statistics()

    def get_recent_results(self, limit=10):
        return self.db.get_classification_results(limit=limit)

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
    """新闻文本自动分类系统"""
    pass


@cli.command()
@click.option('--classifier', '-c', default=DEFAULT_CLASSIFIER,
              type=click.Choice(['naive_bayes', 'svm']),
              help=f'分类器类型 (默认: {DEFAULT_CLASSIFIER})')
def train(classifier):
    """使用数据库中的语料训练模型"""
    with NewsClassificationSystem(classifier_type=classifier) as system:
        try:
            system.train_from_database()
        except Exception as e:
            click.echo(f"训练失败: {str(e)}", err=True)
            sys.exit(1)


@cli.command()
@click.option('--title', '-t', default=None, help='新闻标题')
@click.option('--content', '-c', required=True, help='新闻正文')
@click.option('--classifier', '-m', default=DEFAULT_CLASSIFIER,
              type=click.Choice(['naive_bayes', 'svm']),
              help=f'分类器类型 (默认: {DEFAULT_CLASSIFIER})')
def classify(title, content, classifier):
    """对新闻文本进行分类"""
    with NewsClassificationSystem(classifier_type=classifier) as system:
        try:
            result = system.classify(content, title=title)
            click.echo("\n" + "="*50)
            click.echo("分类结果")
            click.echo("="*50)
            if title:
                click.echo(f"标题: {title}")
            click.echo(f"正文: {content[:100]}{'...' if len(content) > 100 else ''}")
            click.echo(f"\n预测类别: {result['category']}")
            click.echo(f"置信度: {result['confidence']:.2%}")
            click.echo("="*50)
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
    with NewsClassificationSystem() as system:
        try:
            news_id = system.add_corpus(title, content, category, source)
            click.echo(f"成功添加新闻到语料库，ID: {news_id}")
        except Exception as e:
            click.echo(f"添加失败: {str(e)}", err=True)
            sys.exit(1)


@cli.command()
def stats():
    """查看语料库统计信息"""
    with NewsClassificationSystem() as system:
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
    with NewsClassificationSystem() as system:
        try:
            results = system.get_recent_results(limit=limit)
            click.echo("\n" + "="*60)
            click.echo(f"最近 {len(results)} 条分类记录")
            click.echo("="*60)
            for i, result in enumerate(results, 1):
                click.echo(f"\n[{i}] ID: {result['id']}")
                if result.get('title'):
                    click.echo(f"    标题: {result['title']}")
                click.echo(f"    正文: {result['content'][:50]}...")
                click.echo(f"    预测: {result['predicted_category']} "
                          f"(置信度: {result['confidence']:.2%})")
                if result.get('actual_category'):
                    click.echo(f"    实际: {result['actual_category']}")
                click.echo(f"    时间: {result['created_at']}")
            click.echo("="*60)
        except Exception as e:
            click.echo(f"获取历史记录失败: {str(e)}", err=True)
            sys.exit(1)


if __name__ == '__main__':
    cli()
