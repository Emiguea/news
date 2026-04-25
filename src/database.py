import os
import sys
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATABASE_URL, CATEGORIES

Base = declarative_base()


class NewsCorpus(Base):
    __tablename__ = 'news_corpus'

    id = Column(Integer, primary_key=True)
    title = Column(String(500), nullable=True)
    content = Column(Text, nullable=False)
    category = Column(String(50), nullable=False)
    source = Column(String(200), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'title': self.title,
            'content': self.content,
            'category': self.category,
            'source': self.source,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class ClassificationResult(Base):
    __tablename__ = 'classification_results'

    id = Column(Integer, primary_key=True)
    title = Column(String(500), nullable=True)
    content = Column(Text, nullable=False)
    predicted_category = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    actual_category = Column(String(50), nullable=True)
    classifier_type = Column(String(50), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'title': self.title,
            'content': self.content,
            'predicted_category': self.predicted_category,
            'confidence': self.confidence,
            'actual_category': self.actual_category,
            'classifier_type': self.classifier_type,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class Database:
    def __init__(self, database_url=None):
        self.database_url = database_url or DATABASE_URL
        self.engine = create_engine(self.database_url, echo=False)
        self.SessionLocal = sessionmaker(bind=self.engine)
        Base.metadata.create_all(self.engine)
        self._disposed = False

    def get_session(self):
        return self.SessionLocal()

    def close(self):
        if not self._disposed:
            if hasattr(self, 'engine') and self.engine:
                self.engine.dispose()
            self._disposed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def add_news_corpus(self, title, content, category, source=None):
        session = self.get_session()
        try:
            news = NewsCorpus(
                title=title,
                content=content,
                category=category,
                source=source
            )
            session.add(news)
            session.commit()
            news_id = news.id
            return news_id
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def add_news_corpus_batch(self, news_list):
        session = self.get_session()
        try:
            for news_data in news_list:
                news = NewsCorpus(
                    title=news_data.get('title'),
                    content=news_data['content'],
                    category=news_data['category'],
                    source=news_data.get('source')
                )
                session.add(news)
            session.commit()
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_all_news_corpus(self, category=None):
        session = self.get_session()
        try:
            query = session.query(NewsCorpus)
            if category:
                query = query.filter(NewsCorpus.category == category)
            news_list = query.all()
            return [news.to_dict() for news in news_list]
        finally:
            session.close()

    def get_training_data(self, category=None):
        session = self.get_session()
        try:
            query = session.query(NewsCorpus)
            if category:
                query = query.filter(NewsCorpus.category == category)
            news_list = query.all()
            texts = []
            labels = []
            for news in news_list:
                full_text = f"{news.title or ''} {news.content}".strip()
                texts.append(full_text)
                labels.append(news.category)
            return texts, labels
        finally:
            session.close()

    def add_classification_result(self, title, content, predicted_category, confidence, 
                                  classifier_type, actual_category=None):
        session = self.get_session()
        try:
            result = ClassificationResult(
                title=title,
                content=content,
                predicted_category=predicted_category,
                confidence=confidence,
                actual_category=actual_category,
                classifier_type=classifier_type
            )
            session.add(result)
            session.commit()
            result_id = result.id
            return result_id
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_classification_results(self, limit=100):
        session = self.get_session()
        try:
            results = session.query(ClassificationResult).order_by(
                ClassificationResult.created_at.desc()
            ).limit(limit).all()
            return [result.to_dict() for result in results]
        finally:
            session.close()

    def get_corpus_statistics(self):
        session = self.get_session()
        try:
            stats = {}
            total = session.query(NewsCorpus).count()
            stats['total'] = total
            stats['by_category'] = {}
            for category in CATEGORIES:
                count = session.query(NewsCorpus).filter(
                    NewsCorpus.category == category
                ).count()
                if count > 0:
                    stats['by_category'][category] = count
            return stats
        finally:
            session.close()
