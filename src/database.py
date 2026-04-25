import os
import sys
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, ForeignKey, Boolean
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
    is_hard_example = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'title': self.title,
            'content': self.content,
            'category': self.category,
            'source': self.source,
            'is_hard_example': self.is_hard_example,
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
    needs_review = Column(Boolean, default=False)
    review_status = Column(String(50), default='pending')
    reviewed_by = Column(String(200), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    is_hard_example = Column(Boolean, default=False)
    margin = Column(Float, nullable=True)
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
            'needs_review': self.needs_review,
            'review_status': self.review_status,
            'reviewed_by': self.reviewed_by,
            'reviewed_at': self.reviewed_at.isoformat() if self.reviewed_at else None,
            'is_hard_example': self.is_hard_example,
            'margin': self.margin,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ReviewQueue(Base):
    __tablename__ = 'review_queue'

    id = Column(Integer, primary_key=True)
    classification_result_id = Column(Integer, ForeignKey('classification_results.id'), nullable=False)
    title = Column(String(500), nullable=True)
    content = Column(Text, nullable=False)
    predicted_category = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    priority = Column(Integer, default=1)
    status = Column(String(50), default='pending')
    assigned_to = Column(String(200), nullable=True)
    actual_category = Column(String(50), nullable=True)
    review_notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    reviewed_at = Column(DateTime, nullable=True)

    def to_dict(self):
        return {
            'id': self.id,
            'classification_result_id': self.classification_result_id,
            'title': self.title,
            'content': self.content,
            'predicted_category': self.predicted_category,
            'confidence': self.confidence,
            'priority': self.priority,
            'status': self.status,
            'assigned_to': self.assigned_to,
            'actual_category': self.actual_category,
            'review_notes': self.review_notes,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'reviewed_at': self.reviewed_at.isoformat() if self.reviewed_at else None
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

    def add_classification_result_with_review(self, title, content, predicted_category, confidence,
                                               classifier_type, needs_review=False, is_hard_example=False,
                                               margin=None, actual_category=None):
        session = self.get_session()
        try:
            result = ClassificationResult(
                title=title,
                content=content,
                predicted_category=predicted_category,
                confidence=confidence,
                actual_category=actual_category,
                classifier_type=classifier_type,
                needs_review=needs_review,
                is_hard_example=is_hard_example,
                margin=margin
            )
            session.add(result)
            session.flush()
            result_id = result.id

            if needs_review:
                priority = 1
                if confidence < 0.5:
                    priority = 3
                elif confidence < 0.7:
                    priority = 2

                review_item = ReviewQueue(
                    classification_result_id=result_id,
                    title=title,
                    content=content,
                    predicted_category=predicted_category,
                    confidence=confidence,
                    priority=priority,
                    status='pending'
                )
                session.add(review_item)

            session.commit()
            return result_id
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_pending_reviews(self, limit=100, priority=None):
        session = self.get_session()
        try:
            query = session.query(ReviewQueue).filter(ReviewQueue.status == 'pending')
            if priority is not None:
                query = query.filter(ReviewQueue.priority == priority)
            results = query.order_by(ReviewQueue.priority.desc(), ReviewQueue.created_at.asc()).limit(limit).all()
            return [result.to_dict() for result in results]
        finally:
            session.close()

    def update_review_result(self, review_id, actual_category, reviewed_by=None, review_notes=None):
        session = self.get_session()
        try:
            review = session.query(ReviewQueue).filter(ReviewQueue.id == review_id).first()
            if not review:
                raise ValueError(f"Review item not found: {review_id}")

            review.actual_category = actual_category
            review.status = 'reviewed'
            review.reviewed_by = reviewed_by
            review.review_notes = review_notes
            review.reviewed_at = datetime.utcnow()

            result = session.query(ClassificationResult).filter(
                ClassificationResult.id == review.classification_result_id
            ).first()
            if result:
                result.actual_category = actual_category
                result.review_status = 'completed'
                result.reviewed_by = reviewed_by
                result.reviewed_at = datetime.utcnow()

            session.commit()
            return True
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_review_statistics(self):
        session = self.get_session()
        try:
            stats = {}
            stats['pending'] = session.query(ReviewQueue).filter(ReviewQueue.status == 'pending').count()
            stats['reviewed'] = session.query(ReviewQueue).filter(ReviewQueue.status == 'reviewed').count()
            stats['by_priority'] = {}
            for priority in [1, 2, 3]:
                count = session.query(ReviewQueue).filter(
                    ReviewQueue.status == 'pending',
                    ReviewQueue.priority == priority
                ).count()
                if count > 0:
                    stats['by_priority'][priority] = count
            return stats
        finally:
            session.close()

    def get_hard_examples_for_training(self, limit=None):
        session = self.get_session()
        try:
            query = session.query(ClassificationResult).filter(
                ClassificationResult.is_hard_example == True,
                ClassificationResult.actual_category.isnot(None)
            ).order_by(ClassificationResult.created_at.desc())

            if limit:
                query = query.limit(limit)

            results = query.all()

            hard_examples = []
            for result in results:
                hard_examples.append({
                    'title': result.title,
                    'content': result.content,
                    'predicted_category': result.predicted_category,
                    'actual_category': result.actual_category,
                    'confidence': result.confidence
                })

            return hard_examples
        finally:
            session.close()

    def add_hard_example_to_corpus(self, title, content, category, source='hard_example'):
        session = self.get_session()
        try:
            news = NewsCorpus(
                title=title,
                content=content,
                category=category,
                source=source,
                is_hard_example=True
            )
            session.add(news)
            session.commit()
            return news.id
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_training_data_with_titles(self, category=None):
        session = self.get_session()
        try:
            query = session.query(NewsCorpus)
            if category:
                query = query.filter(NewsCorpus.category == category)
            news_list = query.all()
            titles = []
            contents = []
            labels = []
            for news in news_list:
                titles.append(news.title)
                contents.append(news.content)
                labels.append(news.category)
            return titles, contents, labels
        finally:
            session.close()
