"""Repository for database CRUD operations, deduplication tracking, and audit logging."""

import random
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from news_sentiment.storage.dedup import normalize_title, normalize_url
from news_sentiment.storage.models import (
    Article,
    ArticleAnnotation,
    ArticleDuplicate,
    ArticleExplanation,
    ArticleTopic,
    IngestionRun,
    Topic,
)


class TopicRepository:
    """Operations on news tracking topics."""

    @staticmethod
    def add_topic(session: Session, name: str, query: str) -> Topic:
        """Create and persist a new tracking topic (case-insensitive name check)."""
        clean_name = name.strip()
        existing = session.scalar(select(Topic).where(func.lower(Topic.name) == clean_name.lower()))
        if existing:
            existing.query = query.strip()
            existing.is_active = True
            session.flush()
            return existing

        topic = Topic(name=clean_name, query=query.strip(), is_active=True)
        session.add(topic)
        session.flush()
        return topic

    @staticmethod
    def list_topics(session: Session, active_only: bool = False) -> list[Topic]:
        """Retrieve topics ordered by creation date."""
        stmt = select(Topic)
        if active_only:
            stmt = stmt.where(Topic.is_active.is_(True))
        stmt = stmt.order_by(Topic.name.asc())
        return list(session.scalars(stmt).all())

    @staticmethod
    def get_topic(session: Session, name: str) -> Topic | None:
        """Retrieve a topic by name (case-insensitive)."""
        clean_name = name.strip().lower()
        return session.scalar(select(Topic).where(func.lower(Topic.name) == clean_name))


class ArticleRepository:
    """Operations on news articles with deduplication auditing."""

    @staticmethod
    def ingest_article(
        session: Session,
        title: str,
        url: str,
        provider: str,
        topic: str,
        outlet: str | None = None,
        published_at: datetime | None = None,
    ) -> tuple[Article, bool, str | None]:
        """Ingest an article with exact-URL and normalized-title deduplication.

        Returns:
            (article, is_inserted, duplicate_reason)
            - If new: returns (article, True, None)
            - If duplicate: returns (canonical_article, False, reason) and audits the duplicate.
        """
        canonical_url = normalize_url(url)
        canonical_title = normalize_title(title, outlet=outlet)

        # Check 1: Exact URL match
        existing_by_url = session.scalar(select(Article).where(Article.url == canonical_url))
        if existing_by_url:
            # Re-fetching a URL that is already stored must not add an ArticleDuplicate row
            has_link = session.scalar(
                select(ArticleTopic).where(
                    (ArticleTopic.article_id == existing_by_url.id) & (ArticleTopic.topic == topic)
                )
            )
            if not has_link:
                session.add(ArticleTopic(article_id=existing_by_url.id, topic=topic))
            session.flush()
            return existing_by_url, False, "already_seen"

        # Check 2: Near-duplicate title match
        existing_by_title = session.scalar(
            select(Article).where(Article.normalized_title == canonical_title)
        )
        if existing_by_title:
            dup = ArticleDuplicate(
                canonical_article_id=existing_by_title.id,
                duplicate_url=canonical_url,
                duplicate_title=title,
                provider=provider,
                topic=topic,
                reason="normalized_title",
            )
            session.add(dup)
            has_link = session.scalar(
                select(ArticleTopic).where(
                    (ArticleTopic.article_id == existing_by_title.id)
                    & (ArticleTopic.topic == topic)
                )
            )
            if not has_link:
                session.add(ArticleTopic(article_id=existing_by_title.id, topic=topic))
            session.flush()
            return existing_by_title, False, "normalized_title"

        # Insert canonical article
        article = Article(
            title=title.strip(),
            normalized_title=canonical_title,
            url=canonical_url,
            outlet=outlet.strip() if outlet else None,
            published_at=published_at,
            provider=provider,
            topic=topic,
        )
        session.add(article)
        session.flush()
        existing_link = session.scalar(
            select(ArticleTopic).where(
                (ArticleTopic.article_id == article.id) & (ArticleTopic.topic == topic)
            )
        )
        if not existing_link:
            session.add(ArticleTopic(article_id=article.id, topic=topic))
            session.flush()
        return article, True, None

    @staticmethod
    def list_articles_by_topic(
        session: Session,
        topic: str,
        limit: int | None = None,
    ) -> list[Article]:
        """Fetch all articles associated with a topic via article_topics or articles.topic."""
        clean_topic = topic.strip().lower()
        topic_subq = select(ArticleTopic.article_id).where(
            func.lower(ArticleTopic.topic) == clean_topic
        )
        stmt = (
            select(Article)
            .where((func.lower(Article.topic) == clean_topic) | (Article.id.in_(topic_subq)))
            .order_by(Article.id.asc())
        )
        if limit:
            stmt = stmt.limit(limit)
        return list(session.scalars(stmt).all())


class IngestionRunRepository:
    """Audit tracker for pipeline ingestion executions."""

    @staticmethod
    def start_run(
        session: Session,
        provider: str,
        topic: str | None = None,
    ) -> IngestionRun:
        """Create and persist a new IngestionRun record."""
        run = IngestionRun(
            provider=provider,
            topic=topic,
            status="in_progress",
        )
        session.add(run)
        session.flush()
        return run

    @staticmethod
    def finish_run(
        session: Session,
        run_id: int,
        fetched: int,
        inserted: int,
        duplicates: int,
        already_seen: int = 0,
        errors: str | None = None,
        status: str = "completed",
    ) -> IngestionRun | None:
        """Update and finalize an IngestionRun record."""
        run = session.get(IngestionRun, run_id)
        if run:
            run.ended_at = datetime.now(UTC)
            run.articles_fetched = fetched
            run.articles_inserted = inserted
            run.duplicates_found = duplicates
            run.already_seen = already_seen
            run.errors = errors
            run.status = status
            session.flush()
        return run


class AnnotationRepository:
    """Operations on ground-truth human annotations."""

    @staticmethod
    def save_annotation(
        session: Session,
        article_id: int,
        annotator_id: str,
        label: str,
        notes: str | None = None,
        rationale_tokens: list[str] | None = None,
    ) -> ArticleAnnotation:
        """Create or update a human annotation for an article."""
        existing = session.scalar(
            select(ArticleAnnotation).where(
                (ArticleAnnotation.article_id == article_id)
                & (ArticleAnnotation.annotator_id == annotator_id)
            )
        )
        if existing:
            existing.label = label
            existing.notes = notes
            if rationale_tokens is not None:
                existing.rationale_tokens = rationale_tokens
            existing.updated_at = datetime.now(UTC)
            session.flush()
            return existing

        annotation = ArticleAnnotation(
            article_id=article_id,
            annotator_id=annotator_id,
            label=label,
            notes=notes,
            rationale_tokens=rationale_tokens,
        )
        session.add(annotation)
        session.flush()
        return annotation

    @staticmethod
    def get_annotations(
        session: Session,
        annotator_id: str | None = None,
        exclude_skipped: bool = False,
    ) -> list[ArticleAnnotation]:
        """Fetch annotations, optionally filtered by annotator."""
        stmt = select(ArticleAnnotation).order_by(ArticleAnnotation.id.asc())
        if annotator_id:
            stmt = stmt.where(ArticleAnnotation.annotator_id == annotator_id)
        if exclude_skipped:
            stmt = stmt.where(ArticleAnnotation.label != "skip")
        return list(session.scalars(stmt).all())

    @staticmethod
    def get_stratified_sample(
        session: Session,
        annotator_id: str,
        sample_size: int = 300,
        seed: int = 42,
    ) -> list[Article]:
        """Sample unannotated articles stratified across topics and news providers."""
        annotated_subq = (
            select(ArticleAnnotation.article_id)
            .where(ArticleAnnotation.annotator_id == annotator_id)
            .scalar_subquery()
        )

        unannotated = list(
            session.scalars(
                select(Article).where(Article.id.not_in(annotated_subq)).order_by(Article.id.asc())
            ).all()
        )

        if len(unannotated) <= sample_size:
            return unannotated

        # Group by stratum: (topic, provider)
        strata: dict[tuple[str, str], list[Article]] = {}
        for art in unannotated:
            key = (art.topic, art.provider)
            strata.setdefault(key, []).append(art)

        # Shuffle each stratum with fixed seed
        rng = random.Random(seed)
        for items in strata.values():
            rng.shuffle(items)

        # Round-robin sampling across strata until sample_size is reached
        sampled: list[Article] = []
        strata_lists = list(strata.values())
        strata_lists.sort(key=lambda s: (s[0].topic, s[0].provider) if s else ("", ""))

        while len(sampled) < sample_size and any(strata_lists):
            for items in strata_lists:
                if items and len(sampled) < sample_size:
                    sampled.append(items.pop(0))

        return sampled

    @staticmethod
    def get_overlapping_annotations(
        session: Session,
        annotator_1: str,
        annotator_2: str,
        exclude_skipped: bool = True,
    ) -> list[tuple[ArticleAnnotation, ArticleAnnotation]]:
        """Find paired annotations across two annotators on the exact same articles."""
        stmt_1 = select(ArticleAnnotation).where(ArticleAnnotation.annotator_id == annotator_1)
        if exclude_skipped:
            stmt_1 = stmt_1.where(ArticleAnnotation.label != "skip")
        annos_1 = {a.article_id: a for a in session.scalars(stmt_1).all()}

        stmt_2 = select(ArticleAnnotation).where(ArticleAnnotation.annotator_id == annotator_2)
        if exclude_skipped:
            stmt_2 = stmt_2.where(ArticleAnnotation.label != "skip")
        annos_2 = {a.article_id: a for a in session.scalars(stmt_2).all()}

        common_ids = sorted(set(annos_1.keys()) & set(annos_2.keys()))
        return [(annos_1[cid], annos_2[cid]) for cid in common_ids]


class ExplanationRepository:
    """Operations on cached token attribution explanations."""

    @staticmethod
    def save_explanation(
        session: Session,
        article_id: int,
        model_name: str,
        model_version: str,
        method: str,
        prediction_label: str,
        prediction_score: float,
        attributions: list[dict[str, Any]],
        is_approximation: bool = False,
        approximation_of: str | None = None,
    ) -> ArticleExplanation:
        """Create or update a cached explanation for an article prediction."""
        existing = session.scalar(
            select(ArticleExplanation).where(
                (ArticleExplanation.article_id == article_id)
                & (ArticleExplanation.model_name == model_name)
                & (ArticleExplanation.model_version == model_version)
                & (ArticleExplanation.method == method)
            )
        )
        if existing:
            existing.prediction_label = prediction_label
            existing.prediction_score = prediction_score
            existing.attributions = attributions
            existing.is_approximation = is_approximation
            existing.approximation_of = approximation_of
            session.flush()
            return existing

        explanation = ArticleExplanation(
            article_id=article_id,
            model_name=model_name,
            model_version=model_version,
            method=method,
            prediction_label=prediction_label,
            prediction_score=prediction_score,
            attributions=attributions,
            is_approximation=is_approximation,
            approximation_of=approximation_of,
        )
        session.add(explanation)
        session.flush()
        return explanation

    @staticmethod
    def get_explanation(
        session: Session,
        article_id: int,
        model_name: str,
        model_version: str,
        method: str,
    ) -> ArticleExplanation | None:
        """Retrieve a specific cached explanation."""
        return session.scalar(
            select(ArticleExplanation).where(
                (ArticleExplanation.article_id == article_id)
                & (ArticleExplanation.model_name == model_name)
                & (ArticleExplanation.model_version == model_version)
                & (ArticleExplanation.method == method)
            )
        )

    @staticmethod
    def list_explanations(
        session: Session,
        article_id: int | None = None,
        model_name: str | None = None,
        method: str | None = None,
    ) -> list[ArticleExplanation]:
        """Query cached explanations with optional filters."""
        stmt = select(ArticleExplanation).order_by(ArticleExplanation.id.asc())
        if article_id is not None:
            stmt = stmt.where(ArticleExplanation.article_id == article_id)
        if model_name is not None:
            stmt = stmt.where(ArticleExplanation.model_name == model_name)
        if method is not None:
            stmt = stmt.where(ArticleExplanation.method == method)
        return list(session.scalars(stmt).all())
