#!/usr/bin/env python3
"""Export daily ingested articles and predictions to CSV files in data/daily/YYYY-MM-DD.csv.

This script persists daily news collection and sentiment analysis runs so that historical
records survive ephemeral container redeployments and GitHub Actions runner lifecycles.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from news_sentiment.evaluation.benchmarks import SYNTHETIC_PROVIDER
from news_sentiment.storage.database import get_db_session
from news_sentiment.storage.models import Article, Prediction


def export_date(
    session: Session,
    date_str: str,
    output_dir: Path,
) -> int:
    """Export articles and predictions for a specific calendar date (YYYY-MM-DD)."""
    date_col = func.date(func.coalesce(Article.published_at, Article.fetched_at))

    stmt = (
        select(
            Article.id.label("article_id"),
            Article.title,
            Article.url,
            Article.outlet,
            Article.topic,
            Article.published_at,
            Article.fetched_at,
            Prediction.model_name,
            Prediction.model_version,
            Prediction.label,
            Prediction.score,
            Prediction.probabilities,
        )
        .outerjoin(Prediction, Prediction.article_id == Article.id)
        .where(date_col == date_str)
        .where(Article.provider != SYNTHETIC_PROVIDER)
        .order_by(Article.id.asc(), Prediction.model_name.asc())
    )

    rows = session.execute(stmt).all()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{date_str}.csv"

    fieldnames = [
        "article_id",
        "title",
        "url",
        "outlet",
        "topic",
        "published_at",
        "fetched_at",
        "model_name",
        "model_version",
        "label",
        "score",
        "positive_prob",
        "neutral_prob",
        "negative_prob",
    ]

    with out_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for r in rows:
            probs: dict[str, Any] = r.probabilities if isinstance(r.probabilities, dict) else {}
            writer.writerow(
                {
                    "article_id": r.article_id,
                    "title": r.title,
                    "url": r.url,
                    "outlet": r.outlet or "",
                    "topic": r.topic or "",
                    "published_at": r.published_at.isoformat() if r.published_at else "",
                    "fetched_at": r.fetched_at.isoformat() if r.fetched_at else "",
                    "model_name": r.model_name or "",
                    "model_version": r.model_version or "",
                    "label": r.label or "",
                    "score": f"{r.score:.4f}" if r.score is not None else "",
                    "positive_prob": f"{probs.get('positive', 0.0):.4f}" if probs else "",
                    "neutral_prob": f"{probs.get('neutral', 0.0):.4f}" if probs else "",
                    "negative_prob": f"{probs.get('negative', 0.0):.4f}" if probs else "",
                }
            )

    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export articles and sentiment predictions to daily CSV files."
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Date to export in YYYY-MM-DD format (defaults to current UTC date).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Export all distinct dates present in the database.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/daily"),
        help="Target output directory (default: data/daily).",
    )

    args = parser.parse_args()

    with get_db_session() as session:
        if args.all:
            date_col = func.date(func.coalesce(Article.published_at, Article.fetched_at))
            distinct_dates = list(
                session.scalars(
                    select(date_col)
                    .distinct()
                    .where(date_col.isnot(None))
                    .where(Article.provider != SYNTHETIC_PROVIDER)
                    .order_by(date_col.asc())
                ).all()
            )

            if not distinct_dates:
                print("No article records found to export.")
                return 0

            total_exported = 0
            for d in distinct_dates:
                d_str = str(d)[:10]
                count = export_date(session, d_str, args.output_dir)
                print(f"Exported {count} records to {args.output_dir / f'{d_str}.csv'}")
                total_exported += count

            print(f"Total exported: {total_exported} rows across {len(distinct_dates)} days.")
            return 0

        target_date = args.date or datetime.now(UTC).strftime("%Y-%m-%d")
        count = export_date(session, target_date, args.output_dir)
        target_path = args.output_dir / f"{target_date}.csv"
        print(f"Exported {count} records for {target_date} to {target_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
