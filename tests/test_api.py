import json
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import respx
from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from news_sentiment.api.dependencies import get_db
from news_sentiment.api.main import create_app
from news_sentiment.api.rate_limit import SimpleRateLimiter, get_rate_limiter
from news_sentiment.config.settings import Settings, get_settings
from news_sentiment.storage.models import Article, Prediction, Topic


def test_health_endpoints(client: TestClient) -> None:
    """Verify both /health and /api/v1/health return healthy status and metadata."""
    for path in ["/health", "/api/v1/health"]:
        resp = client.get(path)
        assert resp.status_code == status.HTTP_200_OK
        data = resp.json()
        assert data["status"] in ("healthy", "degraded")
        assert data["environment"] == "testing"
        assert "version" in data
        assert data["database"] == "connected"
        assert "vader" in data["models_loaded"]
        assert "roberta" not in data["models_loaded"]
        assert "models_registered" in data
        assert "vader" in data["models_registered"]
        assert "roberta" in data["models_registered"]
        assert "finbert" in data["models_registered"]


def test_root_endpoint(client: TestClient) -> None:
    """Verify root index endpoint returns application info and docs links."""
    resp = client.get("/")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert "name" in data
    assert data["docs_url"] == "/docs"
    assert data["api_v1"] == "/api/v1"


def test_openapi_and_docs_available(client: TestClient) -> None:
    """Verify OpenAPI specification and interactive Swagger docs are complete and accessible."""
    docs_resp = client.get("/docs")
    assert docs_resp.status_code == status.HTTP_200_OK

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == status.HTTP_200_OK
    spec = openapi_resp.json()
    paths = spec["paths"]

    # Verify all expected endpoint paths are documented
    assert "/api/v1/analyze" in paths
    assert "/api/v1/explain" in paths
    assert "/api/v1/topics" in paths
    assert "/api/v1/topics/{id}/headlines" in paths
    assert "/api/v1/topics/{id}/summary" in paths
    assert "/api/v1/topics/{id}/trend" in paths
    assert "/api/v1/models" in paths
    assert "/api/v1/health" in paths


def test_analyze_single_and_batch_headlines(client: TestClient) -> None:
    """Verify POST /api/v1/analyze classifies single and batch headlines with probabilities."""
    # 1. Single headline with default model
    payload = {
        "texts": ["Operating profit rose significantly in quarterly earnings"],
        "models": ["vader"],
    }
    resp = client.post("/api/v1/analyze", json=payload)
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["texts_count"] == 1
    assert "vader" in data["models"]
    res1 = data["results"][0]
    assert res1["text"] == payload["texts"][0]
    vader_pred = res1["predictions"]["vader"]
    assert vader_pred["label"] in ("positive", "neutral", "negative")
    assert -1.0 <= vader_pred["score"] <= 1.0
    probs = vader_pred["probabilities"]
    assert round(sum(probs.values()), 2) == 1.0

    # 2. Batch headlines
    batch_payload = {
        "texts": [
            "Tech stocks rally as market confidence improves",
            "Severe losses announced following regulatory sanctions",
            "Routine annual shareholder meeting held as scheduled",
        ],
        "models": ["vader"],
    }
    resp_batch = client.post("/api/v1/analyze", json=batch_payload)
    assert resp_batch.status_code == status.HTTP_200_OK
    batch_data = resp_batch.json()
    assert batch_data["texts_count"] == 3
    assert len(batch_data["results"]) == 3


def test_analyze_validation_errors(client: TestClient) -> None:
    """Verify input validation errors and consistent error envelopes on /analyze."""
    # Empty texts array
    resp = client.post("/api/v1/analyze", json={"texts": []})
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    err = resp.json()["error"]
    assert err["code"] == "VALIDATION_ERROR"
    assert "validation failed" in err["message"].lower()

    # Empty string inside texts array
    resp = client.post("/api/v1/analyze", json={"texts": [""]})
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    # Text exceeding 1000 characters
    long_text = "A" * 1001
    resp = client.post("/api/v1/analyze", json={"texts": [long_text]})
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    # Batch size exceeding 50 items
    many_texts = [f"Headline {i}" for i in range(51)]
    resp = client.post("/api/v1/analyze", json={"texts": many_texts})
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    # Unknown model name
    resp = client.post(
        "/api/v1/analyze",
        json={"texts": ["Valid text"], "models": ["invalid_model_xyz"]},
    )
    assert resp.status_code == status.HTTP_400_BAD_REQUEST
    err = resp.json()["error"]
    assert err["code"] == "BAD_REQUEST"
    assert "Unknown model" in err["message"]


def test_explain_methods(client: TestClient) -> None:
    """Verify POST /api/v1/explain returns token attributions across methods."""
    text = "Operating profit rose to EUR 13 mn with excellent growth"

    for method in ["occlusion", "integrated_gradients", "shap"]:
        payload = {
            "text": text,
            "model": "vader",
            "method": method,
        }
        resp = client.post("/api/v1/explain", json=payload)
        assert resp.status_code == status.HTTP_200_OK
        data = resp.json()
        assert data["text"] == text
        assert data["model_name"] == "vader"
        assert data["method"] == method
        assert data["prediction_label"] in ("positive", "neutral", "negative")
        assert len(data["attributions"]) > 0
        for attr in data["attributions"]:
            assert "token" in attr
            assert isinstance(attr["weight"], float)


def test_explain_caching(client: TestClient, test_engine: Engine) -> None:
    """Verify in-memory and database explanation caching behavior."""
    # 1. In-memory caching: same text request returns identical output
    payload = {
        "text": "European markets advance on strong retail earnings",
        "model": "vader",
        "method": "occlusion",
    }
    resp1 = client.post("/api/v1/explain", json=payload)
    resp2 = client.post("/api/v1/explain", json=payload)
    assert resp1.status_code == status.HTTP_200_OK
    assert resp2.status_code == status.HTTP_200_OK
    assert resp1.json() == resp2.json()

    # 2. Database caching with article_id
    with Session(test_engine) as session:
        art = Article(
            title="Clean energy investments jump 40% globally",
            normalized_title="clean energy investments jump 40% globally",
            url="https://news.example.com/clean-energy-40",
            topic="climate",
            provider="rss",
        )
        session.add(art)
        session.commit()
        art_id = art.id

    db_payload = {
        "text": "Clean energy investments jump 40% globally",
        "model": "vader",
        "method": "occlusion",
        "article_id": art_id,
    }
    resp_db1 = client.post("/api/v1/explain", json=db_payload)
    assert resp_db1.status_code == status.HTTP_200_OK
    resp_db2 = client.post("/api/v1/explain", json=db_payload)
    assert resp_db2.status_code == status.HTTP_200_OK
    assert resp_db1.json() == resp_db2.json()


def test_explain_validation_errors(client: TestClient) -> None:
    """Verify validation and bad request errors for /explain."""
    # Invalid explanation method
    resp = client.post(
        "/api/v1/explain",
        json={"text": "Profits rose", "model": "vader", "method": "invalid_method"},
    )
    assert resp.status_code == status.HTTP_400_BAD_REQUEST
    assert resp.json()["error"]["code"] == "BAD_REQUEST"

    # Invalid model
    resp = client.post(
        "/api/v1/explain",
        json={"text": "Profits rose", "model": "invalid_model", "method": "occlusion"},
    )
    assert resp.status_code == status.HTTP_400_BAD_REQUEST

    # Empty text string
    resp = client.post(
        "/api/v1/explain",
        json={"text": "", "model": "vader", "method": "occlusion"},
    )
    assert resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_topics_crud_and_listing(client: TestClient) -> None:
    """Verify GET /api/v1/topics and POST /api/v1/topics lifecycle."""
    # Initial list
    resp = client.get("/api/v1/topics")
    assert resp.status_code == status.HTTP_200_OK
    initial_total = resp.json()["total"]

    # Create new topic
    new_topic = {
        "name": "semiconductors",
        "query": "chips OR foundry OR TSMC OR Nvidia",
        "is_active": True,
    }
    create_resp = client.post("/api/v1/topics", json=new_topic)
    assert create_resp.status_code == status.HTTP_201_CREATED
    topic_data = create_resp.json()
    assert topic_data["name"] == "semiconductors"
    assert topic_data["query"] == new_topic["query"]
    assert topic_data["is_active"] is True
    assert topic_data["id"] is not None

    # List again, verify total increased
    list_resp = client.get("/api/v1/topics")
    assert list_resp.status_code == status.HTTP_200_OK
    assert list_resp.json()["total"] == initial_total + 1

    # Idempotent re-creation
    re_create = client.post("/api/v1/topics", json=new_topic)
    assert re_create.status_code == status.HTTP_201_CREATED

    # Validation error on empty name
    bad_resp = client.post("/api/v1/topics", json={"name": "", "query": "test"})
    assert bad_resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_topic_headlines_pagination_and_filters(
    client: TestClient,
    test_engine: Engine,
) -> None:
    """Verify GET /api/v1/topics/{id}/headlines with pagination, dates, source, label, and model."""
    # 404 on nonexistent topic
    resp_404 = client.get("/api/v1/topics/99999/headlines")
    assert resp_404.status_code == status.HTTP_404_NOT_FOUND
    assert resp_404.json()["error"]["code"] == "NOT_FOUND"

    # Seed topic, articles, and predictions
    with Session(test_engine) as session:
        topic = Topic(name="crypto", query="bitcoin crypto ethereum", is_active=True)
        session.add(topic)
        session.flush()

        a1 = Article(
            title="Bitcoin surges past new record high",
            normalized_title="bitcoin surges past new record high",
            url="https://crypto.test/btc-rally",
            outlet="CoinDesk",
            topic="crypto",
            provider="rss",
            published_at=datetime(2026, 10, 1, 10, 0, tzinfo=UTC),
        )
        a2 = Article(
            title="Regulatory crackdown triggers sharp crypto selloff",
            normalized_title="regulatory crackdown triggers sharp crypto selloff",
            url="https://crypto.test/btc-crash",
            outlet="Bloomberg",
            topic="crypto",
            provider="gdelt",
            published_at=datetime(2026, 10, 2, 12, 0, tzinfo=UTC),
        )
        session.add_all([a1, a2])
        session.flush()

        p1 = Prediction(
            article_id=a1.id,
            model_name="vader",
            model_version="3.3.2",
            label="positive",
            score=0.65,
            probabilities={"positive": 0.8, "neutral": 0.2, "negative": 0.0},
        )
        p2 = Prediction(
            article_id=a2.id,
            model_name="vader",
            model_version="3.3.2",
            label="negative",
            score=-0.70,
            probabilities={"positive": 0.0, "neutral": 0.2, "negative": 0.8},
        )
        session.add_all([p1, p2])
        session.commit()
        t_id = topic.id

    # 1. Fetch all headlines
    res = client.get(f"/api/v1/topics/{t_id}/headlines")
    assert res.status_code == status.HTTP_200_OK
    data = res.json()
    assert data["total"] == 2
    assert len(data["items"]) == 2

    # 2. Filter by source
    res_src = client.get(f"/api/v1/topics/{t_id}/headlines?source=CoinDesk")
    assert res_src.status_code == status.HTTP_200_OK
    assert res_src.json()["total"] == 1
    assert res_src.json()["items"][0]["outlet"] == "CoinDesk"

    # 3. Filter by label
    res_label = client.get(f"/api/v1/topics/{t_id}/headlines?label=positive")
    assert res_label.status_code == status.HTTP_200_OK
    assert res_label.json()["total"] == 1
    assert res_label.json()["items"][0]["title"] == "Bitcoin surges past new record high"

    # 4. Filter by model
    res_model = client.get(f"/api/v1/topics/{t_id}/headlines?model=vader")
    assert res_model.status_code == status.HTTP_200_OK
    assert res_model.json()["total"] == 2

    # 5. Invalid pagination parameters
    res_bad = client.get(f"/api/v1/topics/{t_id}/headlines?page=0")
    assert res_bad.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_topic_summary(client: TestClient, test_engine: Engine) -> None:
    """Verify GET /api/v1/topics/{id}/summary calculates distribution and average score."""
    # 404 for missing topic
    assert client.get("/api/v1/topics/99999/summary").status_code == status.HTTP_404_NOT_FOUND

    with Session(test_engine) as session:
        topic = Topic(name="macro", query="macro inflation", is_active=True)
        session.add(topic)
        session.flush()

        a1 = Article(
            title="Inflation cools significantly",
            normalized_title="inflation cools significantly",
            url="https://news.test/macro-pos",
            topic="macro",
            provider="rss",
            published_at=datetime(2026, 10, 5, 8, 0, tzinfo=UTC),
        )
        session.add(a1)
        session.flush()

        p1 = Prediction(
            article_id=a1.id,
            model_name="vader",
            model_version="3.3.2",
            label="positive",
            score=0.50,
            probabilities={"positive": 0.7, "neutral": 0.3, "negative": 0.0},
        )
        session.add(p1)
        session.commit()
        t_id = topic.id

    resp = client.get(f"/api/v1/topics/{t_id}/summary?model=vader")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["topic_id"] == t_id
    assert data["total_headlines"] == 1
    assert data["sentiment_distribution"]["positive"] == 1
    assert data["sentiment_percentages"]["positive"] == 100.0
    assert data["average_score"] == 0.50


def test_topic_trend(client: TestClient, test_engine: Engine) -> None:
    """Verify GET /api/v1/topics/{id}/trend returns daily time-series."""
    # 404 for missing topic
    assert client.get("/api/v1/topics/99999/trend").status_code == status.HTTP_404_NOT_FOUND

    with Session(test_engine) as session:
        topic = Topic(name="defense", query="defense military", is_active=True)
        session.add(topic)
        session.flush()

        art = Article(
            title="Defense spending bill signed",
            normalized_title="defense spending bill signed",
            url="https://news.test/defense-bill",
            topic="defense",
            provider="rss",
            published_at=datetime(2026, 10, 6, 9, 0, tzinfo=UTC),
        )
        session.add(art)
        session.flush()

        p = Prediction(
            article_id=art.id,
            model_name="vader",
            model_version="3.3.2",
            label="neutral",
            score=0.0,
            probabilities={"positive": 0.1, "neutral": 0.8, "negative": 0.1},
        )
        session.add(p)
        session.commit()
        t_id = topic.id

    resp = client.get(f"/api/v1/topics/{t_id}/trend?model=vader")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["topic_id"] == t_id
    assert len(data["time_series"]) == 1
    day = data["time_series"][0]
    assert day["date"] == "2026-10-06"
    assert day["headline_volume"] == 1
    assert day["neutral_count"] == 1


def test_models_registry_endpoint(client: TestClient) -> None:
    """Verify GET /api/v1/models returns registered models, domains, and metrics."""
    resp = client.get("/api/v1/models")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["total"] >= 1
    model_names = [m["name"] for m in data["models"]]
    assert "vader" in model_names

    vader_meta = next(m for m in data["models"] if m["name"] == "vader")
    assert vader_meta["version"] is not None
    assert "vader" in vader_meta["domain"].lower()
    assert vader_meta["is_contaminated"] is False
    assert isinstance(vader_meta["evaluation_metrics"], dict)
    assert "financial_phrasebank" in vader_meta["evaluation_metrics"]
    fpb_metrics = vader_meta["evaluation_metrics"]["financial_phrasebank"]
    assert fpb_metrics["sample_size"] == 342
    assert fpb_metrics["accuracy"] == pytest.approx(0.5906, abs=1e-4)
    assert fpb_metrics["provenance"] is not None
    assert fpb_metrics["provenance"]["dataset"] == "financial_phrasebank_test"


def _write_registry_reports(root: Path, with_plausibility: bool) -> None:
    def record(dataset: str, accuracy: float, n: int) -> dict[str, Any]:
        return {
            "model_name": "vader",
            "dataset_name": dataset,
            "metrics": {
                "accuracy": accuracy,
                "macro_f1": accuracy - 0.1,
                "bootstrap_ci_macro_f1": [0.1, 0.9],
                "sample_size": n,
            },
        }

    (root / "reports" / "eval").mkdir(parents=True)
    (root / "reports" / "explainability").mkdir(parents=True)
    bench = {
        "provenance": {"run_mode": "real", "dataset": "financial_phrasebank_test"},
        "financial_phrasebank": [record("financial_phrasebank", 0.6, 342)],
        "in_domain": [record("in_domain", 0.4, 25)],
    }
    (root / "reports" / "eval" / "benchmark_results.json").write_text(json.dumps(bench))
    faith = {"models": {"vader": {"occlusion": {"deletion_aopc_gain": 0.26}}}}
    (root / "reports" / "explainability" / "faithfulness_results.json").write_text(
        json.dumps(faith)
    )
    if with_plausibility:
        plaus = {"models": {"vader": {"occlusion": {"top_3": {"f1": 0.5}}}}}
        (root / "reports" / "explainability" / "plausibility_results.json").write_text(
            json.dumps(plaus)
        )


def _vader_entry(client: TestClient) -> dict[str, Any]:
    resp = client.get("/api/v1/models")
    assert resp.status_code == status.HTTP_200_OK
    return next(m for m in resp.json()["models"] if m["name"] == "vader")


def test_models_registry_keys_scores_by_their_own_dataset(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An in_domain record must not be relabelled with provenance.dataset."""
    _write_registry_reports(tmp_path, with_plausibility=True)
    monkeypatch.chdir(tmp_path)

    metrics = _vader_entry(client)["evaluation_metrics"]

    assert set(metrics) == {"financial_phrasebank", "in_domain"}
    assert metrics["financial_phrasebank"]["sample_size"] == 342
    assert metrics["in_domain"]["sample_size"] == 25
    assert metrics["in_domain"]["accuracy"] == pytest.approx(0.4)


def test_models_registry_shows_faithfulness_without_plausibility(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Faithfulness results must not be hidden because no plausibility file exists."""
    _write_registry_reports(tmp_path, with_plausibility=False)
    monkeypatch.chdir(tmp_path)

    explain = _vader_entry(client)["explainability_metrics"]

    assert explain is not None
    assert explain["deletion_aopc_gain"] == pytest.approx(0.26)
    assert explain["plausibility_top3_f1"] is None
    assert "pct_faithful" not in explain  # dropped with the "% Faithful" figure (ADR-062)


def test_models_registry_shows_no_old_metric_from_normalized_aopc_results(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new results explain the predicted label, the website the score (ADR-053), so the
    old deletion gain is not filled from them: the faithfulness line is left empty."""
    _write_registry_reports(tmp_path, with_plausibility=False)
    new = {
        "models": {"vader": {"version": "3.3.2", "sets": {}}},
        "results": {"scores": {}},
    }
    path = tmp_path / "reports" / "explainability" / "faithfulness_results.json"
    path.write_text(json.dumps(new))
    monkeypatch.chdir(tmp_path)

    assert _vader_entry(client)["explainability_metrics"] is None


def test_models_registry_includes_plausibility_when_present(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_registry_reports(tmp_path, with_plausibility=True)
    monkeypatch.chdir(tmp_path)

    explain = _vader_entry(client)["explainability_metrics"]

    assert explain["plausibility_top3_f1"] == pytest.approx(0.5)


def test_rate_limiter_exceeded() -> None:
    """Verify rate limiter blocks requests exceeding the requests_per_minute limit."""
    limiter = SimpleRateLimiter(requests_per_minute=2, enabled=True)
    settings = Settings(environment="testing", api_rate_limit_per_minute=2)
    app = create_app(settings=settings)
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    with TestClient(app) as test_client:
        # Request 1 & 2 succeed
        r1 = test_client.get("/api/v1/models")
        r2 = test_client.get("/api/v1/models")
        assert r1.status_code == status.HTTP_200_OK
        assert r2.status_code == status.HTTP_200_OK

        # Request 3 exceeds limit
        r3 = test_client.get("/api/v1/models")
        assert r3.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        data = r3.json()
        assert data["error"]["code"] == "RATE_LIMIT_EXCEEDED"
        assert "Retry-After" in r3.headers

    limiter.reset()


def test_rate_limiter_trusted_proxies() -> None:
    """Verify X-Forwarded-For is trusted only when immediate peer is in trusted_proxies."""
    from starlette.requests import Request

    limiter_untrusted = SimpleRateLimiter(trusted_proxies=[])
    limiter_trusted = SimpleRateLimiter(trusted_proxies=["192.168.1.1"])

    scope = {
        "type": "http",
        "client": ("192.168.1.1", 12345),
        "headers": [(b"x-forwarded-for", b"203.0.113.195, 10.0.0.1")],
    }
    req = Request(scope)

    # Untrusted: immediate peer is not in trusted_proxies, ignore header
    assert limiter_untrusted.get_client_ip(req) == "192.168.1.1"

    # Trusted: immediate peer is in trusted_proxies, trust header
    assert limiter_trusted.get_client_ip(req) == "203.0.113.195"


def test_rate_limiter_stale_ip_eviction() -> None:
    """Verify IPs with no hits in the last 60 seconds are evicted from history."""
    import time

    from starlette.requests import Request

    limiter = SimpleRateLimiter(requests_per_minute=10, enabled=True)
    # Stale IP with hit 70 seconds ago
    limiter._history["1.1.1.1"] = [time.time() - 70.0]
    # Active IP with hit 10 seconds ago
    limiter._history["2.2.2.2"] = [time.time() - 10.0]

    scope = {
        "type": "http",
        "client": ("3.3.3.3", 12345),
        "headers": [],
    }
    req = Request(scope)
    limiter.check(req)

    # Stale IP must be evicted
    assert "1.1.1.1" not in limiter._history
    # Active IP retained
    assert "2.2.2.2" in limiter._history
    # New IP recorded
    assert "3.3.3.3" in limiter._history


def test_consistent_error_envelope_on_404(client: TestClient) -> None:
    """Verify undefined routes return the standard ErrorResponse envelope."""
    resp = client.get("/api/v1/nonexistent_path")
    assert resp.status_code == status.HTTP_404_NOT_FOUND
    data = resp.json()
    assert "error" in data
    assert data["error"]["code"] == "NOT_FOUND"
    assert "message" in data["error"]


SAMPLE_RSS_DATA = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
    <channel>
        <title>Test News</title>
        <link>https://example.com</link>
        <description>Test RSS Channel</description>
        <item>
            <title>Oil and gas energy stocks jump on supply data - Reuters</title>
            <link>https://example.com/energy-1</link>
            <description>Energy market summary</description>
            <pubDate>Thu, 15 Oct 2026 00:00:00 GMT</pubDate>
        </item>
    </channel>
</rss>
"""


@respx.mock
def test_jobs_collect_and_analyze_endpoint(client: TestClient) -> None:
    """Verify POST /api/v1/jobs/collect-and-analyze returns 202 and runs as BackgroundTask."""
    for feed in get_settings().default_rss_feeds:
        respx.get(feed).respond(status_code=200, text=SAMPLE_RSS_DATA)

    topic_payload = {"name": "Energy", "query": "oil gas energy", "is_active": True}
    create_resp = client.post("/api/v1/topics", json=topic_payload)
    assert create_resp.status_code == status.HTTP_201_CREATED

    job_payload = {
        "source": "rss",
        "limit_per_topic": 5,
        "models": ["vader"],
        "topic": "Energy",
    }
    resp = client.post("/api/v1/jobs/collect-and-analyze", json=job_payload)
    assert resp.status_code == status.HTTP_202_ACCEPTED
    data = resp.json()
    assert data["status"] == "accepted"
    assert "run_id" in data
    run_id = data["run_id"]

    # Status check via GET /api/v1/jobs/{run_id}
    status_resp = client.get(f"/api/v1/jobs/{run_id}")
    assert status_resp.status_code == status.HTTP_200_OK
    status_data = status_resp.json()
    assert status_data["run_id"] == run_id
    assert status_data["status"] == "completed"
    assert status_data["result"] is not None
    assert status_data["result"]["topics_processed"] == 1
    assert "articles_fetched" in status_data["result"]
    assert "articles_scored" in status_data["result"]
    assert "vader" in status_data["result"]["articles_scored"]
    assert status_data["result"]["elapsed_seconds"] >= 0

    # Nonexistent run_id returns 404
    not_found_resp = client.get("/api/v1/jobs/nonexistent_run_id_12345")
    assert not_found_resp.status_code == status.HTTP_404_NOT_FOUND


@respx.mock
def test_jobs_auth_protection(test_engine: Engine) -> None:
    """Verify jobs endpoint enforces HMAC-authenticated API key in non-testing environments."""
    for feed in get_settings().default_rss_feeds:
        respx.get(feed).respond(status_code=200, text=SAMPLE_RSS_DATA)

    settings = Settings(
        environment="production",
        cron_api_key="secret-token-12345",
        database_url="sqlite:///:memory:",
    )
    app = create_app(settings=settings)

    def override_get_db() -> Generator[Session, None, None]:
        with Session(test_engine) as session:
            yield session
            session.commit()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: settings

    with TestClient(app) as auth_client:
        payload = {"models": ["vader"], "source": "rss"}

        # 1. Missing header in production with cron_api_key -> 401
        r1 = auth_client.post("/api/v1/jobs/collect-and-analyze", json=payload)
        assert r1.status_code == status.HTTP_401_UNAUTHORIZED
        assert r1.json()["error"]["code"] == "UNAUTHORIZED"

        # 2. Invalid header -> 401
        r2 = auth_client.post(
            "/api/v1/jobs/collect-and-analyze",
            json=payload,
            headers={"X-API-Key": "wrong-token"},
        )
        assert r2.status_code == status.HTTP_401_UNAUTHORIZED

        # 3. Valid X-API-Key -> 202
        r3 = auth_client.post(
            "/api/v1/jobs/collect-and-analyze",
            json=payload,
            headers={"X-API-Key": "secret-token-12345"},
        )
        assert r3.status_code == status.HTTP_202_ACCEPTED
        run_id = r3.json()["run_id"]

        # 4. Status endpoint requires auth too
        s_unauth = auth_client.get(f"/api/v1/jobs/{run_id}")
        assert s_unauth.status_code == status.HTTP_401_UNAUTHORIZED

        s_auth = auth_client.get(
            f"/api/v1/jobs/{run_id}",
            headers={"Authorization": "Bearer secret-token-12345"},
        )
        assert s_auth.status_code == status.HTTP_200_OK
        assert s_auth.json()["status"] == "completed"

    # In production with missing CRON_API_KEY -> 401
    no_key_settings = Settings(
        environment="production",
        cron_api_key=None,
        database_url="sqlite:///:memory:",
    )
    app_no_key = create_app(settings=no_key_settings)
    app_no_key.dependency_overrides[get_db] = override_get_db
    app_no_key.dependency_overrides[get_settings] = lambda: no_key_settings
    with TestClient(app_no_key) as client_no_key:
        r_nokey = client_no_key.post(
            "/api/v1/jobs/collect-and-analyze",
            json={"models": ["vader"]},
            headers={"X-API-Key": "any-token"},
        )
        assert r_nokey.status_code == status.HTTP_401_UNAUTHORIZED
        assert "CRON_API_KEY must be configured" in r_nokey.json()["error"]["message"]


def test_unavailable_model_returns_503(client: TestClient) -> None:
    """Verify requesting an unavailable model returns HTTP 503 with MODEL_UNAVAILABLE error code."""
    # 1. Test real roberta while torch is not installed (raises RuntimeError during predict)
    resp = client.post(
        "/api/v1/analyze",
        json={"texts": ["Stocks rally"], "models": ["roberta"]},
    )
    assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    data = resp.json()
    assert data["error"]["code"] == "MODEL_UNAVAILABLE"
    has_model = "roberta" in data["error"]["message"].lower() or (
        data["error"]["details"].get("model") == "roberta"
    )
    assert has_model

    resp_explain = client.post(
        "/api/v1/explain",
        json={"text": "Stocks rally", "model": "roberta", "method": "occlusion"},
    )
    assert resp_explain.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    data_explain = resp_explain.json()
    assert data_explain["error"]["code"] == "MODEL_UNAVAILABLE"
    has_explain_model = "roberta" in data_explain["error"]["message"].lower() or (
        data_explain["error"]["details"].get("model") == "roberta"
    )
    assert has_explain_model

    # 2. Test model loading raising ImportError / OSError
    from unittest.mock import patch

    with patch("news_sentiment.api.service.get_model", side_effect=ImportError("torch missing")):
        resp2 = client.post(
            "/api/v1/analyze",
            json={"texts": ["Stocks rally"], "models": ["roberta"]},
        )
        assert resp2.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert resp2.json()["error"]["code"] == "MODEL_UNAVAILABLE"

    with patch("news_sentiment.api.service.get_model", side_effect=OSError("checkpoint missing")):
        resp3 = client.post(
            "/api/v1/explain",
            json={"text": "Stocks rally", "model": "roberta", "method": "occlusion"},
        )
        assert resp3.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert resp3.json()["error"]["code"] == "MODEL_UNAVAILABLE"


def test_same_headline_two_topics_appears_under_both(
    client: TestClient, test_engine: Engine
) -> None:
    """Verify that the same headline collected for two topics appears under both via API."""
    from news_sentiment.storage.models import Topic
    from news_sentiment.storage.repository import ArticleRepository

    with Session(test_engine) as session:
        t1 = Topic(name="topic_alpha", query="query alpha")
        t2 = Topic(name="topic_beta", query="query beta")
        session.add_all([t1, t2])
        session.commit()
        t1_id, t2_id = t1.id, t2.id

        # Ingest for topic_alpha
        ArticleRepository.ingest_article(
            session=session,
            title="Shared Headline Across Topics",
            url="https://example.com/shared",
            provider="rss",
            topic="topic_alpha",
        )
        session.commit()

        # Ingest duplicate for topic_beta
        ArticleRepository.ingest_article(
            session=session,
            title="Shared Headline Across Topics",
            url="https://example.com/shared",
            provider="rss",
            topic="topic_beta",
        )
        session.commit()

    # Query topic_alpha headlines
    res_a = client.get(f"/api/v1/topics/{t1_id}/headlines")
    assert res_a.status_code == status.HTTP_200_OK
    items_a = res_a.json()["items"]
    assert len(items_a) == 1
    assert items_a[0]["title"] == "Shared Headline Across Topics"

    # Query topic_beta headlines
    res_b = client.get(f"/api/v1/topics/{t2_id}/headlines")
    assert res_b.status_code == status.HTTP_200_OK
    items_b = res_b.json()["items"]
    assert len(items_b) == 1
    assert items_b[0]["title"] == "Shared Headline Across Topics"


def test_lifespan_uses_the_settings_given_to_create_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """Startup must follow create_app(settings=...), not whatever the environment says.

    lifespan read get_settings(), so a test app in "testing" mode still ran migrations and
    seeded topics into the database named by the environment whenever ENVIRONMENT was not
    "testing" (e.g. the Postgres CI job, where the seeded topics then collided with the
    test's own rows).
    """
    from unittest.mock import patch

    monkeypatch.setenv("ENVIRONMENT", "development")
    get_settings.cache_clear()
    given = Settings(environment="testing", database_url="sqlite://", active_models=["vader"])
    try:
        with (
            patch("news_sentiment.api.main.run_migrations") as migrations,
            patch("news_sentiment.api.main.seed_topics_from_config") as seed,
            patch("news_sentiment.api.main.preload_registered_models", return_value={}) as load,
            TestClient(create_app(settings=given)),
        ):
            pass
    finally:
        get_settings.cache_clear()

    migrations.assert_not_called()
    seed.assert_not_called()
    load.assert_called_once_with(["vader"])


def test_creating_a_topic_requires_the_api_key(test_engine: Engine) -> None:
    """POST /api/v1/topics changes what is collected, so it needs the same key as /jobs."""
    settings = Settings(
        environment="production",
        cron_api_key="secret-token-12345",
        database_url="sqlite:///:memory:",
    )
    app = create_app(settings=settings)

    def override_get_db() -> Generator[Session, None, None]:
        with Session(test_engine) as session:
            yield session
            session.commit()

    app.dependency_overrides[get_db] = override_get_db
    payload = {"name": "banking", "query": "bank OR lender", "is_active": True}

    with TestClient(app) as auth_client:
        missing = auth_client.post("/api/v1/topics", json=payload)
        assert missing.status_code == status.HTTP_401_UNAUTHORIZED
        assert missing.json()["error"]["code"] == "UNAUTHORIZED"

        wrong = auth_client.post("/api/v1/topics", json=payload, headers={"X-API-Key": "nope"})
        assert wrong.status_code == status.HTTP_401_UNAUTHORIZED

        ok = auth_client.post(
            "/api/v1/topics", json=payload, headers={"X-API-Key": "secret-token-12345"}
        )
        assert ok.status_code == status.HTTP_201_CREATED
        assert ok.json()["name"] == "banking"

        bearer = auth_client.post(
            "/api/v1/topics",
            json={**payload, "name": "insurance"},
            headers={"Authorization": "Bearer secret-token-12345"},
        )
        assert bearer.status_code == status.HTTP_201_CREATED


def test_majority_baseline_is_never_served(client: TestClient) -> None:
    """The majority baseline is for evaluation scripts only, not the API or the website."""
    from news_sentiment.api.main import preload_registered_models

    names = [m["name"] for m in client.get("/api/v1/models").json()["models"]]
    analyze = client.post(
        "/api/v1/analyze", json={"texts": ["Stocks rally"], "models": ["majority"]}
    )
    explain = client.post(
        "/api/v1/explain", json={"text": "Stocks rally", "model": "majority", "method": "occlusion"}
    )

    assert "majority" not in names
    assert analyze.status_code == status.HTTP_400_BAD_REQUEST
    assert explain.status_code == status.HTTP_400_BAD_REQUEST
    assert "majority" not in preload_registered_models(["vader", "majority"])


def test_health_lists_no_evaluation_only_model(client: TestClient) -> None:
    for path in ("/health", "/api/v1/health"):
        registered = client.get(path).json()["models_registered"]

        assert "vader" in registered
        assert "majority" not in registered


def test_a_model_that_fails_to_load_returns_503_and_bad_input_still_400(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """transformers can raise ValueError while loading; that is an unavailable model (503).
    The API itself does not catch ValueError, so bad input still gets its own error."""
    import news_sentiment.models.registry as registry
    from tests.test_models import _transformers_that_fail_to_load

    _transformers_that_fail_to_load(monkeypatch, ValueError("Could not load model"))
    monkeypatch.setattr(registry, "_INSTANCES", {})

    analyze = client.post(
        "/api/v1/analyze", json={"texts": ["Stocks rally"], "models": ["roberta"]}
    )
    explain = client.post(
        "/api/v1/explain", json={"text": "Stocks rally", "model": "roberta", "method": "occlusion"}
    )
    unknown = client.post("/api/v1/analyze", json={"texts": ["Stocks rally"], "models": ["nope"]})

    for resp in (analyze, explain):
        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert resp.json()["error"]["code"] == "MODEL_UNAVAILABLE"
    assert unknown.status_code == status.HTTP_400_BAD_REQUEST
