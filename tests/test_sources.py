"""Offline tests for news ingestion sources with mocked HTTP responses."""

from collections.abc import Iterator

import pytest
import respx

from news_sentiment.config.settings import Settings
from news_sentiment.sources import (
    GdeltSource,
    NewsApiSource,
    RssFeedSource,
    SourceAuthenticationError,
    SourceConfigurationError,
    SourceParseError,
    SourceRateLimitError,
    get_source,
    list_sources,
)

SAMPLE_GDELT_RESPONSE = {
    "articles": [
        {
            "url": "https://www.reuters.com/markets/asia/stocks-rally-2026",
            "title": "Asian Stocks Surge After Central Bank Cuts Rates - Reuters",
            "seendate": "20261008T080000Z",
            "domain": "reuters.com",
            "language": "English",
            "sourcecountry": "United States",
        },
        {
            "url": "https://www.bloomberg.com/news/articles/2026/chip-boom",
            "title": "Semiconductor Demand Surpasses Global Projections",
            "seendate": "20261008T093000Z",
            "domain": "bloomberg.com",
            "language": "English",
        },
    ]
}

SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>BBC News - World</title>
    <link>https://www.bbc.com/news</link>
    <description>BBC World News Feed</description>
    <item>
      <title>Global Climate Summit Reaches Historic Clean Energy Agreement - BBC News</title>
      <link>https://www.bbc.com/news/world-energy-100</link>
      <description>Delegates from over 100 nations agreed on renewable benchmarks.</description>
      <pubDate>Thu, 08 Oct 2026 09:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Autonomous Flight Regulations Unveiled by Aviation Authority</title>
      <link>https://www.bbc.com/news/technology-flight-200</link>
      <description>New frameworks for drone logistics and aerial transit systems.</description>
      <pubDate>Thu, 08 Oct 2026 10:15:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

SAMPLE_NEWSAPI_RESPONSE = {
    "status": "ok",
    "totalResults": 2,
    "articles": [
        {
            "source": {"id": "wired", "name": "Wired"},
            "author": "Tech Staff",
            "title": "Quantum Computing Breakthrough Unlocks New Encryption Paradigms",
            "description": "Researchers demonstrate coherence threshold stability.",
            "url": "https://www.wired.com/story/quantum-cryptography-2026",
            "publishedAt": "2026-10-08T11:00:00Z",
        }
    ],
}


# ==========================================
# 1. GDELT Tests (Mocked Offline)
# ==========================================


@respx.mock
def test_gdelt_source_success() -> None:
    """Verify GDELT source parses valid articles from mocked DOC 2.0 API."""
    respx.get("https://api.gdeltproject.org/api/v2/doc/doc").respond(
        status_code=200,
        json=SAMPLE_GDELT_RESPONSE,
    )

    settings = Settings(rate_limit_gdelt=0.0)
    source = GdeltSource(settings=settings)
    articles = source.fetch_headlines(topic="markets", limit=10)

    assert len(articles) == 2
    assert articles[0].title == "Asian Stocks Surge After Central Bank Cuts Rates - Reuters"
    assert articles[0].outlet == "reuters.com"
    assert articles[0].provider == "gdelt"
    assert articles[0].topic == "markets"
    assert articles[0].published_at is not None
    assert articles[0].published_at.year == 2026


@respx.mock
def test_gdelt_source_language_query() -> None:
    """Verify GDELT adds sourcelang:english unless topic config sets a language."""
    route = respx.get("https://api.gdeltproject.org/api/v2/doc/doc").respond(
        status_code=200,
        json={"articles": []},
    )

    settings = Settings(rate_limit_gdelt=0.0)
    source = GdeltSource(settings=settings)

    # 1. Default without language in topic config
    source.fetch_headlines(topic="macro", query="inflation")
    assert route.called
    assert "sourcelang:english" in route.calls.last.request.url.params["query"]

    # 2. Topic config sets a language
    source.fetch_headlines(
        topic="macro",
        query="inflation",
        topic_config={"language": "spanish"},
    )
    assert "sourcelang:spanish" in route.calls.last.request.url.params["query"]
    assert "sourcelang:english" not in route.calls.last.request.url.params["query"]

    # 3. Query already has sourcelang:
    source.fetch_headlines(topic="macro", query="inflation sourcelang:french")
    assert "sourcelang:french" in route.calls.last.request.url.params["query"]
    assert "sourcelang:english" not in route.calls.last.request.url.params["query"]


@respx.mock
def test_gdelt_source_empty() -> None:
    """Verify GDELT handles empty or whitespace results gracefully."""
    respx.get("https://api.gdeltproject.org/api/v2/doc/doc").respond(
        status_code=200,
        text="",
    )

    settings = Settings(rate_limit_gdelt=0.0)
    source = GdeltSource(settings=settings)
    articles = source.fetch_headlines(topic="unknown_niche_topic")
    assert articles == []


@respx.mock
def test_gdelt_source_malformed_json() -> None:
    """Verify GDELT raises SourceParseError when response is invalid HTML/text."""
    respx.get("https://api.gdeltproject.org/api/v2/doc/doc").respond(
        status_code=200,
        text="<html><body>Server Busy</body></html>",
    )

    settings = Settings(rate_limit_gdelt=0.0)
    source = GdeltSource(settings=settings)
    with pytest.raises(SourceParseError) as exc_info:
        source.fetch_headlines(topic="markets")
    assert "Invalid JSON" in str(exc_info.value)


@respx.mock
def test_gdelt_source_rate_limited() -> None:
    """Verify GDELT raises SourceRateLimitError on HTTP 429."""
    respx.get("https://api.gdeltproject.org/api/v2/doc/doc").respond(
        status_code=429,
        text="Rate limit exceeded",
    )

    settings = Settings(rate_limit_gdelt=0.0)
    source = GdeltSource(settings=settings)
    with pytest.raises(SourceRateLimitError):
        source.fetch_headlines(topic="markets")


# ==========================================
# 2. RSS Feed Tests (Mocked Offline)
# ==========================================


@respx.mock
def test_rss_source_success() -> None:
    """Verify RSS source parses valid feed XML and filters by topic."""
    feed_url = "https://feeds.bbci.co.uk/news/world/rss.xml"
    respx.get(feed_url).respond(
        status_code=200,
        text=SAMPLE_RSS_XML,
    )

    settings = Settings(rate_limit_rss=0.0)
    source = RssFeedSource(feed_urls=[feed_url], settings=settings)

    # Fetch with no filter
    articles = source.fetch_headlines(topic="world", query=None)
    assert len(articles) == 2
    assert "Global Climate Summit" in articles[0].title
    assert articles[0].outlet == "BBC News - World"
    assert articles[0].provider == "rss"
    assert articles[0].published_at is not None

    # Fetch with keyword filter
    drone_articles = source.fetch_headlines(topic="tech", query="flight OR drone")
    assert len(drone_articles) == 1
    assert "Autonomous Flight" in drone_articles[0].title


@respx.mock
def test_rss_source_all_failed() -> None:
    """Verify RSS source raises SourceParseError if all configured feeds fail."""
    feed_url = "https://example.com/bad-feed.xml"
    respx.get(feed_url).respond(status_code=500, text="Internal Server Error")

    settings = Settings(rate_limit_rss=0.0)
    source = RssFeedSource(feed_urls=[feed_url], settings=settings)
    with pytest.raises(SourceParseError):
        source.fetch_headlines(topic="general")


def test_rss_matching_whole_words() -> None:
    """Verify RSS query matching uses whole words regex and 'ai' does not match 'said'."""
    source = RssFeedSource(feed_urls=[])

    class MockEntry:
        def __init__(self, title: str, summary: str = "") -> None:
            self.title = title
            self.summary = summary

    # "said" contains substring "ai", but is not the whole word "ai"
    entry_said = MockEntry(
        title="Fed chairman said inflation is falling",
        summary="Markets cheered as rates remained steady.",
    )
    assert not source._matches_query(entry_said, "ai")

    # Whole word "AI" (case-insensitive) should match
    entry_ai = MockEntry(
        title="New AI breakthroughs announced",
        summary="Research on artificial intelligence.",
    )
    assert source._matches_query(entry_ai, "ai")


# ==========================================
# 3. NewsAPI Tests (Mocked Offline)
# ==========================================


def test_newsapi_missing_key() -> None:
    """Verify NewsAPI raises SourceConfigurationError when no key is set."""
    settings = Settings(newsapi_key=None, rate_limit_newsapi=0.0)
    source = NewsApiSource(settings=settings)
    with pytest.raises(SourceConfigurationError) as exc_info:
        source.fetch_headlines(topic="tech")
    assert "NewsAPI requires an API key" in str(exc_info.value)


@respx.mock
def test_newsapi_success() -> None:
    """Verify NewsAPI parses articles when key is provided."""
    respx.get("https://newsapi.org/v2/everything").respond(
        status_code=200,
        json=SAMPLE_NEWSAPI_RESPONSE,
    )

    settings = Settings(newsapi_key="test_key_123", rate_limit_newsapi=0.0)
    source = NewsApiSource(settings=settings)
    articles = source.fetch_headlines(topic="quantum", query="quantum computing")

    assert len(articles) == 1
    assert "Quantum Computing" in articles[0].title
    assert articles[0].outlet == "Wired"
    assert articles[0].provider == "newsapi"


@respx.mock
def test_newsapi_auth_failure() -> None:
    """Verify NewsAPI maps apiKeyInvalid to SourceAuthenticationError."""
    respx.get("https://newsapi.org/v2/everything").respond(
        status_code=200,
        json={"status": "error", "code": "apiKeyInvalid", "message": "Invalid key"},
    )

    source = NewsApiSource(api_key="invalid_key", settings=Settings(rate_limit_newsapi=0.0))
    with pytest.raises(SourceAuthenticationError):
        source.fetch_headlines(topic="markets")


@respx.mock
def test_newsapi_rate_limit() -> None:
    """Verify NewsAPI maps rateLimited to SourceRateLimitError."""
    respx.get("https://newsapi.org/v2/everything").respond(
        status_code=200,
        json={"status": "error", "code": "rateLimited", "message": "Too many requests"},
    )

    source = NewsApiSource(api_key="valid_key", settings=Settings(rate_limit_newsapi=0.0))
    with pytest.raises(SourceRateLimitError):
        source.fetch_headlines(topic="markets")


# ==========================================
# 4. Factory & Registry Tests
# ==========================================


def test_sources_factory() -> None:
    """Verify list_sources and get_source return appropriate providers."""
    providers = list_sources()
    assert "gdelt" in providers
    assert "rss" in providers
    assert "newsapi" in providers

    assert isinstance(get_source("gdelt"), GdeltSource)
    assert isinstance(get_source("rss"), RssFeedSource)
    assert isinstance(get_source("newsapi"), NewsApiSource)

    with pytest.raises(SourceConfigurationError):
        get_source("unsupported_provider")


@pytest.fixture
def kolkata_local_time(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run with the process's local time zone set to Asia/Kolkata (UTC+05:30)."""
    import time

    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_rss_times_are_read_as_gmt(kolkata_local_time: None) -> None:
    """feedparser gives published_parsed in GMT; it must not be read as local time.

    time.mktime treats the struct as local time, which shifted every RSS timestamp by the
    server's UTC offset (5h30m earlier on a machine set to India time).
    """
    import time
    from datetime import UTC, datetime

    from news_sentiment.sources.rss import RssFeedSource

    source = RssFeedSource(feed_urls=["https://feeds.example.com/rss"])
    gmt = time.struct_time((2026, 10, 1, 10, 0, 0, 3, 274, 0))  # 10:00 GMT

    assert source._parse_time_struct(gmt) == datetime(2026, 10, 1, 10, 0, tzinfo=UTC)


def test_gdelt_waits_five_seconds_between_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """GDELT's DOC API asks for at most one request every 5 seconds."""
    from news_sentiment.sources.gdelt import GdeltSource

    monkeypatch.delenv("RATE_LIMIT_GDELT", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.rate_limit_gdelt == 5.0
    assert GdeltSource(settings=settings).rate_limiter.min_interval == 5.0


class _Entry:
    def __init__(self, title: str, summary: str = "") -> None:
        self.title = title
        self.summary = summary


def test_rss_query_splits_on_or_and_matches_phrases() -> None:
    """Topic queries are "term OR term"; "OR" separates terms and is never a keyword.

    Splitting on spaces made "OR" a keyword, so any headline containing "or" matched,
    and a phrase like "interest rates" matched any headline with "rates".
    """
    source = RssFeedSource(feed_urls=[])
    query = "Nifty OR Sensex OR interest rates"

    assert source._matches_query(_Entry("Sensex falls 300 points"), query)
    assert source._matches_query(_Entry("RBI keeps interest  rates on hold"), query)
    assert not source._matches_query(_Entry("Gold or silver: what investors buy now"), query)
    assert not source._matches_query(_Entry("Freight rates climb again"), query)
    # A lowercase "or" is part of a term, not a separator
    assert source._matches_query(_Entry("Buy or sell?"), "buy or sell")
    assert not source._matches_query(_Entry("Buy now"), "buy or sell")


@respx.mock
def test_gdelt_query_puts_or_terms_in_parentheses_and_quotes_phrases() -> None:
    route = respx.get("https://api.gdeltproject.org/api/v2/doc/doc").respond(
        status_code=200, json={"articles": []}
    )
    source = GdeltSource(settings=Settings(rate_limit_gdelt=0.0))

    source.fetch_headlines(topic="markets", query="Nifty OR Sensex OR interest rates")
    assert route.calls.last.request.url.params["query"] == (
        '(Nifty OR Sensex OR "interest rates") sourcelang:english'
    )

    source.fetch_headlines(topic="markets", query="Nifty")
    assert route.calls.last.request.url.params["query"] == "Nifty sourcelang:english"

    source.fetch_headlines(topic="markets", query="Nifty OR Sensex sourcelang:hindi")
    assert route.calls.last.request.url.params["query"] == "(Nifty OR Sensex) sourcelang:hindi"


@respx.mock
def test_newsapi_query_quotes_phrases_between_or_terms() -> None:
    route = respx.get("https://newsapi.org/v2/everything").respond(
        status_code=200, json={"status": "ok", "articles": []}
    )
    source = NewsApiSource(settings=Settings(newsapi_key="k", rate_limit_newsapi=0.0))

    source.fetch_headlines(topic="macro", query="inflation OR interest rates")

    assert route.calls.last.request.url.params["q"] == '(inflation OR "interest rates")'


def test_default_topic_queries_use_or_between_terms() -> None:
    import yaml

    from news_sentiment.api.main import DEFAULT_TOPICS

    with open("configs/topics.yaml", encoding="utf-8") as f:
        configured = yaml.safe_load(f)["topics"]

    for topic in [*configured, *DEFAULT_TOPICS]:
        assert " OR " in topic["query"], topic
