"""Article deduplication: URL normalization, title canonicalization, and detection."""

import re
import urllib.parse

# Known marketing and tracking parameters to strip from URLs
TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "gclid",
    "fbclid",
    "ref",
    "ref_src",
    "_ga",
    "_gl",
    "mc_cid",
    "mc_eid",
}

# Regex to match trailing separator and candidate outlet name (e.g. ' - Reuters', ' | BBC News')
TRAILING_OUTLET_PATTERN = re.compile(
    r"\s+[-|—–]+\s+([A-Za-z0-9\s.&'\"]+)$",
    flags=re.IGNORECASE,
)

# Regex to strip all punctuation and non-alphanumeric characters (preserving spaces)
PUNCTUATION_PATTERN = re.compile(r"[^\w\s]", flags=re.UNICODE)

DEFAULT_KNOWN_OUTLETS = {
    "reuters",
    "bloomberg",
    "associated press",
    "ap",
    "ap news",
    "bbc",
    "bbc news",
    "cnn",
    "cnbc",
    "financial times",
    "ft",
    "the guardian",
    "guardian",
    "the new york times",
    "new york times",
    "nytimes",
    "nyt",
    "the wall street journal",
    "wall street journal",
    "wsj",
    "the washington post",
    "washington post",
    "npr",
    "marketwatch",
    "forbes",
    "fortune",
    "seeking alpha",
    "investopedia",
    "politico",
    "axios",
}


def _clean_outlet_token(name: str) -> str:
    """Normalize outlet name for comparison."""
    return re.sub(r"[^\w\s]", "", name).strip().lower()


def get_known_outlets() -> set[str]:
    """Retrieve known outlet names from configuration settings, falling back to defaults."""
    try:
        from news_sentiment.config.settings import get_settings

        return {_clean_outlet_token(o) for o in get_settings().known_outlets}
    except Exception:
        return {_clean_outlet_token(o) for o in DEFAULT_KNOWN_OUTLETS}


def normalize_url(url: str) -> str:
    """Normalize a URL by canonicalizing scheme/domain and stripping tracking query params."""
    if not url:
        return ""

    parsed = urllib.parse.urlparse(url.strip())
    scheme = (parsed.scheme or "http").lower()
    netloc = parsed.netloc.lower()

    # Normalize path: remove redundant trailing slash (unless path is empty or '/')
    path = parsed.path
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    # Filter out tracking query parameters and sort remaining keys
    query_params = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    clean_params = sorted((k, v) for k, v in query_params if k.lower() not in TRACKING_PARAMS)
    query = urllib.parse.urlencode(clean_params)

    # Reconstruct canonical URL (strip fragment)
    return urllib.parse.urlunparse((scheme, netloc, path, parsed.params, query, ""))


def normalize_title(
    title: str,
    outlet: str | None = None,
    known_outlets: set[str] | list[str] | None = None,
) -> str:
    """Normalize a headline title for near-duplicate detection.

    Steps:
    1. Strip trailing outlet attributions (e.g. ' - Reuters', ' | BBC News')
       only when matching the article's own outlet name or a known list of outlets.
    2. Convert to lowercase.
    3. Remove punctuation.
    4. Collapse whitespace.
    """
    if not title:
        return ""

    cleaned = title.strip()

    # Step 1: Strip trailing outlet suffixes if matching article outlet or known outlets
    match = TRAILING_OUTLET_PATTERN.search(cleaned)
    if match:
        suffix = match.group(1).strip()
        norm_suffix = _clean_outlet_token(suffix)
        is_outlet = False

        if outlet:
            norm_outlet = _clean_outlet_token(outlet)
            if (
                norm_suffix == norm_outlet
                or norm_suffix in norm_outlet
                or norm_outlet in norm_suffix
            ):
                is_outlet = True

        if not is_outlet:
            outlets_set = (
                {_clean_outlet_token(o) for o in known_outlets}
                if known_outlets is not None
                else get_known_outlets()
            )
            if norm_suffix in outlets_set:
                is_outlet = True

        if is_outlet:
            cleaned = cleaned[: match.start()].strip()

    # Step 2: Convert to lowercase
    cleaned = cleaned.lower()

    # Step 3: Remove punctuation
    cleaned = PUNCTUATION_PATTERN.sub(" ", cleaned)

    # Step 4: Collapse whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned
