"""Tokenization utilities with character span tracking for faithful text perturbations."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TokenSpan:
    """Token string with exact start and end character offsets in original text."""

    token: str
    start: int
    end: int


def tokenize_with_spans(text: str) -> list[TokenSpan]:
    """Tokenize text into words and punctuation while tracking character offsets.

    Uses pattern r"\\w+(?:-\\w+)+|\\w+|[^\\w\\s]" to treat hyphenated words as single tokens.
    """
    spans: list[TokenSpan] = []
    for match in re.finditer(r"\w+(?:-\w+)+|\w+|[^\w\s]", text):
        spans.append(
            TokenSpan(
                token=match.group(0),
                start=match.start(),
                end=match.end(),
            )
        )
    return spans


def normalize_whitespace(text: str) -> str:
    """Collapse every run of whitespace to one space and strip both ends.

    Explainers and faithfulness curves call this once, first, so that every perturbed
    text can be rebuilt from the original with rebuild_text and compared like for like.
    """
    return " ".join(text.split())


def rebuild_text(text: str, spans: list[TokenSpan], keep: set[int]) -> str:
    """Rebuild text from the kept words, preserving the original spacing where possible.

    Rules:
    - two kept words that were adjacent in the original keep the original gap between
      them ("13", ".", "1" stay "13.1"; "EUR", "13" stay "EUR 13");
    - where one or more words were removed between two kept words, they are joined by
      exactly one space;
    - keeping every word returns text[first.start:last.end], i.e. the text exactly when
      it has no leading or trailing whitespace (see normalize_whitespace).

    Args:
        text: The text the spans were computed on.
        spans: tokenize_with_spans(text).
        keep: Indices into spans of the words to keep; out-of-range indices are ignored.

    Returns:
        The rebuilt text, or "" when no word is kept.
    """
    kept = sorted(i for i in keep if 0 <= i < len(spans))
    if not kept:
        return ""
    parts = [text[spans[kept[0]].start : spans[kept[0]].end]]
    for prev, cur in zip(kept, kept[1:], strict=False):
        gap = text[spans[prev].end : spans[cur].start] if cur == prev + 1 else " "
        parts.append(gap)
        parts.append(text[spans[cur].start : spans[cur].end])
    return "".join(parts)


def remove_token_by_span(text: str, span: TokenSpan) -> str:
    """Produce a perturbed text by removing the token at the specified span offset."""
    prefix = text[: span.start].rstrip()
    suffix = text[span.end :].lstrip()
    combined = f"{prefix} {suffix}" if prefix and suffix else (prefix or suffix)
    return re.sub(r"\s+", " ", combined).strip()
