"""Tests for align_to_words: tokenizer pieces -> one weight per word."""

import random

import pytest

from news_sentiment.explain.alignment import align_to_words
from news_sentiment.explain.tokenizer import tokenize_with_spans
from tests.explain_cases import TRICKY_SENTENCES


def _pieces_per_word(text: str, weights: list[float]) -> list[tuple[int, int, float]]:
    spans = tokenize_with_spans(text)
    return [(s.start, s.end, w) for s, w in zip(spans, weights, strict=True)]


def test_one_piece_per_word_keeps_weights() -> None:
    text = "profit rose"
    weights = align_to_words(tokenize_with_spans(text), _pieces_per_word(text, [0.4, -0.2]))
    assert weights == pytest.approx([0.4, -0.2])


def test_pieces_inside_one_word_are_summed() -> None:
    # "unbelievable" as un | bel | ievable, then "rally"
    spans = tokenize_with_spans("unbelievable rally")
    pieces = [(0, 2, 0.1), (2, 5, 0.2), (5, 12, 0.15), (13, 18, 0.5)]
    assert align_to_words(spans, pieces) == pytest.approx([0.45, 0.5])


def test_byte_level_bpe_pieces_of_companys() -> None:
    # RoBERTa byte-level BPE offsets: "Comp" (0, 4), "any" (4, 7), "'" (7, 8), "s" (8, 9)
    spans = tokenize_with_spans("Company's loans")  # Company, ', s, loans
    pieces = [(0, 4, 0.1), (4, 7, 0.2), (7, 8, 0.3), (8, 9, 0.4), (10, 15, 0.5)]
    assert align_to_words(spans, pieces) == pytest.approx([0.3, 0.3, 0.4, 0.5])


def test_hyphenated_word_collects_all_its_pieces() -> None:
    # tokenize_with_spans keeps "non-life" whole; BPE splits it into non | - | li | f | e
    spans = tokenize_with_spans("non-life insurance")
    pieces = [(0, 3, 0.1), (3, 4, 0.1), (4, 6, 0.1), (6, 7, 0.1), (7, 8, 0.1), (9, 18, 0.7)]
    assert align_to_words(spans, pieces) == pytest.approx([0.5, 0.7])


def test_piece_spanning_several_words_is_split_equally() -> None:
    # One piece "13.1" over the words 13 | . | 1
    spans = tokenize_with_spans("13.1 mn")
    assert align_to_words(spans, [(0, 4, 0.9), (5, 7, 0.2)]) == pytest.approx([0.3, 0.3, 0.3, 0.2])


def test_equal_split_ignores_how_many_characters_overlap() -> None:
    # Piece (2, 5) covers 1 character of "EUR" and 1 of "13": still split 50/50.
    spans = tokenize_with_spans("EUR 13")
    assert align_to_words(spans, [(2, 5, 0.6)]) == pytest.approx([0.3, 0.3])


def test_word_without_pieces_gets_zero() -> None:
    spans = tokenize_with_spans("S&P gives NOK")
    assert align_to_words(spans, [(4, 9, 1.0)]) == pytest.approx([0.0, 0.0, 0.0, 1.0, 0.0])


def test_no_pieces_gives_zeros_and_no_words_gives_empty() -> None:
    spans = tokenize_with_spans("profit rose")
    assert align_to_words(spans, []) == [0.0, 0.0]
    assert align_to_words([], []) == []


def test_piece_order_does_not_matter() -> None:
    spans = tokenize_with_spans("unbelievable rally")
    pieces = [(13, 18, 0.5), (5, 12, 0.15), (0, 2, 0.1), (2, 5, 0.2)]
    assert align_to_words(spans, pieces) == pytest.approx([0.45, 0.5])


@pytest.mark.parametrize("text", TRICKY_SENTENCES)
def test_total_weight_is_preserved(text: str) -> None:
    """Random pieces: words cut into random chunks, some chunks glued across words."""
    rng = random.Random(0)
    spans = tokenize_with_spans(text)
    cuts = sorted({s.start for s in spans} | {s.end for s in spans})
    for s in spans:
        cuts.extend(rng.sample(range(s.start, s.end + 1), k=min(2, s.end - s.start)))
    cuts = sorted(set(cuts))
    pieces = []
    for start, end in zip(cuts, cuts[1:], strict=False):
        if text[start:end].strip():
            pieces.append((start, end, rng.uniform(-1, 1)))
    # glue some neighbouring pieces into one that spans several words
    glued = [(pieces[i][0], pieces[i + 1][1], pieces[i][2] + pieces[i + 1][2]) for i in (0, 4)]
    pieces = glued + [p for i, p in enumerate(pieces) if i not in (0, 1, 4, 5)]

    weights = align_to_words(spans, pieces)

    assert len(weights) == len(spans)
    assert sum(weights) == pytest.approx(sum(p[2] for p in pieces), abs=1e-9)


@pytest.mark.parametrize(
    "piece",
    [
        (4, 4, 0.2),  # zero width on a word boundary
        (1, 1, 0.2),  # zero width inside "EUR": would pass the overlap test
        (6, 4, 0.2),  # reversed
        (2, 1, 0.2),  # reversed inside "EUR": would pass the overlap test
    ],
)
def test_zero_width_or_reversed_piece_raises(piece: tuple[int, int, float]) -> None:
    spans = tokenize_with_spans("EUR 13 mn")
    with pytest.raises(ValueError):
        align_to_words(spans, [piece])


def test_piece_over_whitespace_only_raises() -> None:
    spans = tokenize_with_spans("EUR  13")  # two spaces: (3, 5) covers no word
    with pytest.raises(ValueError):
        align_to_words(spans, [(0, 3, 0.1), (3, 5, 0.2), (5, 7, 0.3)])
