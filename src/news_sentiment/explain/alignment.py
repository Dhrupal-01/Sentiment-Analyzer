"""Map tokenizer-piece attributions onto the words of tokenize_with_spans."""

from news_sentiment.explain.tokenizer import TokenSpan


def align_to_words(spans: list[TokenSpan], pieces: list[tuple[int, int, float]]) -> list[float]:
    """Give each word the weight of the tokenizer pieces that overlap it.

    Explainers that attribute to tokenizer pieces (BPE, WordPiece) use this to return one
    weight per word, so that their attributions follow the rule
    [a.token for a in attributions] == [s.token for s in tokenize_with_spans(text)].

    Args:
        spans: The words, tokenize_with_spans(text), in order.
        pieces: One (start, end, weight) per tokenizer piece: character offsets into the same
            text, end exclusive, and the piece's attribution weight. The caller removes
            special tokens and zero-width pieces first. Pieces may come in any order.

    Returns:
        A list of len(spans) floats; entry i is the weight given to spans[i].

    Rules:
        - A piece overlaps a word when their character ranges intersect:
          piece_start < word.end and word.start < piece_end.
        - A piece that overlaps exactly one word adds its whole weight to that word.
        - A piece that overlaps k > 1 words adds weight / k to each of them: an equal split,
          not proportional to the number of characters.
        - Total weight is preserved: sum(result) == sum of the piece weights, up to float
          rounding.
        - A word that no piece overlaps gets 0.0.

    Raises:
        ValueError: If a piece has end <= start (zero width or reversed), or if a piece
            overlaps no word (for example, it covers only whitespace), because its weight
            would be lost and the total would not be preserved.
    """
    weights = [0.0] * len(spans)
    for start, end, weight in pieces:
        if end <= start:
            raise ValueError(f"piece ({start}, {end}) has zero width or is reversed")
        hits = [i for i, span in enumerate(spans) if start < span.end and span.start < end]
        if not hits:
            raise ValueError(f"piece ({start}, {end}) overlaps no word; its weight would be lost")
        for i in hits:
            weights[i] += weight / len(hits)
    return weights
