"""Topic queries: search terms separated by " OR ", where a term may be a phrase.

Example: "Nifty OR Sensex OR interest rates" has the terms "Nifty", "Sensex" and the
phrase "interest rates". Only an uppercase OR between spaces separates terms; a lowercase
"or" is part of a term.
"""

import re

_OR = re.compile(r"\s+OR\s+")


def split_terms(query: str) -> list[str]:
    """Split a topic query into its terms, collapsing whitespace inside each term."""
    return [" ".join(term.split()) for term in _OR.split(query.strip()) if term.strip()]


def to_boolean_query(query: str) -> str:
    """Render a topic query for a search API that understands OR and quoted phrases.

    Phrases are quoted; several terms are joined with OR inside parentheses (GDELT
    requires parentheses around OR'd terms and rejects them around a single term).
    """
    terms = [
        f'"{term}"' if " " in term and not (term.startswith('"') and term.endswith('"')) else term
        for term in split_terms(query)
    ]
    if len(terms) > 1:
        return "(" + " OR ".join(terms) + ")"
    return terms[0] if terms else ""
