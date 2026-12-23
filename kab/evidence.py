"""Quote check: is a quoted passage really in the decision text?

Compared with all whitespace removed on both sides, because the source breaks words across lines
("광현레미\\n콘"). An empty quote is never evidence.
"""
from .sections import squash


def quote_in_source(quote: str | None, text: str) -> bool:
    q = squash(quote or '')
    return bool(q) and q in squash(text)


def quote_in_squashed(quote: str | None, squashed_text: str) -> bool:
    """Same check against a text already squashed (for many quotes against one long decision)."""
    q = squash(quote or '')
    return bool(q) and q in squashed_text
