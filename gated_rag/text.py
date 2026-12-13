"""Text utilities: tokenization, stemming, sentence splitting, numbers."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a an the and or but if then else when while of at by for with about against
    between into through during before after above below to from up down in out
    on off over under again further once here there all any both each few more
    most other some such no nor not only own same so than too very can will just
    should now i you he she it we they me him her us them my your his its our
    their mine yours ours theirs am is are was were be been being have has had
    having do does did doing would shall may might must as what which who whom
    this that these those how why where
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")
_NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens (decimals kept intact)."""
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    """Tokens minus stopwords — the words that carry meaning."""
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def stem(word: str) -> str:
    """Very small suffix stemmer — enough for overlap checks, not linguistics."""
    for suffix in ("ing", "edly", "edly", "ed", "ies", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            return base + "y" if suffix == "ies" else base
    return word


def stems(text: str) -> set[str]:
    return {stem(t) for t in content_tokens(text)}


def split_sentences(text: str) -> list[str]:
    """Split into sentences, keeping terminal punctuation."""
    flat = re.sub(r"\s+", " ", text).strip()
    # Protect decimals (149.6) from being read as sentence boundaries.
    flat = re.sub(r"(\d)\.(\d)", r"\1<DEC>\2", flat)
    if not flat:
        return []
    return [s.replace("<DEC>", ".").strip() for s in _SENTENCE_RE.findall(flat) if s.strip()]


def extract_numbers(text: str) -> list[float]:
    """All numbers in text as floats (commas stripped)."""
    out: list[float] = []
    for match in _NUMBER_RE.findall(text):
        try:
            out.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return out


def number_traces(value: float, allowed: list[float], tol: float = 1e-9) -> bool:
    """True if `value` matches an allowed number (exact or rounded form)."""
    for candidate in allowed:
        if abs(value - candidate) <= tol:
            return True
        # Allow a rounded restatement, e.g. 149.6 -> 150, 299792 -> 300000 is
        # NOT allowed (too loose); only rounding to <=2 significant decimals.
        for places in (0, 1, 2):
            if abs(round(candidate, places) - value) <= tol:
                return True
    return False
