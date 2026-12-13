"""Deterministic citation-trace verification.

The core idea: a generated answer is not trusted because a model produced it.
Every factual sentence must carry a [K#] citation, and the sentence's numbers,
named entities, and content words must actually trace to the cited passage.
Anything untraceable fails the gate; the caller retries once, then abstains.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .store import Retrieved
from .text import extract_numbers, number_traces, split_sentences, stems

_CITATION_RE = re.compile(r"\[(K\d+)\]")
_ENTITY_RE = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-zA-Z]{2,}\b")


@dataclass
class GateResult:
    passed: bool
    failures: list[str] = field(default_factory=list)


def verify_answer(
    answer: str,
    passages: list[Retrieved],
    min_overlap: float = 0.45,
) -> GateResult:
    """Verify every sentence of `answer` traces to its cited passage(s)."""
    by_citation = {p.citation: p for p in passages}
    failures: list[str] = []
    # Accept "claim. [K1]" as well as "claim [K1]."
    answer = re.sub(r"([.!?])\s*(\[K\d+\])", r" \2\1", answer)
    sentences = split_sentences(answer)
    if not sentences:
        return GateResult(False, ["empty answer"])

    for sentence in sentences:
        cited_ids = _CITATION_RE.findall(sentence)
        if not cited_ids:
            failures.append(f"uncited sentence: {sentence[:80]!r}")
            continue
        unknown = [c for c in cited_ids if c not in by_citation]
        if unknown:
            failures.append(f"unknown citation(s) {unknown} in: {sentence[:80]!r}")
            continue

        cited_text = " ".join(by_citation[c].chunk.text for c in cited_ids)
        clean = _CITATION_RE.sub("", sentence)

        # 1. Numbers must trace exactly (or as a rounding) to the citation.
        allowed_numbers = extract_numbers(cited_text)
        for value in extract_numbers(clean):
            if not number_traces(value, allowed_numbers):
                failures.append(
                    f"untraceable number {value} in: {sentence[:80]!r}"
                )

        # 2. Named entities (capitalized, non-sentence-initial) must appear
        #    in the cited passage.
        for entity in _ENTITY_RE.findall(clean):
            if entity.lower() not in cited_text.lower():
                failures.append(
                    f"untraceable entity {entity!r} in: {sentence[:80]!r}"
                )

        # 3. Content-word overlap: most of the sentence's meaning-bearing
        #    words must come from the cited passage.
        sentence_stems = stems(clean)
        if sentence_stems:
            overlap = len(sentence_stems & stems(cited_text)) / len(sentence_stems)
            if overlap < min_overlap:
                failures.append(
                    f"low trace overlap {overlap:.2f} in: {sentence[:80]!r}"
                )

    return GateResult(passed=not failures, failures=failures)
