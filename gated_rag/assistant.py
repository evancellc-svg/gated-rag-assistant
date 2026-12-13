"""The gated pipeline: policy -> retrieval -> synthesis -> verification.

Outcomes are explicit and typed:
- ANSWERED:  verified, cited answer
- ABSTAINED: not enough grounded evidence (honest "I don't know")
- REDIRECTED: policy hook matched (e.g. personalized advice)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

from .gates import verify_answer
from .policy import Policy
from .store import Index, Retrieved
from .synthesis import ExtractiveSynthesizer, Synthesizer
from .text import stems


class Status(str, Enum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"
    REDIRECTED = "redirected"


@dataclass
class Answer:
    status: Status
    text: str
    sources: list[Retrieved] = field(default_factory=list)
    reason: str = ""
    latency_ms: float = 0.0
    attempts: int = 0

    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "text": self.text,
            "reason": self.reason,
            "latency_ms": round(self.latency_ms, 1),
            "attempts": self.attempts,
            "sources": [
                {
                    "citation": s.citation,
                    "title": s.chunk.title,
                    "doc_id": s.chunk.doc_id,
                    "score": round(s.score, 4),
                    "text": s.chunk.text,
                }
                for s in self.sources
            ],
        }


class GatedAssistant:
    def __init__(
        self,
        index: Index,
        synthesizer: Synthesizer | None = None,
        policy: Policy | None = None,
        top_k: int = 4,
        min_score: float = 0.05,
        min_coverage: float = 0.34,
        min_overlap: float = 0.45,
    ) -> None:
        self.index = index
        self.synthesizer: Synthesizer = synthesizer or ExtractiveSynthesizer()
        self.policy = policy or Policy()
        self.top_k = top_k
        self.min_score = min_score
        self.min_coverage = min_coverage
        self.min_overlap = min_overlap

    def ask(self, question: str) -> Answer:
        started = time.perf_counter()

        def finish(answer: Answer) -> Answer:
            answer.latency_ms = (time.perf_counter() - started) * 1000
            return answer

        # Gate 0: policy redirect, before any retrieval or model call.
        rule = self.policy.check(question)
        if rule is not None:
            return finish(
                Answer(Status.REDIRECTED, rule.message, reason=f"policy:{rule.name}")
            )

        # Gate 1: retrieval relevance floor. Below it, abstain honestly
        # instead of synthesizing from noise.
        passages = [
            p for p in self.index.search(question, top_k=self.top_k)
            if p.score >= self.min_score
        ]
        if not passages:
            return finish(
                Answer(
                    Status.ABSTAINED,
                    "I don't have verified information to answer that.",
                    reason="below retrieval threshold",
                )
            )

        # Gate 1b: question-term coverage. If most of the question's content
        # words never appear in the retrieved material, retrieval matched on
        # a stray word (e.g. "Earth" in a question about grains of sand) —
        # abstain rather than answer a different question.
        question_stems = stems(question)
        if question_stems:
            covered = set()
            for passage in passages:
                covered |= stems(passage.chunk.text)
            coverage = len(question_stems & covered) / len(question_stems)
            if coverage < self.min_coverage:
                return finish(
                    Answer(
                        Status.ABSTAINED,
                        "I don't have verified information to answer that.",
                        sources=passages,
                        reason=f"low question-term coverage ({coverage:.2f})",
                    )
                )

        # Gate 2: synthesis + deterministic citation-trace verification,
        # with exactly one corrective retry, then abstention.
        feedback: str | None = None
        for attempt in (1, 2):
            draft = self.synthesizer.synthesize(question, passages, feedback=feedback)
            if not draft or draft.strip().upper() == "INSUFFICIENT":
                return finish(
                    Answer(
                        Status.ABSTAINED,
                        "I don't have verified information to answer that.",
                        sources=passages,
                        reason="synthesizer reported insufficient evidence",
                        attempts=attempt,
                    )
                )
            result = verify_answer(draft, passages, min_overlap=self.min_overlap)
            if result.passed:
                return finish(
                    Answer(Status.ANSWERED, draft, sources=passages, attempts=attempt)
                )
            feedback = "; ".join(result.failures[:3])

        return finish(
            Answer(
                Status.ABSTAINED,
                "I found related material but couldn't verify an answer "
                "against it, so I won't guess.",
                sources=passages,
                reason=f"citation-trace verification failed: {feedback}",
                attempts=2,
            )
        )
