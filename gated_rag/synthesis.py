"""Answer synthesis: extractive by default, LLM optional.

Extractive synthesis composes an answer from the most relevant sentences of
the retrieved passages, each carrying its citation. It runs with zero API
keys and cannot invent text — the tradeoff is fluency.

LLM synthesis calls any OpenAI-compatible chat endpoint (Ollama, llama.cpp,
OpenRouter, OpenAI, ...). The model sees ONLY the retrieved passages and must
cite every factual sentence. Its output still has to pass the same
deterministic gates; fluency never substitutes for traceability.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol

from .store import Retrieved
from .text import extract_numbers, split_sentences, stems


class Synthesizer(Protocol):
    def synthesize(
        self, question: str, passages: list[Retrieved], feedback: str | None = None
    ) -> str: ...


class ExtractiveSynthesizer:
    """Pick the most question-relevant sentences from the top passages."""

    def __init__(self, max_sentences: int = 4) -> None:
        self.max_sentences = max_sentences

    def synthesize(
        self, question: str, passages: list[Retrieved], feedback: str | None = None
    ) -> str:
        question_stems = stems(question)
        candidates: list[tuple[float, int, str, str]] = []
        for rank, passage in enumerate(passages):
            for sentence in split_sentences(passage.chunk.text):
                sentence_stems = stems(sentence)
                if not sentence_stems:
                    continue
                overlap = len(question_stems & sentence_stems)
                # Rank by question overlap, tie-broken by passage score.
                score = overlap + passage.score
                if {"far", "much", "many", "port", "distance", "speed", "percent"} & question_stems and extract_numbers(sentence):
                    score += 1.5  # quantity questions want the sentence with the number
                candidates.append((score, -rank, sentence, passage.citation))
        candidates.sort(reverse=True)

        picked: list[tuple[int, str, str]] = []
        seen: set[str] = set()
        for score, neg_rank, sentence, citation in candidates:
            if len(picked) >= self.max_sentences:
                break
            if score <= 0 or sentence in seen:
                continue
            # Require at least one shared content word with the question for
            # the first sentence; later sentences may add context.
            if not picked and not (question_stems & stems(sentence)):
                continue
            picked.append((-neg_rank, sentence, citation))
            seen.add(sentence)

        picked.sort()  # reading order: by passage rank
        parts = []
        for _, sentence, citation in picked:
            if sentence and sentence[-1] in ".!?":
                parts.append(f"{sentence[:-1]} [{citation}]{sentence[-1]}")
            else:
                parts.append(f"{sentence} [{citation}].")
        return " ".join(parts)


_SYSTEM_PROMPT = """You answer questions using ONLY the numbered source passages provided.
Rules:
- Every factual sentence must end with a citation like [K1] naming the passage it came from.
- Use only facts, numbers, and names that appear in the cited passage.
- If the passages do not answer the question, reply with exactly: INSUFFICIENT
- Be concise: at most 5 sentences. No preamble, no advice, no speculation."""


class LLMSynthesizer:
    """OpenAI-compatible chat endpoint (Ollama / llama.cpp / hosted APIs)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("GATED_RAG_LLM_URL", "http://localhost:11434/v1")).rstrip("/")
        self.model = model or os.environ.get("GATED_RAG_LLM_MODEL", "llama3.1:8b")
        self.api_key = api_key or os.environ.get("GATED_RAG_LLM_KEY", "")
        self.timeout = timeout

    def synthesize(
        self, question: str, passages: list[Retrieved], feedback: str | None = None
    ) -> str:
        sources = "\n\n".join(
            f"[{p.citation}] ({p.chunk.title}) {p.chunk.text}" for p in passages
        )
        user = f"Sources:\n{sources}\n\nQuestion: {question}"
        if feedback:
            user += (
                "\n\nYour previous answer failed verification: "
                f"{feedback}\nRewrite it so every claim traces to its citation."
            )
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
            }
        ).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read())
        return data["choices"][0]["message"]["content"].strip()
