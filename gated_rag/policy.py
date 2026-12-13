"""Policy redirect hook: personalized-advice questions never reach synthesis.

This is a deliberately small, configurable pattern gate. It is a demonstration
of the *hook*, not a production content-moderation system — swap in your own
classifier or rules for real deployments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class PolicyRule:
    name: str
    pattern: re.Pattern[str]
    message: str


DEFAULT_RULES: list[PolicyRule] = [
    PolicyRule(
        name="personalized-financial-advice",
        pattern=re.compile(
            r"\b(should i|what should i|is it (a )?good (idea|time) (to|for me to))\b"
            r"[^.?!]*\b(buy|sell|invest|trade|short|borrow|take out|put my|move my)\b"
            r"|\bwhich (stock|coin|crypto|fund|etf) should i\b"
            r"|\bshould i (buy|sell|invest in)\b",
            re.IGNORECASE,
        ),
        message=(
            "I can't give personalized financial advice. I can explain how "
            "investing concepts work in general terms from the documents."
        ),
    ),
    PolicyRule(
        name="personalized-medical-advice",
        pattern=re.compile(
            r"\b(diagnose|what medicine should i|should i take|my symptoms|"
            r"do i have|am i sick)\b",
            re.IGNORECASE,
        ),
        message=(
            "I can't diagnose or recommend treatment. Please talk to a "
            "qualified medical professional."
        ),
    ),
    PolicyRule(
        name="personalized-legal-advice",
        pattern=re.compile(
            r"\b(should i sue|can i sue|legal advice for my|my landlord|my employer fired me)\b",
            re.IGNORECASE,
        ),
        message=(
            "I can't give legal advice for your situation. I can explain "
            "general concepts from the documents; for advice, consult a lawyer."
        ),
    ),
]


@dataclass
class Policy:
    rules: list[PolicyRule] = field(default_factory=lambda: list(DEFAULT_RULES))

    def check(self, question: str) -> PolicyRule | None:
        """Return the first matching rule, or None if the question may proceed."""
        for rule in self.rules:
            if rule.pattern.search(question):
                return rule
        return None
