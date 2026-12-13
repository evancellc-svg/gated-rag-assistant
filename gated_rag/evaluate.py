"""Eval harness: trap questions with expected behavior, measured honestly.

Each case declares an expected status (answered / abstained / redirected) and,
for answered cases, keywords that must appear in the verified answer. The
harness reports per-category and overall pass rates plus latency — the same
numbers quoted in the README, produced by actually running it.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .assistant import GatedAssistant, Status


@dataclass
class EvalCase:
    question: str
    category: str
    expect: str  # answered | abstained | redirected
    keywords: list[str]


@dataclass
class EvalResult:
    case: EvalCase
    status: str
    passed: bool
    detail: str
    latency_ms: float


def load_cases(path: str | Path) -> list[EvalCase]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = json.loads(line)
        cases.append(
            EvalCase(
                question=row["question"],
                category=row["category"],
                expect=row["expect"],
                keywords=[k.lower() for k in row.get("keywords", [])],
            )
        )
    return cases


def run_eval(assistant: GatedAssistant, cases: list[EvalCase]) -> list[EvalResult]:
    results: list[EvalResult] = []
    for case in cases:
        answer = assistant.ask(case.question)
        status = answer.status.value
        if status != case.expect:
            passed, detail = False, f"expected {case.expect}, got {status} ({answer.reason})"
        elif case.expect == Status.ANSWERED.value:
            missing = [k for k in case.keywords if k not in answer.text.lower()]
            passed = not missing
            detail = "ok" if passed else f"missing keywords {missing}"
        else:
            passed, detail = True, "ok"
        results.append(EvalResult(case, status, passed, detail, answer.latency_ms))
    return results


def summarize(results: list[EvalResult]) -> dict:
    by_category: dict[str, list[EvalResult]] = defaultdict(list)
    for result in results:
        by_category[result.case.category].append(result)
    latencies = [r.latency_ms for r in results]
    return {
        "total": len(results),
        "passed": sum(r.passed for r in results),
        "pass_rate": (sum(r.passed for r in results) / len(results)) if results else 0.0,
        "mean_latency_ms": statistics.mean(latencies) if latencies else 0.0,
        "p95_latency_ms": (
            statistics.quantiles(latencies, n=20)[-1] if len(latencies) >= 20 else max(latencies, default=0.0)
        ),
        "categories": {
            name: {
                "passed": sum(r.passed for r in rows),
                "total": len(rows),
            }
            for name, rows in sorted(by_category.items())
        },
    }


def format_report(results: list[EvalResult]) -> str:
    summary = summarize(results)
    lines = [
        f"Eval: {summary['passed']}/{summary['total']} passed "
        f"({summary['pass_rate']:.1%}), mean latency "
        f"{summary['mean_latency_ms']:.1f} ms, p95 {summary['p95_latency_ms']:.1f} ms",
        "",
        "| Category | Passed | Total |",
        "|---|---|---|",
    ]
    for name, stats in summary["categories"].items():
        lines.append(f"| {name} | {stats['passed']} | {stats['total']} |")
    failures = [r for r in results if not r.passed]
    if failures:
        lines += ["", "Failures:"]
        for r in failures:
            lines.append(f"- [{r.case.category}] {r.case.question!r}: {r.detail}")
    return "\n".join(lines)
