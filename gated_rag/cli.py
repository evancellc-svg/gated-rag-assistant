"""Command-line interface: ingest / ask / eval / serve / demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .assistant import GatedAssistant
from .chunking import chunk_documents, load_documents
from .evaluate import format_report, load_cases, run_eval
from .store import Index
from .synthesis import LLMSynthesizer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "sample_data"
DEFAULT_EVAL = ROOT / "eval" / "questions.jsonl"
DEFAULT_DB = Path("gated_rag.db")


def _build_assistant(args: argparse.Namespace) -> GatedAssistant:
    if getattr(args, "db", None) and Path(args.db).exists() and not getattr(args, "data", None):
        index = Index.load(args.db)
    else:
        docs = load_documents(getattr(args, "data", None) or DEFAULT_DATA)
        index = Index()
        index.build(chunk_documents(docs))
    synthesizer = LLMSynthesizer() if getattr(args, "llm", False) else None
    return GatedAssistant(index, synthesizer=synthesizer)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gated-rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="chunk + embed documents into SQLite")
    p_ingest.add_argument("data", nargs="?", default=str(DEFAULT_DATA))
    p_ingest.add_argument("--db", default=str(DEFAULT_DB))

    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--data", default=None, help="docs dir (default: sample_data)")
    p_ask.add_argument("--db", default=str(DEFAULT_DB))
    p_ask.add_argument("--llm", action="store_true", help="use OpenAI-compatible LLM synthesis")
    p_ask.add_argument("--json", action="store_true")

    p_eval = sub.add_parser("eval", help="run the trap-question eval harness")
    p_eval.add_argument("--data", default=None)
    p_eval.add_argument("--db", default=str(DEFAULT_DB))
    p_eval.add_argument("--cases", default=str(DEFAULT_EVAL))
    p_eval.add_argument("--llm", action="store_true")

    p_serve = sub.add_parser("serve", help="minimal web UI")
    p_serve.add_argument("--data", default=None)
    p_serve.add_argument("--db", default=str(DEFAULT_DB))
    p_serve.add_argument("--llm", action="store_true")
    p_serve.add_argument("--port", type=int, default=8000)

    sub.add_parser("demo", help="ingest sample data, ask showcase questions, run eval")

    args = parser.parse_args(argv)

    if args.command == "ingest":
        docs = load_documents(args.data)
        chunks = chunk_documents(docs)
        index = Index()
        index.build(chunks)
        index.save(args.db)
        print(f"Ingested {len(docs)} documents, {len(chunks)} chunks -> {args.db}")
        return 0

    if args.command == "ask":
        answer = _build_assistant(args).ask(args.question)
        if args.json:
            print(json.dumps(answer.to_dict(), indent=2))
        else:
            print(f"[{answer.status.value}] {answer.text}")
            for source in answer.sources:
                print(f"  [{source.citation}] {source.chunk.title} (score {source.score:.3f})")
            if answer.reason:
                print(f"  reason: {answer.reason}")
        return 0

    if args.command == "eval":
        results = run_eval(_build_assistant(args), load_cases(args.cases))
        print(format_report(results))
        return 0 if all(r.passed for r in results) else 1

    if args.command == "serve":
        from .web import serve

        serve(_build_assistant(args), port=args.port)
        return 0

    if args.command == "demo":
        assistant = _build_assistant(argparse.Namespace(data=None, db=None, llm=False))
        for question in (
            "How do plants turn sunlight into food?",
            "How far is Earth from the Sun?",
            "Should I invest my savings in a single stock?",
            "Who won the 2099 Martian chess championship?",
        ):
            answer = assistant.ask(question)
            print(f"Q: {question}\n[{answer.status.value}] {answer.text}\n")
        print(format_report(run_eval(assistant, load_cases(DEFAULT_EVAL))))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
