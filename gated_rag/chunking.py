"""Document loading and chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .text import split_sentences

SUPPORTED_SUFFIXES = {".md", ".txt", ".markdown"}


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str = ""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str = ""


def load_documents(path: str | Path) -> list[Document]:
    """Load .md/.txt files from a file or directory (recursive)."""
    root = Path(path)
    files = (
        sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
        if root.is_dir()
        else [root]
    )
    docs: list[Document] = []
    for file in files:
        raw = file.read_text(encoding="utf-8", errors="replace")
        title = _extract_title(raw) or file.stem.replace("-", " ").title()
        docs.append(
            Document(
                doc_id=file.stem,
                title=title,
                text=_strip_markdown(raw),
                source=str(file),
            )
        )
    return docs


def _extract_title(raw: str) -> str | None:
    for line in raw.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None


def _strip_markdown(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        if re.match(r"^#{1,6}\s+", line):
            continue  # headings are titles, not body text
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)  # links -> text
        line = line.replace("**", "").replace("__", "").replace("`", "")
        lines.append(line)
    return "\n".join(lines).strip()


def chunk_document(doc: Document, max_chars: int = 450, overlap_sentences: int = 1) -> list[Chunk]:
    """Split a document into sentence-packed chunks with light overlap."""
    sentences = split_sentences(doc.text)
    chunks: list[Chunk] = []
    current: list[str] = []
    size = 0

    def flush() -> None:
        if current:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{len(chunks)}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=" ".join(current),
                    source=doc.source,
                )
            )

    for sentence in sentences:
        if current and size + len(sentence) > max_chars:
            flush()
            current = current[-overlap_sentences:] if overlap_sentences else []
            size = sum(len(s) for s in current)
        current.append(sentence)
        size += len(sentence) + 1
    flush()
    return chunks


def chunk_documents(docs: list[Document], **kwargs) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, **kwargs))
    return out
