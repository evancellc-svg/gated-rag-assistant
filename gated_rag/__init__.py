"""Gated RAG assistant: grounded QA that refuses to hallucinate."""

from .assistant import Answer, GatedAssistant, Status
from .chunking import chunk_documents, load_documents
from .store import Index

__all__ = ["Answer", "GatedAssistant", "Status", "Index", "chunk_documents", "load_documents"]
__version__ = "0.1.0"
