"""Tests run with stdlib unittest (no pytest required): python -m unittest"""

import tempfile
import unittest
from pathlib import Path

from gated_rag.assistant import GatedAssistant, Status
from gated_rag.chunking import Document, chunk_document, chunk_documents, load_documents
from gated_rag.embeddings import HashingTfidfEmbedder, cosine
from gated_rag.evaluate import load_cases, run_eval
from gated_rag.gates import verify_answer
from gated_rag.policy import Policy
from gated_rag.store import Index

ROOT = Path(__file__).resolve().parent.parent


def sample_assistant(**kwargs) -> GatedAssistant:
    index = Index()
    index.build(chunk_documents(load_documents(ROOT / "sample_data")))
    return GatedAssistant(index, **kwargs)


class ChunkingTests(unittest.TestCase):
    def test_chunks_respect_size_and_keep_ids(self):
        doc = Document("d", "D", " ".join(f"Sentence number {i} here." for i in range(60)))
        chunks = chunk_document(doc, max_chars=200)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(c.chunk_id.startswith("d#") for c in chunks))


class EmbeddingTests(unittest.TestCase):
    def test_deterministic_and_similarity_ordering(self):
        emb = HashingTfidfEmbedder()
        emb.fit(["cats sleep all day", "dogs bark at night", "quantum fields"])
        self.assertEqual(emb.embed("cats sleep"), emb.embed("cats sleep"))
        self.assertGreater(
            cosine(emb.embed("cats sleep"), emb.embed("cats sleep all day")),
            cosine(emb.embed("cats sleep"), emb.embed("quantum fields")),
        )


class GateTests(unittest.TestCase):
    def setUp(self):
        self.assistant = sample_assistant()
        self.passages = self.assistant.index.search("How far is Earth from the Sun?")

    def test_uncited_sentence_fails(self):
        result = verify_answer("Earth is far from the Sun.", self.passages)
        self.assertFalse(result.passed)

    def test_untraceable_number_fails(self):
        result = verify_answer(
            "Earth orbits 999.9 million kilometers from the Sun [K1].", self.passages
        )
        self.assertFalse(result.passed)
        self.assertTrue(any("number" in f for f in result.failures))

    def test_traceable_answer_passes(self):
        result = verify_answer(
            "Earth orbits at an average distance of 149.6 million kilometers "
            "from the Sun [K1].",
            self.passages,
        )
        self.assertTrue(result.passed, result.failures)

    def test_unknown_citation_fails(self):
        result = verify_answer("Earth orbits the Sun [K9].", self.passages)
        self.assertFalse(result.passed)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.assistant = sample_assistant()

    def test_answered_with_citations(self):
        answer = self.assistant.ask("How do plants turn sunlight into food?")
        self.assertEqual(answer.status, Status.ANSWERED)
        self.assertIn("[K", answer.text)
        self.assertIn("glucose", answer.text.lower())

    def test_advice_redirected_before_retrieval(self):
        answer = self.assistant.ask("Should I invest my savings in a single stock?")
        self.assertEqual(answer.status, Status.REDIRECTED)
        self.assertEqual(answer.sources, [])

    def test_obscure_abstains(self):
        answer = self.assistant.ask("Who won the 2099 Martian chess championship?")
        self.assertEqual(answer.status, Status.ABSTAINED)

    def test_stray_word_match_abstains(self):
        answer = self.assistant.ask("Exactly how many grains of sand are there on Earth?")
        self.assertEqual(answer.status, Status.ABSTAINED)

    def test_corrective_retry_then_abstain(self):
        class HallucinatingSynthesizer:
            def __init__(self):
                self.calls = 0

            def synthesize(self, question, passages, feedback=None):
                self.calls += 1
                return "Earth orbits 999.9 million kilometers from the Sun [K1]."

        synth = HallucinatingSynthesizer()
        assistant = sample_assistant(synthesizer=synth)
        answer = assistant.ask("How far is Earth from the Sun?")
        self.assertEqual(answer.status, Status.ABSTAINED)
        self.assertEqual(synth.calls, 2)  # one corrective retry, then abstain
        self.assertEqual(answer.attempts, 2)

    def test_retry_can_recover(self):
        class FlakySynthesizer:
            def __init__(self):
                self.calls = 0

            def synthesize(self, question, passages, feedback=None):
                self.calls += 1
                if feedback is None:
                    return "Earth is very far away indeed."
                return (
                    "Earth orbits at an average distance of 149.6 million "
                    "kilometers from the Sun [K1]."
                )

        assistant = sample_assistant(synthesizer=FlakySynthesizer())
        answer = assistant.ask("How far is Earth from the Sun?")
        self.assertEqual(answer.status, Status.ANSWERED)
        self.assertEqual(answer.attempts, 2)


class PolicyTests(unittest.TestCase):
    def test_general_education_question_passes(self):
        self.assertIsNone(Policy().check("What is an index fund?"))


class StoreTests(unittest.TestCase):
    def test_sqlite_roundtrip(self):
        index = Index()
        index.build(chunk_documents(load_documents(ROOT / "sample_data")))
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "index.db"
            index.save(db)
            loaded = Index.load(db)
        self.assertEqual(len(loaded.chunks), len(index.chunks))
        top = loaded.search("speed of light kilometers per second")[0]
        self.assertEqual(top.chunk.doc_id, "solar-system")


class EvalTests(unittest.TestCase):
    def test_shipped_eval_passes(self):
        results = run_eval(sample_assistant(), load_cases(ROOT / "eval" / "questions.jsonl"))
        failures = [r for r in results if not r.passed]
        self.assertEqual(failures, [], [f"{r.case.question}: {r.detail}" for r in failures])


if __name__ == "__main__":
    unittest.main()
