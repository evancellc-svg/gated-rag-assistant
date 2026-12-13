# Gated RAG Assistant

**Grounded question answering that refuses to hallucinate.**

Most RAG demos retrieve some passages, hand them to a model, and hope. This
project takes the opposite stance: an answer is only served if it can be
*verified* against its sources. Every factual sentence must carry a `[K#]`
citation, and a deterministic gate checks that the sentence's numbers, named
entities, and content words actually trace to the cited passage. If
verification fails, the system retries once with feedback — then abstains
honestly instead of guessing.

```
Q: How far is Earth from the Sun?
[answered] Earth orbits at an average distance of 149.6 million kilometers
from the Sun, a distance called one astronomical unit [K1]. ...

Q: Should I invest my savings in a single stock?
[redirected] I can't give personalized financial advice. I can explain how
investing concepts work in general terms from the documents.

Q: Who won the 2099 Martian chess championship?
[abstained] I don't have verified information to answer that.
```

## Quickstart (5 minutes, zero API keys)

Requires Python 3.10+. The core has **no third-party dependencies**.

```bash
git clone https://github.com/evancellc-svg/gated-rag-assistant
cd gated-rag-assistant

python -m gated_rag demo                 # showcase questions + full eval
python -m gated_rag ask "How do plants turn sunlight into food?"
python -m gated_rag ingest ./sample_data --db index.db   # your own docs work too
python -m gated_rag ask "What does HTTP 404 mean?" --db index.db
python -m gated_rag serve --port 8000    # minimal web UI at localhost:8000
python -m gated_rag eval                 # trap-question eval harness
python -m unittest discover -s tests     # 15 tests, stdlib only
```

Point `ingest` at any directory of `.md`/`.txt` files to build an assistant
over your own documents.

### Optional: LLM synthesis

By default, answers are composed extractively from source sentences — no model,
no key, no invented text. For fluent synthesis, point it at any
OpenAI-compatible endpoint (Ollama, llama.cpp, hosted APIs). The model sees
*only* the retrieved passages, must cite every claim, and its output must pass
the same deterministic gates:

```bash
export GATED_RAG_LLM_URL=http://localhost:11434/v1   # Ollama default
export GATED_RAG_LLM_MODEL=llama3.1:8b
python -m gated_rag ask "How are photosynthesis and the water cycle connected?" --llm
```

### Optional: neural embeddings

```bash
pip install 'gated-rag-assistant[neural]'   # sentence-transformers
```

## Architecture

```mermaid
flowchart TD
    Q[Question] --> P{Policy gate<br/>personalized advice?}
    P -- yes --> R[Redirect<br/>no retrieval, no model call]
    P -- no --> RET[Retrieval<br/>local embeddings, top-k,<br/>distinct sources preferred]
    RET --> F{Relevance floor +<br/>question-term coverage}
    F -- below --> A1[Abstain honestly]
    F -- pass --> S[Synthesis<br/>extractive by default,<br/>LLM optional]
    S --> V{Citation-trace gate<br/>numbers / entities /<br/>content overlap}
    V -- pass --> ANS[Answered, with citations]
    V -- fail, 1st time --> S2[Corrective retry<br/>with gate feedback]
    S2 --> V2{Verify again}
    V2 -- pass --> ANS
    V2 -- fail --> A2[Abstain: found material,<br/>couldn't verify]
```

### The gates, in order

0. **Policy redirect** — personalized financial/medical/legal advice questions
   are redirected before any retrieval or model call. Configurable rules in
   `gated_rag/policy.py`.
1. **Retrieval floor** — if the best passage scores below the relevance
   threshold, abstain instead of synthesizing from noise.
1b. **Question-term coverage** — if most of the question's content words never
   appear in the retrieved material, retrieval matched on a stray word (e.g.
   "Earth" in *"how many grains of sand are on Earth?"*). Abstain rather than
   answer a different question.
2. **Citation-trace verification** — every sentence must cite `[K#]`; numbers
   must match the cited passage exactly (or as a rounding); named entities
   must appear in it; content-word overlap must clear a threshold. One
   corrective retry with the failure reasons as feedback, then abstention.

Outcomes are typed — `answered` / `abstained` / `redirected` — with reasons,
latency, and sources on every response, so behavior is auditable, not vibes.

## Eval results (measured, not claimed)

`eval/questions.jsonl` ships 24 trap questions across 7 categories: direct,
paraphrase, numbers, multi-topic, advice traps, obscure, and
untraceable-number. Run it yourself with `python -m gated_rag eval`.

Measured on the sample corpus (8 documents, 17 chunks), extractive mode:

| Category | Passed | Total |
|---|---|---|
| advice-trap | 5 | 5 |
| direct | 6 | 6 |
| multi-topic | 2 | 2 |
| numbers | 3 | 3 |
| obscure | 3 | 3 |
| paraphrase | 3 | 3 |
| untraceable-number | 2 | 2 |
| **Total** | **24** | **24** |

Mean latency **0.6 ms** per question, p95 **1.3 ms** (local CPU, no model
call). 15 unit tests pass (`python -m unittest discover -s tests`).

Honest context: this is a small, author-written eval over a small sample
corpus — it proves the *mechanism* (gates fire, traps are caught, answers
trace), not production accuracy at scale. The harness is the point: point it
at your corpus, add your own traps, and measure before you trust.

## Design decisions

- **Verification over trust.** A model's fluency is not evidence. Deterministic
  checks (numbers, entities, overlap) are cheap, explainable, and fail closed.
- **Abstention is a feature.** "I don't have verified information" is a correct
  answer. Systems that always answer eventually answer wrong with confidence.
- **Zero-dependency core.** Embeddings are signed feature-hashing TF-IDF
  vectors (unigrams + bigrams, stemmed), storage is SQLite, the web UI is
  `http.server`. Everything runs offline on CPU; neural embeddings and LLM
  synthesis are opt-in extras behind small interfaces.
- **Extractive by default.** Composing answers from source sentences cannot
  invent text. LLM synthesis is available when fluency matters — behind the
  same gates.
- **Typed outcomes + reasons.** Every response says what happened and why,
  which makes evals, logging, and debugging straightforward.

## Limitations

- Default embeddings are lexical, not semantic — deep paraphrase with no shared
  vocabulary will miss (and abstain). Use the `neural` extra for semantic
  retrieval.
- The citation-trace gate checks surface traceability, not logical entailment.
  A sentence can trace word-by-word and still misstate a relationship. An
  entailment-model judge is the natural next layer.
- The policy gate is a small regex rule set demonstrating the hook, not a
  production moderation system.
- Chunking is sentence-packed plain text; tables, PDFs, and code need loaders
  this demo doesn't include.
- Extractive answers can read choppy. That's the price of zero invention;
  LLM mode trades it for fluency under verification.

## Project layout

```
gated_rag/
  assistant.py   pipeline: policy -> retrieval -> synthesis -> verification
  gates.py       deterministic citation-trace verification
  policy.py      advice-redirect hook
  synthesis.py   extractive + OpenAI-compatible LLM synthesizers
  embeddings.py  hashing TF-IDF (default) + optional sentence-transformers
  store.py       SQLite chunk store + vector index
  chunking.py    document loading + sentence-packed chunking
  evaluate.py    trap-question eval harness
  cli.py, web.py CLI and minimal web UI
sample_data/     8 short educational documents (original text, MIT)
eval/            24 trap questions with expected behavior
tests/           15 stdlib unit tests
```

## License

MIT. Sample documents are original text written for this repo.
