# Phase 2 Walkthrough: Page-Aware Chunking, Local Embeddings, and Baseline RAG

This walkthrough explains how Phase 2 turns stored paper pages into searchable 384-dimensional vectors in PostgreSQL and generates the baseline RAG report to beat in later phases.

## What Phase 2 Built

1. **Page-aware text chunking (`backend/app/pdf.py` — `chunk_text`, `chunk_pages`):**
   Each stored `PaperPage` (~3,000–5,000 characters) is split into overlapping chunks (`max_chars=1200`, `overlap_chars=150`) along natural breaks (`\n\n`, `. `, `\n`, `" "`). Every chunk keeps its exact `paper_id` and 1-indexed `page_number` so citations can always trace back to a page.
2. **Local embeddings & pgvector retrieval (`backend/app/embeddings.py`, `backend/app/db.py`):**
   - `BAAI/bge-small-en-v1.5` runs **100% locally** via `fastembed` (`CPUExecutionProvider`) — zero embedding API calls or external rate limits.
   - `embed_passages()` uses `passage_embed()` when indexing chunks; `embed_query()` uses `query_embed()`, which applies BGE's retrieval prefix automatically.
   - Vectors (`384` floats) are stored in PostgreSQL `chunks` with an HNSW cosine index (`vector_cosine_ops`) and queried via `Chunk.embedding.cosine_distance(...)`.
3. **Single-entrypoint LLM wrapper (`backend/app/llm.py` — `generate_structured`):**
   Every LLM call in ResearchLoop passes through one function that:
   - checks a SHA-256 disk cache keyed on `(model, system_instruction, prompt, schema, temperature)`,
   - enforces a minimum delay between live API calls,
   - retries transient `429`/`5xx` `APIError` failures with exponential backoff (`4s, 8s, 16s`),
   - validates the JSON payload against the Pydantic schema, and
   - logs token counts (`prompt_tokens`, `output_tokens`) and latency seconds.
4. **Baseline RAG pipeline (`backend/app/baseline.py`, `backend/app/main.py`):**
   `POST /sessions/{session_id}/baseline` indexes unchunked session papers idempotently, retrieves the top-k nearest chunks (`k=12`), prompts Gemini Flash with chunks isolated inside `<untrusted_paper_chunks>` delimiters, filters out any hallucinated paper IDs, renders the `## References` list directly from PostgreSQL `papers` rows, and persists the Markdown in `reports`.

## Why Build Plain RAG First

Plain RAG gives us an honest baseline before adding verified claim extraction (Phase 3), cross-paper claim relations (Phase 4), and method-by-dataset gap matrices (Phase 5). Because baseline RAG only sees the top-12 nearest chunks (~3–5 pages out of 243 total pages), it can miss papers outside the top-12, overlook contradictions across sections, and propose gaps without checking the full corpus. Measuring full ResearchLoop against this baseline on the exact same papers and model is the core ablation in Phase 7.

---

## Five Likely Viva Questions and Answers

### 1. Why run `BAAI/bge-small-en-v1.5` locally via `fastembed` on CPU instead of calling an embedding API or pulling GPU CUDA libraries?
`BAAI/bge-small-en-v1.5` is a compact 384-dimensional quantized ONNX model that runs completely offline on this machine with zero API cost or rate limits. Even on CPU, embedding hundreds of chunks from 15 papers takes only a few seconds, while avoiding ~1 GB+ of `onnxruntime-gpu`/CUDA dependencies and 4 GB VRAM contention.

### 2. Why keep `max_chars=1200` and `overlap_chars=150` per page instead of chunking across page boundaries?
`bge-small-en-v1.5` has a 512-token input window; 1,200 characters (~300–350 tokens) fits without silent truncation. Keeping chunks strictly within each `PaperPage` preserves exact 1-indexed `page_number` attribution, while 150-character word-aligned overlap prevents losing sentences split across chunk boundaries.

### 3. Why use `query_embed()` for the question and `passage_embed()` for chunks instead of calling `embed()` on both?
BGE retrieval models (`BAAI/bge-small-en-v1.5`) are asymmetrically trained: short queries expect the instructional prefix `"Represent this sentence for searching relevant passages: "` while passages do not. Calling `fastembed`'s `query_embed()` and `passage_embed()` handles that distinction automatically.

### 4. How does `llm.py` enforce free-tier discipline and avoid silent failures?
All LLM calls go through `generate_structured()`, which hashes `(model, system_instruction, prompt, schema, temperature)` on disk so repeated runs cost zero quota, throttles live calls, backs off exponentially on HTTP `429`, logs token usage and latency, and validates every response with Pydantic—raising explicit `LLMConfigurationError`, `LLMRateLimitError`, or `LLMResponseError` exceptions on failure.

### 5. What weaknesses of plain RAG does this Phase 2 baseline intentionally expose?
Top-12 chunk retrieval only sees a small fraction of the 15-paper corpus, has no verbatim quote verification step, and does not compare claims across papers for support or contradiction. Even so, it still enforces prompt delimiters (`<untrusted_paper_chunks>`) and database-rendered references so the baseline never fabricates citations.
