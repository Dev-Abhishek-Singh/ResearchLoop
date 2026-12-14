# Phase 3 Walkthrough: Claim Extraction and Verbatim Quote Verification

This walkthrough explains the core thesis of ResearchLoop implemented in Phase 3: **the LLM proposes, Python code verifies**.

## What Phase 3 Built

1. **`claims` table (`backend/app/db.py`, `backend/migrations/versions/0004_add_claims.py`):**
   Every extracted claim stores `session_id`, `paper_id`, `page_number`, `claim_text`, `claim_type` (`finding`, `method`, `limitation`, `dataset`), the verbatim `quote`, a boolean `verified` flag, `verification_reason`, and an HNSW-indexed `VECTOR(384)` `embedding` (populated **only** when `verified=True`).
2. **Untrusted page-delimited extraction (`backend/app/analysis.py` — `build_claim_extraction_prompt`):**
   One `gemini-3.5-flash-lite` structured call per paper sends the paper's extracted pages delimited by `<<<BEGIN_UNTRUSTED_PAPER>>>` and `<<<PAGE N>>>`, instructing the model to treat all paper text as untrusted data and pair each claim with a contiguous verbatim quote copied from that exact page.
3. **Deterministic quote verifier (`normalize_for_quote_match`, `verify_quote_on_page`):**
   Python checks every returned claim before it can ever be embedded or used downstream:
   - confirms `page_number` exists in that paper's `paper_pages` rows,
   - rejects short or trivial quotes (`< 20` non-whitespace characters or `< 4` words),
   - normalizes `NFKC` ligatures (`ﬁ` -> `fi`, `ﬂ` -> `fl`), zero-width characters, curly quotes/dashes, line-break hyphens (`topolog-\nical` -> `topological`), and collapsed whitespace,
   - checks whether the normalized quote is an exact contiguous substring of that exact page's normalized text (with an intra-word hyphen fallback for wrapped compound words like `self-\nsupervised`).
4. **Strict gating & auditability (`extract_and_verify_claims`, `backend/app/main.py`):**
   - Claims failing the check are logged with `WARNING`, marked `verified=False` with `verification_reason`, left with `embedding=None`, and excluded from `GET /sessions/{id}/claims` by default (`verified_only=True`).
   - Verified claims are batch-embedded locally using `BAAI/bge-small-en-v1.5` so Phase 4 can find each claim's nearest neighbors across other papers.

---

## Five Likely Viva Questions and Answers

### 1. What does the quote check prove—and what does it NOT prove?
It proves deterministically that the cited `paper_id` and `page_number` exist and contain the exact normalized quote string on that page. It does **not** prove semantic entailment (whether the claim logically follows from that quote), which is why Phase 7 evaluation measures the unsupported-claim rate manually on a sampled subset.

### 2. Why normalize line-break hyphens, ligatures, and spaces instead of using fuzzy string matching (like Levenshtein distance)?
Academic PDFs frequently introduce ligature glyphs (`ﬁ`), curly quotes, and line-break hyphenation (`topolog-\nical`) during text extraction, which are formatting artifacts rather than content changes. Conversely, fuzzy edit distance could accidentally accept a hallucinated metric change such as `94.2%` turned into `99.2%` (a 1-character edit!). Deterministic normalization handles PDF formatting artifacts while keeping numbers and words exact.

### 3. Why reject short quotes (`< 20` characters or `< 4` words)?
Without a minimum length threshold, a degenerate model output or prompt injection could emit `"the"` or `"results show"` as a quote, which matches almost every academic page and would defeat the purpose of verification.

### 4. Why store `verified=False` claims in the `claims` table with `embedding=None` instead of deleting them completely?
Keeping rejected claims with `verified=False` and `verification_reason` makes the drop rate auditable (`unverified_count`), prevents them from entering vector search (`embedding=None`) or downstream synthesis (`WHERE verified = true`), and enables Phase 7's ablation study (`Full system without quote verification`) on the exact same extracted claims without calling the LLM again.

### 5. Why use `gemini-3.5-flash-lite` (`LLM_MODEL_BULK`) for Phase 3 extraction instead of `gemini-3.8-flash` (`LLM_MODEL_SMART`)?
Claim extraction runs once per paper across the whole corpus (~15 calls per session), making it the highest-volume step in the pipeline. Using Flash-Lite preserves Flash (`LLM_MODEL_SMART`) quota for lower-volume synthesis steps (gap analysis, experiment planning, and final report writing) while `llm.py` caches every paper's structured response on disk.
