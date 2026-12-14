# Phase 4 Walkthrough: Nearest-Claim Pairing and Evidence Relations

This walkthrough explains how Phase 4 builds the cross-paper evidence graph from verified claims without paying quadratic $O(n^2)$ LLM comparison costs.

## What Phase 4 Built

1. **Evidence relation table (`backend/app/db.py`, `backend/migrations/versions/0005_add_relations.py`):**
   `relations` connects `claim_a_id` and `claim_b_id` (`claim_a_id < claim_b_id`) with one of four labels (`supports`, `contradicts`, `qualifies`, `insufficient`), an explanation (`reason`), embedding cosine `similarity`, and `user_verdict` (`pending`, `accepted`, `rejected`, `edited`). Two PostgreSQL tables (`claims` and `relations`) form the complete evidence graph without needing a separate graph database.
2. **Cross-paper $k$-nearest-neighbor pairing (`backend/app/synthesis.py` — `select_candidate_claim_pairs`):**
   - Queries strictly verified, embedded claims (`verified=True`, `embedding IS NOT NULL`) unless `include_unverified=True` is passed explicitly for Phase 7 ablation testing.
   - For each claim, retrieves its `3` nearest claims from **other papers** (`paper_id != claim.paper_id`) using pgvector cosine distance.
   - Canonicalizes `(min(a, b), max(a, b))` so symmetric edges are classified once rather than twice.
3. **20-pair batched LLM classification (`build_relation_batch_prompt`, `synthesize_claim_relations`):**
   - Sends up to `20` pairs per `gemini-3.5-flash-lite` call inside `<<<BEGIN_UNTRUSTED_CLAIM_PAIRS>>>` delimiters.
   - Code validates every returned `(claim_a_id, claim_b_id)` pair against the exact pairs sent in that batch and rejects any unknown or duplicate pair IDs.
4. **Inspection and human override routes (`backend/app/main.py`):**
   - `POST /sessions/{id}/relations`: runs pairing and batched classification idempotently.
   - `GET /sessions/{id}/relations`: lists relations with both full source claims (`paper_id`, `paper_title`, `page_number`, `quote`), supporting `?label=contradicts` filtering and hiding `user_verdict="rejected"` by default.
   - `PATCH /relations/{id}`: allows accepting, rejecting, or editing a relation's label or reason.

---

## Five Likely Viva Questions and Answers

### 1. Why compare each claim only with its 3 nearest claims from other papers instead of comparing every pair of claims?
With 100–120 claims across 15 papers, comparing every pair requires $\binom{120}{2} = 7{,}140$ comparisons (~357 LLM calls at 20 pairs/call). Unrelated claims (for example, dataset statistics in Paper 1 vs. runtime hardware specs in Paper 12) almost always yield `insufficient`. Using local 384-d embeddings to shortlist only the 3 closest cross-paper neighbors cuts comparisons to at most $3n$ (even fewer after symmetric deduplication) — under ~15–18 calls.

### 2. Why exclude pairs of claims from the same paper (`paper_id != claim.paper_id`)?
ResearchLoop aims to synthesize agreement and contradiction **across** independent studies. Claims inside the same paper naturally reiterate or elaborate on the paper's own thesis, which would waste neighbor slots without revealing cross-paper tensions.

### 3. Why distinguish `contradicts` from `qualifies`?
In literature synthesis, two studies rarely disagree completely; often Study B adds a condition to Study A (for example, "GNNs outperform Random Forest on clean flows" vs. "GNN accuracy degrades when graph structure is adversarially perturbed"). Labeling that nuance `qualifies` instead of flattening everything to `supports` or `contradicts` makes downstream gap finding much sharper.

### 4. How do you prevent the LLM from hallucinating edges between unrelated or non-existent claims?
Each batch prompt lists explicit integer `claim_a_id` and `claim_b_id` attributes, and `synthesize_claim_relations()` normalizes `(min, max)` on every LLM output item and verifies it belongs to `allowed_by_key` for that exact batch before saving to PostgreSQL.

### 5. Why store `user_verdict` and expose `PATCH /relations/{id}` instead of treating LLM relation labels as final truth?
Because relation classification is semantic judgment by a lightweight LLM (`Flash-Lite`), it can misread a qualifier as a contradiction or miss subtle scope differences. Keeping `user_verdict` (`pending`, `accepted`, `rejected`, `edited`) lets the researcher inspect both verbatim quotes side-by-side and reject or fix any wrong edge before gap synthesis.
