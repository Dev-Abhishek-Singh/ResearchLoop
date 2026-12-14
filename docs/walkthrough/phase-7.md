# Phase 7 Walkthrough: Evaluation Suite, Ablations, README, and Repository Packaging

Phase 7 closes the engineering loop by comparing ResearchLoop's full evidence-verified pipeline against Plain RAG and single-feature ablations under identical corpora and model settings, documenting human-audit protocols honestly, and packaging the repository with a complete root `README.md`.

## What Phase 7 Built

1. **Deterministic Grounding & Benchmark Metrics (`evaluation/metrics.py`):**
   - `parse_inline_citations()` & `evaluate_report_grounding()`: extract inline `[Paper X, p.Y]` / `[Paper X]` citations from report body prose (excluding the DB-rendered References footer), verify against PostgreSQL `papers` and `paper_pages`, measure what fraction of cited pages map back to `verified=True` verbatim quotes, and verify contradiction routing and corpus/counter-search disclosure.
   - `compute_precision_recall_f1()` & `compute_cohens_kappa()`: exact macro and per-class F1 (`supports`, `contradicts`, `qualifies`, `insufficient`) plus unweighted Cohen's kappa ($\kappa = (p_o - p_e)/(1 - p_e)$).
   - `compute_retrieval_recall()`: reuses `normalize_doi` and `normalize_title` from `app.search` plus token Jaccard matching (`>= 0.85`) to measure what fraction of a published survey's references were discovered.
2. **4-Configuration Ablation Harness (`evaluation/run_ablation.py` & `backend/app/report.py`):**
   - Runs `baseline_rag`, `ablation_no_quote_check` (`include_unverified=True`), `ablation_no_relations` (`include_relations=False`), and `full` using the same 15 Session 1 papers and `gemini-3.8-flash`.
   - Updated `report.py` so `ablation_no_quote_check` accurately sets `unverified_claims_dropped=0` and labels unverified claim inclusion instead of claiming dropped claims.
3. **Live Survey Retrieval Recall (`evaluation/run_retrieval_recall.py`) & Human Audit Templates (`evaluation/audit_tools.py`):**
   - Resolves OpenAlex `referenced_works` for an independent published survey (`Graph Neural Networks for Intrusion Detection: A Survey`, IEEE Access 2023, DOI `10.1109/access.2023.3275789`) and logs both extracted-corpus recall and discovery-pool recall.
   - Exports blind human annotation CSVs (`evaluation/labels/claim_audit_template.csv`, `relation_audit_rater1.csv`, `relation_audit_rater2.csv`, `report_rubric_template.csv`) without pre-filling synthetic labels, alongside CLI scorers `score-kappa` and `score-relations`.
4. **Tests, Root Documentation, and Repository Packaging (`backend/tests/test_evaluation.py`, `README.md`):**
   - Offline tests verifying metric calculations and 4-configuration evaluation with SQLite + fake LLM/embeddings.
   - Root `README.md` covering problem statement, Mermaid architecture diagram, module layout, verified Session 1 benchmark tables, setup commands, and known limitations.

---

## Measured Session 1 Highlights

- **Ablations (`evaluation/results/ablation_summary.md`):**
  - `baseline_rag` (`#1`): `10/10` valid paper+page citations, `7/10` (`70.0%`) quote-backed pages, `0` contradictions surfaced, no corpus/counter-search provenance (`3277/844` tokens, `56.83s`).
  - `ablation_no_quote_check` (`#4`): `38/38` valid paper+page citations, dropped to `35/38` (`92.1%`) quote-backed pages due to all `15` failing-quote claims bypassing filtering (`16311/2435` tokens, `83.88s`).
  - `ablation_no_relations` (`#5`): `30/30` (`100.0%`) quote-backed pages, `0` contradictions surfaced (`11989/2721` tokens, `79.17s`).
  - `full` (`#3`): `37/37` (`100.0%`) quote-backed pages, `3` contradictions highlighted, full corpus/counter-search provenance (`14481/2219` tokens, `38.50s`).
- **Retrieval recall (`evaluation/results/retrieval_recall.json`):** `3/130` (`2.31%`) extracted recall and `5/130` (`3.85%`) single-query discovery recall against IEEE Access 2023 survey `W4376480418`.

---

## Five Likely Viva Questions and Answers

### 1. Why compare Plain RAG against *both* ablations rather than only Plain RAG vs. Full System?
Plain RAG differs from the Full System in multiple dimensions at once (chunk retrieval vs. claim extraction, quote filtering, cross-paper comparison, and counter-search gap matrix). Comparing against only Plain RAG creates a confounded experiment where you cannot isolate which component caused an improvement. Turning off one mechanism at a time (`ablation_no_quote_check` and `ablation_no_relations`) on identical papers and the exact same `gemini-3.8-flash` model proves cleanly that quote filtering drives quote-backed page precision (`92.1% -> 100.0%`) while relation synthesis drives cross-paper contradiction surfacing (`0 -> 3`).

### 2. Why did `ablation_no_quote_check` achieve 100% paper/page existence yet only 92.1% quote-backed pages?
Because its prompt still supplied real database paper IDs and PDF page numbers extracted by PyMuPDF, so citations pointed to pages that physically exist in those PDFs. However, disabling `verified=True` allowed 15 extracted claims whose verbatim quotes could *not* be found on the cited pages to enter synthesis, and 3 of the 38 inline citations in `#4` landed on pages supported only by unverified quotes.

### 3. Does 100% quote-backed citation prove that the synthesized report is 100% factually true?
No, and ResearchLoop explicitly distinguishes syntactic provenance from semantic entailment. Deterministic verification guarantees that a cited verbatim substring actually appears on that exact page after normalization; it does not prove that the LLM paraphrased the claim faithfully without overgeneralizing. That is why ResearchLoop pairs automated checks with human-audit templates (`evaluation/labels/claim_audit_template.csv` and `report_rubric_template.csv`) to measure manual unsupported-claim rate directly.

### 4. Why was Survey Retrieval Recall only 3/130 (2.31%) extracted and 5/130 (3.85%) in discovery, and is that an honest result?
Yes—an honest low metric reveals real architectural bounds rather than hiding behind cherry-picked baselines. Roughly half of the 130 resolved references in the 2023 IEEE Access GNN-IDS survey are general background papers (`LSTM`, `Word2Vec`, `DeepWalk`, `GNN 2008`, `ISCX 2012`) rather than GNN-IDS papers, and ResearchLoop's discovery queries enforce `is_oa:true` (open-access PDFs only) for a single-query top-30 window. Paywalled IEEE/ACM references from before 2023 are filtered out by open-access constraints, while newer open-access arXiv papers from 2024–2026 in Session 1 did not exist yet when the 2023 survey was published.

### 5. Why do the human audit CSVs in `evaluation/labels/` remain unpopulated instead of showing Cohen's kappa scores in code?
Because Cohen's kappa and blind rubric grades measure agreement between real human annotators reviewing raw evidence and anonymized outputs. Generating synthetic human judgments or running a second LLM call disguised as "human rater 2" would fabricate evaluation metrics. Keeping blank templates plus deterministic scoring scripts (`audit_tools.py score-kappa` and `score-relations`) enforces scientific honesty and makes genuine human grading one command away.
