# Phase 5 Walkthrough: Method x Dataset Gap Matrix, Counter-Search, and Experiment Planner

This walkthrough explains how Phase 5 stops the LLM from mistaking *"not in the 15 downloaded papers"* for *"nobody in science has done this"*, and turns a surviving gap into a testable experiment plan.

## What Phase 5 Built

1. **Method × Dataset coverage matrix (`backend/app/gaps.py`, `sessions.gap_matrix`):**
   Using 1 `gemini-3.8-flash` call over strictly verified claims and non-rejected cross-paper relations, ResearchLoop identifies canonical method families (rows) and evaluation datasets/settings (columns). Python validates every cited `paper_id`, `claim_id`, and `relation_id` against the session database, rejects hallucinated IDs, and materializes the complete Cartesian grid (`covered=True` vs empty cells `covered=False`).
2. **Corpus-qualified wording (`ensure_corpus_qualified_wording`):**
   Every gap description is normalized in code to drop overclaims (*"nobody has done"*, *"never been studied"*) and explicitly say `"Not found in the retrieved corpus of N papers..."`.
3. **Adversarial counter-search (`run_counter_search`):**
   For each candidate gap, ResearchLoop stores `queries_used` (the original question plus the targeted `counter_search_query`) and runs an OpenAlex search **without** `is_oa:true` (`open_access_only=False`) because paywalled literature can still disprove a gap. Hits whose title and abstract contain meaningful tokens from both `method_name` and `dataset_name` flip the gap status from `candidate` to `weakened_by_counter_search` and attach the top hits to `counter_search_result`.
4. **Structured experiment planner (`backend/app/experiment.py`):**
   Given a selected (or top-ranked) gap plus its supporting verified claims and contradictions, `plan_experiment_for_gap()` makes 1 `gemini-3.8-flash` call to output a falsifiable `hypothesis`, `baseline`, independent/dependent/control `variables`, `dataset`, `metrics`, numbered `procedure`, and `expected_outcome`.
5. **Review and editing routes (`backend/app/main.py`):**
   `POST /sessions/{id}/gaps`, `GET /sessions/{id}/gaps`, `PATCH /gaps/{id}`, `POST /sessions/{id}/experiment`, `GET /sessions/{id}/experiments`, and `PATCH /experiments/{id}` let the user inspect why each gap was proposed, see counter-search evidence, and approve, reject, or edit any gap or experiment plan.

---

## Five Likely Viva Questions and Answers

### 1. Why build a method × dataset matrix before proposing research gaps instead of asking the LLM "what are the research gaps"?
Asking an LLM directly produces fluent, plausible-sounding gaps biased toward pretraining memory rather than what the retrieved papers actually cover. Building the matrix forces every candidate gap to map to a concrete empty cell or unresolved contradiction (`why_proposed`) backed by verified claim IDs and relation IDs.

### 2. Why run counter-search with `open_access_only=False` even though Phase 1 filtered OpenAlex with `is_oa:true`?
Phase 1 needs downloadable PDFs (`is_oa:true`) to extract quotes. Counter-search only inspects titles and abstracts from OpenAlex to check whether a study already evaluated that `(method, dataset)` combination—so a closed-access IEEE or ACM paper still disproves or weakens the proposed gap.

### 3. Why phrase every gap as "not found in the retrieved corpus of N papers" instead of "no prior work exists"?
A 15-paper retrieval pipeline plus a 10-hit counter-search is an empirical sample, not an exhaustive proof over all human knowledge. Explicitly reporting the corpus size and exact search queries keeps scientific claims honest and reproducible.

### 4. Why distinguish `weakened_by_counter_search` from automatically deleting the gap?
A keyword counter-search match on OpenAlex might cover a different threat model or problem formulation (for example, static graphs vs. streaming edge flows). Surfacing the counter-search hits alongside the gap lets the researcher verify whether the gap is genuinely closed or only partially explored.

### 5. Why break the experiment plan into `hypothesis`, `baseline`, `variables`, `dataset`, `metrics`, and `procedure` instead of free-form prose?
Structured fields force the LLM to commit to a falsifiable hypothesis, explicit baselines from the corpus, and controlled variables that a human reviewer can inspect, edit, or reject field-by-field in the UI (`PATCH /experiments/{id}`).
