# ResearchLoop Ablation Results

- **Generated at (UTC):** 2026-12-14T06:21:26.355081+00:00
- **Session ID:** 1
- **Research Question:** graph neural networks for network intrusion detection
- **Corpus:** 15 extracted papers (95 verified claims, 15 unverified dropped, 234 cross-paper relations / 3 contradictions, 3 gaps / 1 weakened by counter-search)
- **Report Model:** `gemini-3.8-flash`

## Four-Configuration Comparison (Same Papers, Same Smart Model)

| Configuration | Report ID | Cited Papers | Inline `[Paper, p.]` Valid | Quote-Backed Pages | Contradictions Surfaced | Corpus/Counter-Search Scope | Tokens (In / Out) | Latency (s) | Words |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 1. Plain RAG Baseline | #1 | 7 | 10/10 (100.0%) | 7/10 (70.0%) | 0 (table=False) | No | 3277 / 844 | 56.83 | 707 |
| 2. Full w/o Quote Verification | #4 | 15 | 38/38 (100.0%) | 35/38 (92.1%) | 3 (table=True) | Yes | 16311 / 2435 | 83.88 | 2268 |
| 3. Full w/o Cross-Paper Relations | #5 | 15 | 30/30 (100.0%) | 30/30 (100.0%) | 0 (table=False) | Yes | 11989 / 2721 | 79.17 | 2221 |
| 4. Full ResearchLoop System | #3 | 13 | 37/37 (100.0%) | 37/37 (100.0%) | 3 (table=True) | Yes | 14481 / 2219 | 38.50 | 2011 |

## Automated Key Findings

- **Quote verification filtering:** Dropped 15 of 110 extracted claims whose verbatim quotes failed deterministic page verification before synthesis (`ablation_no_quote_check` allowed all of them into the prompt).
- **Cross-paper synthesis & gaps:** `full` surfaces 3 non-rejected cross-paper contradictions alongside highlighted contradiction pairs, whereas `baseline_rag` and `ablation_no_relations` synthesize without explicit claim-relation verification.
- **Human audit status:** Automated checks verify citation existence, page numbers, quote backing, contradiction routing, and token/latency cost; manual unsupported-claim sampling, blind rubric scoring, and Cohen's kappa templates live under `evaluation/labels/` (not pre-filled with synthetic scores).
