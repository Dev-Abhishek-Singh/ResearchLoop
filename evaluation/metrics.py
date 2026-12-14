"""Deterministic evaluation metrics for citations, relations, agreement, and recall.

Why it exists: measures grounded report quality, cross-paper relation F1, inter-rater
agreement (Cohen's kappa), and survey retrieval recall without inventing scores.
Pipeline stage: Phase 7 evaluation utilities shared by scripts and pytest tests.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import (
    Claim,
    ClaimRelation,
    Gap,
    Paper,
    PaperPage,
    Report,
    SessionPaper,
)
from app.search import normalize_doi, normalize_title

_INLINE_CITATION_RE = re.compile(
    r"\[Paper\s+(\d+)(?:\s*,\s*p\.?\s*(\d+))?(?:[^\]]*)\]",
    flags=re.IGNORECASE,
)


def parse_inline_citations(markdown: str) -> list[tuple[int, int | None]]:
    """Extract inline `[Paper X, p.Y]` or `[Paper X]` citations before References.

    Args:
        markdown: Rendered Markdown report text.

    Returns:
        List of `(paper_id, page_number_or_none)` tuples in order of appearance.

    Raises:
        None.
    """
    body = markdown.split("## References", maxsplit=1)[0]
    parsed: list[tuple[int, int | None]] = []
    for paper_raw, page_raw in _INLINE_CITATION_RE.findall(body):
        paper_id = int(paper_raw)
        page_num = int(page_raw) if page_raw else None
        parsed.append((paper_id, page_num))
    return parsed


def evaluate_report_grounding(
    db: Session,
    session_id: int,
    report: Report,
) -> dict[str, Any]:
    """Compute deterministic citation and structural provenance checks on a report.

    Args:
        db: Open SQLAlchemy session.
        session_id: ResearchSession ID the report belongs to.
        report: Persisted Report row to inspect.

    Returns:
        Dictionary summarizing token cost, citation validity, verified/unverified
        claim presence, contradictions surfaced, and corpus provenance flags.

    Raises:
        None.
    """
    session_paper_ids = set(
        db.scalars(
            select(SessionPaper.paper_id).where(SessionPaper.session_id == session_id)
        ).all()
    )
    pages_by_paper: dict[int, set[int]] = {}
    for pid, page_num in db.execute(
        select(PaperPage.paper_id, PaperPage.page_number).where(
            PaperPage.paper_id.in_(session_paper_ids)
        )
    ).all():
        pages_by_paper.setdefault(pid, set()).add(page_num)

    # Also allow papers whose page_count covers page_number if paper_pages rows vary.
    paper_page_counts = {
        pid: count
        for pid, count in db.execute(
            select(Paper.id, Paper.page_count).where(Paper.id.in_(session_paper_ids))
        ).all()
    }

    verified_pairs: set[tuple[int, int]] = set()
    unverified_pairs: set[tuple[int, int]] = set()
    all_claims = db.scalars(select(Claim).where(Claim.session_id == session_id)).all()
    for claim in all_claims:
        pair = (claim.paper_id, claim.page_number)
        if claim.verified:
            verified_pairs.add(pair)
        else:
            unverified_pairs.add(pair)

    inline_citations = parse_inline_citations(report.content)
    valid_paper_citations = 0
    page_specified_citations = 0
    valid_paper_page_citations = 0
    quote_backed_citations = 0
    invalid_citations: list[dict[str, Any]] = []

    for paper_id, page_num in inline_citations:
        paper_exists = paper_id in session_paper_ids
        if paper_exists:
            valid_paper_citations += 1

        if page_num is not None:
            page_specified_citations += 1
            known_pages = pages_by_paper.get(paper_id, set())
            max_page = paper_page_counts.get(paper_id, 0)
            page_exists = paper_exists and (
                page_num in known_pages or (1 <= page_num <= max_page)
            )
            if page_exists:
                valid_paper_page_citations += 1
            else:
                invalid_citations.append({"paper_id": paper_id, "page": page_num})
            if (paper_id, page_num) in verified_pairs:
                quote_backed_citations += 1
        elif not paper_exists:
            invalid_citations.append({"paper_id": paper_id, "page": None})

    total_inline = len(inline_citations)
    paper_validity_rate = (
        round(valid_paper_citations / total_inline, 4) if total_inline else 0.0
    )
    page_validity_rate = (
        round(valid_paper_page_citations / page_specified_citations, 4)
        if page_specified_citations
        else 0.0
    )
    quote_backed_rate = (
        round(quote_backed_citations / page_specified_citations, 4)
        if page_specified_citations
        else 0.0
    )

    non_rejected_relations = db.scalars(
        select(ClaimRelation).where(
            ClaimRelation.session_id == session_id,
            ClaimRelation.user_verdict != "rejected",
        )
    ).all()
    relations_total = len(non_rejected_relations)
    contradictions_total = sum(
        1 for rel in non_rejected_relations if rel.label == "contradicts"
    )
    gaps = db.scalars(select(Gap).where(Gap.session_id == session_id)).all()

    lowered = report.content.lower()
    word_count = len(report.content.split())

    return {
        "report_id": report.id,
        "kind": report.kind,
        "model": report.model,
        "prompt_tokens": report.prompt_tokens,
        "output_tokens": report.output_tokens,
        "total_tokens": report.prompt_tokens + report.output_tokens,
        "latency_seconds": round(report.latency_seconds, 3),
        "word_count": word_count,
        "cited_papers_count": len(report.cited_paper_ids or []),
        "inline_citations_total": total_inline,
        "page_specified_citations": page_specified_citations,
        "valid_paper_citations": valid_paper_citations,
        "valid_paper_page_citations": valid_paper_page_citations,
        "paper_validity_rate": paper_validity_rate,
        "page_validity_rate": page_validity_rate,
        "quote_backed_page_citations": quote_backed_citations,
        "quote_backed_page_rate": quote_backed_rate,
        "invalid_citations": invalid_citations,
        "session_verified_claims": sum(1 for c in all_claims if c.verified),
        "session_unverified_claims": sum(1 for c in all_claims if not c.verified),
        "relations_total_active": (
            0
            if report.kind in ("baseline_rag", "ablation_no_relations")
            else relations_total
        ),
        "relations_available": (
            0
            if report.kind in ("baseline_rag", "ablation_no_relations")
            else contradictions_total
        ),
        "has_highlighted_contradictions": "### highlighted contradictions" in lowered,
        "has_corpus_qualified_wording": "not found in the retrieved corpus" in lowered,
        "has_counter_search_provenance": "counter-search:" in lowered,
        "has_search_queries_listed": "search & counter-search queries used" in lowered,
        "session_gaps_total": len(gaps),
        "session_gaps_weakened_by_counter_search": sum(
            1 for g in gaps if g.status == "weakened_by_counter_search"
        ),
    }


def compute_precision_recall_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] = ("supports", "contradicts", "qualifies", "insufficient"),
) -> dict[str, Any]:
    """Compute per-class and macro Precision, Recall, F1, and accuracy.

    Args:
        y_true: Gold-standard label sequence.
        y_pred: Predicted label sequence of equal length.
        labels: Ordered label vocabulary to report.

    Returns:
        Dictionary with `accuracy`, `macro_f1`, `n_items`, and `per_label` metrics.

    Raises:
        ValueError: If inputs are empty or have mismatched lengths.
    """
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length.")

    n = len(y_true)
    correct = sum(1 for gold, pred in zip(y_true, y_pred, strict=True) if gold == pred)
    per_label: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []

    for label in labels:
        tp = sum(
            1
            for gold, pred in zip(y_true, y_pred, strict=True)
            if gold == label and pred == label
        )
        fp = sum(
            1
            for gold, pred in zip(y_true, y_pred, strict=True)
            if gold != label and pred == label
        )
        fn = sum(
            1
            for gold, pred in zip(y_true, y_pred, strict=True)
            if gold == label and pred != label
        )
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        per_label[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_scores.append(f1)

    macro_f1 = round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else 0.0
    return {
        "n_items": n,
        "accuracy": round(correct / n, 4),
        "macro_f1": macro_f1,
        "per_label": per_label,
    }


def compute_cohens_kappa(
    rater_a: Sequence[str],
    rater_b: Sequence[str],
) -> dict[str, float | int]:
    """Compute unweighted Cohen's kappa inter-rater agreement score.

    Args:
        rater_a: Labels assigned by first human annotator.
        rater_b: Labels assigned by second human annotator.

    Returns:
        Dictionary with `n_items`, `observed_agreement`, `expected_agreement`,
        and `kappa`.

    Raises:
        ValueError: If inputs are empty or have mismatched lengths.
    """
    if not rater_a or len(rater_a) != len(rater_b):
        raise ValueError("rater_a and rater_b must be non-empty and equal length.")

    n = len(rater_a)
    observed = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b) / n
    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    categories = set(counts_a) | set(counts_b)
    expected = sum((counts_a[cat] / n) * (counts_b[cat] / n) for cat in categories)

    if abs(1.0 - expected) < 1e-12:
        kappa = 1.0 if abs(1.0 - observed) < 1e-12 else 0.0
    else:
        kappa = (observed - expected) / (1.0 - expected)

    return {
        "n_items": n,
        "observed_agreement": round(observed, 4),
        "expected_agreement": round(expected, 4),
        "kappa": round(kappa, 4),
    }


def _title_tokens(title: str | None) -> set[str]:
    if not title:
        return set()
    return set(normalize_title(title).split())


def compute_retrieval_recall(
    survey_references: Sequence[Mapping[str, Any]],
    discovered_candidates: Sequence[Mapping[str, Any]],
    *,
    jaccard_threshold: float = 0.85,
) -> dict[str, Any]:
    """Measure what fraction of a published survey's references were discovered.

    Matches references deterministically by normalized DOI, arXiv ID, normalized
    exact title, or high-overlap title token Jaccard similarity (>=4 tokens).

    Args:
        survey_references: Sequence of dicts with `title`, `doi`, `arxiv_id`.
        discovered_candidates: Discovered papers with `title`, `doi`, `arxiv_id`.
        jaccard_threshold: Minimum token Jaccard similarity for fuzzy title match.

    Returns:
        Dictionary with `total_references`, `matched_count`, `recall`,
        `matched_references`, and `missed_references`.

    Raises:
        ValueError: If `survey_references` is empty.
    """
    if not survey_references:
        raise ValueError("survey_references must not be empty.")

    disc_dois = {
        doi
        for item in discovered_candidates
        if (doi := normalize_doi(item.get("doi"))) is not None
    }
    disc_arxiv = {
        str(item["arxiv_id"]).strip().lower()
        for item in discovered_candidates
        if item.get("arxiv_id")
    }
    disc_titles = {
        normalize_title(str(item["title"]))
        for item in discovered_candidates
        if item.get("title")
    }
    disc_token_sets = [
        _title_tokens(str(item["title"]))
        for item in discovered_candidates
        if item.get("title")
    ]

    matched: list[dict[str, str]] = []
    missed: list[dict[str, str]] = []

    for ref in survey_references:
        title = str(ref.get("title") or "").strip()
        doi = normalize_doi(ref.get("doi"))
        arxiv_id = str(ref["arxiv_id"]).strip().lower() if ref.get("arxiv_id") else None
        norm_title = normalize_title(title) if title else ""
        ref_tokens = _title_tokens(title)

        match_reason: str | None = None
        if doi and doi in disc_dois:
            match_reason = "doi"
        elif arxiv_id and arxiv_id in disc_arxiv:
            match_reason = "arxiv_id"
        elif norm_title and norm_title in disc_titles:
            match_reason = "exact_title"
        elif len(ref_tokens) >= 4:
            for cand_tokens in disc_token_sets:
                union = ref_tokens | cand_tokens
                if union and (len(ref_tokens & cand_tokens) / len(union)) >= (
                    jaccard_threshold
                ):
                    match_reason = "title_token_jaccard"
                    break

        entry = {"title": title or "(untitled)", "doi": doi or ""}
        if match_reason is not None:
            entry["match_reason"] = match_reason
            matched.append(entry)
        else:
            missed.append(entry)

    total = len(survey_references)
    return {
        "total_references": total,
        "matched_count": len(matched),
        "recall": round(len(matched) / total, 4),
        "matched_references": matched,
        "missed_references": missed,
    }
