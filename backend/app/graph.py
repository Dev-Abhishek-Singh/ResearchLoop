"""LangGraph workflow orchestration with PostgreSQL checkpoints and interrupts.

Why it exists: runs the full pipeline while surviving restarts during human approvals.
Pipeline stage: Phase 6 orchestrator wiring Phases 1-5 and full report synthesis.
"""

from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.analysis import extract_and_verify_claims
from app.config import Settings
from app.db import Gap, Paper, ResearchSession, SessionPaper
from app.experiment import plan_experiment_for_gap
from app.gaps import find_candidate_gaps
from app.planner import generate_research_plan
from app.report import generate_full_report
from app.schemas import WorkflowStatusResponse
from app.search import ingest_approved_papers, search_and_store_candidates


class WorkflowState(TypedDict, total=False):
    """JSON-serializable state persisted across checkpoints in PostgreSQL."""

    session_id: int
    question: str
    target_papers: int
    plan: dict[str, Any]
    approved_queries: list[str]
    discovered_paper_ids: list[int]
    approved_paper_ids: list[int]
    verified_claims_count: int
    unverified_claims_dropped: int
    relations_count: int
    gap_ids: list[int]
    selected_gap_id: int | None
    experiment_id: int | None
    report_id: int | None
    current_step: str


class WorkflowSessionNotFoundError(Exception):
    """Raised when inspecting or resuming a non-existent research session."""


def thread_id_for(session_id: int) -> str:
    """Return the deterministic LangGraph thread_id for a research session.

    Args:
        session_id: Database ID of the ResearchSession.

    Returns:
        Stable thread identifier string stored in PostgreSQL checkpoints.

    Raises:
        None.
    """
    return f"session-{session_id}"


def to_psycopg_conn_string(database_url: str) -> str:
    """Convert a SQLAlchemy postgresql+psycopg URL to a plain psycopg URI.

    Args:
        database_url: SQLAlchemy database URL string.

    Returns:
        Connection string accepted by psycopg and langgraph PostgresSaver.

    Raises:
        None.
    """
    return database_url.replace("postgresql+psycopg://", "postgresql://", 1)


def create_checkpointer_pool(database_url: str) -> ConnectionPool:
    """Create a psycopg ConnectionPool configured for LangGraph PostgresSaver.

    Args:
        database_url: Database connection URL.

    Returns:
        Opened ConnectionPool with autocommit=True and dict_row factory.

    Raises:
        psycopg.OperationalError: If PostgreSQL cannot be reached.
    """
    conn_string = to_psycopg_conn_string(database_url)
    return ConnectionPool(
        conninfo=conn_string,
        max_size=10,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
        open=True,
    )


def build_workflow_graph(
    checkpointer: Any,
    *,
    session_factory: sessionmaker[Session],
    settings: Settings,
    plan_fn: Callable[..., Any] = generate_research_plan,
    search_candidates_fn: Callable[..., Any] = search_and_store_candidates,
    ingest_approved_fn: Callable[..., Any] = ingest_approved_papers,
    analyze_claims_fn: Callable[..., Any] = extract_and_verify_claims,
    relate_fn: Callable[..., Any] | None = None,
    gaps_fn: Callable[..., Any] = find_candidate_gaps,
    experiment_fn: Callable[..., Any] = plan_experiment_for_gap,
    report_fn: Callable[..., Any] = generate_full_report,
) -> Any:
    """Build and compile the ResearchLoop LangGraph with three approval interrupts.

    Args:
        checkpointer: LangGraph checkpointer (PostgresSaver or MemorySaver in tests).
        session_factory: SQLAlchemy sessionmaker yielding short-lived DB sessions.
        settings: Application configuration passed to node implementations.
        plan_fn: Planning step callable (overrideable in tests).
        search_candidates_fn: Paper candidate discovery callable.
        ingest_approved_fn: Approved paper PDF download/extraction callable.
        analyze_claims_fn: Claim extraction & quote verification callable.
        relate_fn: Cross-paper relation synthesis callable.
        gaps_fn: Gap matrix & counter-search callable.
        experiment_fn: Experiment planning callable.
        report_fn: Full report generation callable.

    Returns:
        Compiled LangGraph StateGraph ready for invoke/get_state.

    Raises:
        None.
    """
    if relate_fn is None:
        from app.synthesis import synthesize_claim_relations

        active_relate_fn = synthesize_claim_relations
    else:
        active_relate_fn = relate_fn

    def plan_node(state: WorkflowState) -> dict[str, Any]:
        with session_factory() as db:
            plan_out = plan_fn(
                db,
                state["session_id"],
                settings,
                target_papers=state.get("target_papers", 15),
            )
            return {
                "plan": plan_out.model_dump(),
                "approved_queries": plan_out.search_queries,
                "current_step": "approve_plan",
            }

    def approve_plan_node(state: WorkflowState) -> dict[str, Any]:
        # No side effects before interrupt() because resume restarts this node.
        decision = interrupt(
            {
                "gate": "approve_plan",
                "session_id": state["session_id"],
                "question": state["question"],
                "plan": state.get("plan", {}),
            }
        )
        raw_queries = (
            decision.get("search_queries") if isinstance(decision, dict) else None
        )
        queries = (
            [str(q).strip() for q in raw_queries if str(q).strip()]
            if isinstance(raw_queries, list) and raw_queries
            else list(state.get("approved_queries") or [state["question"]])
        )
        target_papers = int(
            decision.get("target_papers", state.get("target_papers", 15))
            if isinstance(decision, dict)
            else state.get("target_papers", 15)
        )
        with session_factory() as db:
            research_session = db.get(ResearchSession, state["session_id"])
            if research_session is not None:
                updated_plan = dict(state.get("plan") or {})
                updated_plan["search_queries"] = queries
                updated_plan["target_papers"] = target_papers
                research_session.plan = updated_plan
                research_session.status = "plan_approved"
                db.commit()
        return {
            "approved_queries": queries,
            "target_papers": target_papers,
            "current_step": "discover",
        }

    def discover_node(state: WorkflowState) -> dict[str, Any]:
        with session_factory() as db:
            papers, _failures = search_candidates_fn(
                db,
                state["session_id"],
                state.get("approved_queries") or [state["question"]],
                settings,
                max_results_per_source=15,
            )
            return {
                "discovered_paper_ids": [paper.id for paper in papers],
                "current_step": "approve_papers",
            }

    def approve_papers_node(state: WorkflowState) -> dict[str, Any]:
        # Read-only lookup for interrupt payload only; no DB writes before interrupt().
        with session_factory() as db:
            candidate_rows = db.scalars(
                select(Paper)
                .join(SessionPaper, SessionPaper.paper_id == Paper.id)
                .where(SessionPaper.session_id == state["session_id"])
                .order_by(SessionPaper.rank.asc())
            ).all()
            paper_options = [
                {
                    "id": p.id,
                    "title": p.title,
                    "year": p.year,
                    "source": p.source,
                    "pdf_url": p.pdf_url,
                }
                for p in candidate_rows
            ]

        decision = interrupt(
            {
                "gate": "approve_papers",
                "session_id": state["session_id"],
                "papers": paper_options,
                "target_papers": state.get("target_papers", 15),
            }
        )

        selected_ids: list[int] = []
        if isinstance(decision, dict) and isinstance(decision.get("paper_ids"), list):
            allowed = {opt["id"] for opt in paper_options}
            selected_ids = [
                int(pid) for pid in decision["paper_ids"] if int(pid) in allowed
            ]
        if not selected_ids:
            with_pdf = [opt["id"] for opt in paper_options if opt.get("pdf_url")]
            fallback = with_pdf or [opt["id"] for opt in paper_options]
            selected_ids = fallback[: state.get("target_papers", 15)]

        with session_factory() as db:
            links = db.scalars(
                select(SessionPaper).where(
                    SessionPaper.session_id == state["session_id"]
                )
            ).all()
            selected_set = set(selected_ids)
            for link in links:
                link.approved = link.paper_id in selected_set
            research_session = db.get(ResearchSession, state["session_id"])
            if research_session is not None:
                research_session.status = "papers_approved"
            db.commit()

        return {
            "approved_paper_ids": selected_ids,
            "current_step": "analyze",
        }

    def analyze_node(state: WorkflowState) -> dict[str, Any]:
        with session_factory() as db:
            extracted_papers, _failures = ingest_approved_fn(
                db,
                state["session_id"],
                settings,
            )
            claims_resp = analyze_claims_fn(
                db,
                state["session_id"],
                settings,
                paper_ids=[paper.id for paper in extracted_papers],
            )
            return {
                "verified_claims_count": claims_resp.verified_count,
                "unverified_claims_dropped": claims_resp.unverified_count,
                "current_step": "relate",
            }

    def relate_node(state: WorkflowState) -> dict[str, Any]:
        with session_factory() as db:
            rel_resp = active_relate_fn(db, state["session_id"], settings)
            return {
                "relations_count": len(rel_resp.relations),
                "current_step": "gaps",
            }

    def gaps_node(state: WorkflowState) -> dict[str, Any]:
        with session_factory() as db:
            gaps_resp = gaps_fn(db, state["session_id"], settings)
            return {
                "gap_ids": [gap.id for gap in gaps_resp.gaps],
                "current_step": "approve_gap",
            }

    def approve_gap_node(state: WorkflowState) -> dict[str, Any]:
        with session_factory() as db:
            gap_rows = db.scalars(
                select(Gap)
                .where(Gap.session_id == state["session_id"])
                .order_by(Gap.id.asc())
            ).all()
            gap_options = [
                {
                    "id": g.id,
                    "title": g.title,
                    "method_name": g.method_name,
                    "dataset_name": g.dataset_name,
                    "status": g.status,
                    "why_proposed": g.why_proposed,
                }
                for g in gap_rows
            ]

        decision = interrupt(
            {
                "gate": "approve_gap",
                "session_id": state["session_id"],
                "gaps": gap_options,
            }
        )

        chosen_gap_id: int | None = None
        if isinstance(decision, dict) and decision.get("gap_id") is not None:
            candidate_id = int(decision["gap_id"])
            if any(opt["id"] == candidate_id for opt in gap_options):
                chosen_gap_id = candidate_id
        if chosen_gap_id is None and gap_options:
            preferred = [o["id"] for o in gap_options if o["status"] == "candidate"]
            chosen_gap_id = preferred[0] if preferred else gap_options[0]["id"]

        if chosen_gap_id is not None:
            with session_factory() as db:
                gap = db.get(Gap, chosen_gap_id)
                if gap is not None:
                    gap.status = "approved"
                research_session = db.get(ResearchSession, state["session_id"])
                if research_session is not None:
                    research_session.status = "gap_approved"
                db.commit()

        return {
            "selected_gap_id": chosen_gap_id,
            "current_step": "experiment",
        }

    def experiment_node(state: WorkflowState) -> dict[str, Any]:
        with session_factory() as db:
            exp = experiment_fn(
                db,
                state["session_id"],
                settings,
                gap_id=state.get("selected_gap_id"),
            )
            return {
                "experiment_id": exp.id,
                "current_step": "report",
            }

    def report_node(state: WorkflowState) -> dict[str, Any]:
        with session_factory() as db:
            rep = report_fn(db, state["session_id"], settings)
            return {
                "report_id": rep.report_id,
                "current_step": "completed",
            }

    workflow = StateGraph(WorkflowState)
    workflow.add_node("plan", plan_node)
    workflow.add_node("approve_plan", approve_plan_node)
    workflow.add_node("discover", discover_node)
    workflow.add_node("approve_papers", approve_papers_node)
    workflow.add_node("analyze", analyze_node)
    workflow.add_node("relate", relate_node)
    workflow.add_node("gaps", gaps_node)
    workflow.add_node("approve_gap", approve_gap_node)
    workflow.add_node("experiment", experiment_node)
    workflow.add_node("report", report_node)

    workflow.add_edge(START, "plan")
    workflow.add_edge("plan", "approve_plan")
    workflow.add_edge("approve_plan", "discover")
    workflow.add_edge("discover", "approve_papers")
    workflow.add_edge("approve_papers", "analyze")
    workflow.add_edge("analyze", "relate")
    workflow.add_edge("relate", "gaps")
    workflow.add_edge("gaps", "approve_gap")
    workflow.add_edge("approve_gap", "experiment")
    workflow.add_edge("experiment", "report")
    workflow.add_edge("report", END)

    return workflow.compile(checkpointer=checkpointer)


def _extract_interrupt_info(snapshot: Any) -> tuple[bool, str | None, dict | None]:
    interrupts = getattr(snapshot, "interrupts", ()) or ()
    if not interrupts:
        return False, None, None
    first_val = getattr(interrupts[0], "value", None)
    if isinstance(first_val, dict):
        return True, first_val.get("gate"), first_val
    return True, None, {"value": first_val}


def start_workflow_session(
    graph: Any,
    db: Session,
    question: str,
    *,
    target_papers: int = 15,
) -> WorkflowStatusResponse:
    """Create a new ResearchSession and run LangGraph until the first interrupt.

    Args:
        graph: Compiled LangGraph StateGraph with Postgres/Memory checkpointer.
        db: Open SQLAlchemy session.
        question: Research question starting the workflow.
        target_papers: Target paper count for discovery.

    Returns:
        WorkflowStatusResponse showing paused gate and plan payload.

    Raises:
        None.
    """
    research_session = ResearchSession(question=question.strip(), status="planning")
    db.add(research_session)
    db.commit()
    db.refresh(research_session)

    tid = thread_id_for(research_session.id)
    config = {"configurable": {"thread_id": tid}}
    graph.invoke(
        {
            "session_id": research_session.id,
            "question": research_session.question,
            "target_papers": target_papers,
            "current_step": "plan",
        },
        config,
    )
    return get_workflow_status(graph, db, research_session.id)


def get_workflow_status(
    graph: Any,
    db: Session,
    session_id: int,
) -> WorkflowStatusResponse:
    """Inspect persisted LangGraph checkpoint state for a research session.

    Args:
        graph: Compiled LangGraph StateGraph.
        db: Open SQLAlchemy session.
        session_id: ResearchSession ID to inspect.

    Returns:
        WorkflowStatusResponse reflecting paused gate or completed state.

    Raises:
        WorkflowSessionNotFoundError: If session_id does not exist.
    """
    research_session = db.get(ResearchSession, session_id)
    if research_session is None:
        raise WorkflowSessionNotFoundError(f"Session {session_id} not found.")

    tid = thread_id_for(session_id)
    snapshot = graph.get_state({"configurable": {"thread_id": tid}})
    values = dict(getattr(snapshot, "values", {}) or {})
    paused, pending_gate, interrupt_payload = _extract_interrupt_info(snapshot)
    next_nodes = list(getattr(snapshot, "next", ()) or ())
    current_step = (
        pending_gate
        or (next_nodes[0] if next_nodes else None)
        or values.get("current_step")
        or research_session.status
    )

    return WorkflowStatusResponse(
        session_id=session_id,
        thread_id=tid,
        question=research_session.question,
        status=research_session.status,
        current_step=str(current_step),
        paused=paused,
        pending_gate=pending_gate,
        interrupt_payload=interrupt_payload,
        state_values=values,
    )


def resume_workflow_session(
    graph: Any,
    db: Session,
    session_id: int,
    decision: dict[str, Any],
) -> WorkflowStatusResponse:
    """Resume a paused LangGraph workflow from its PostgreSQL checkpoint.

    Args:
        graph: Compiled LangGraph StateGraph.
        db: Open SQLAlchemy session.
        session_id: ResearchSession ID paused at an approval interrupt.
        decision: User approval payload passed into Command(resume=decision).

    Returns:
        Updated WorkflowStatusResponse after advancing to the next gate or END.

    Raises:
        WorkflowSessionNotFoundError: If session_id does not exist.
    """
    research_session = db.get(ResearchSession, session_id)
    if research_session is None:
        raise WorkflowSessionNotFoundError(f"Session {session_id} not found.")

    tid = thread_id_for(session_id)
    config = {"configurable": {"thread_id": tid}}
    graph.invoke(Command(resume=decision), config)
    db.expire_all()
    return get_workflow_status(graph, db, session_id)
