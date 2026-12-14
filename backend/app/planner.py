"""Research planning module generating scoped queries before literature search.

Why it exists: turns a research question into concrete search queries for human review.
Pipeline stage: Phase 6 step 1 before Gate 1 approval and paper discovery.
"""

from collections.abc import Callable

from sqlalchemy.orm import Session

from app.config import Settings
from app.db import ResearchSession
from app.llm import LLMUsage, generate_structured
from app.schemas import ResearchPlanDraft, ResearchPlanOut

PLANNER_SYSTEM_INSTRUCTION = (
    "You are an academic research planner. Given a research question, formulate "
    "3-5 crisp keyword search queries suitable for arXiv and OpenAlex, refine "
    "the question scope, and propose clear inclusion and exclusion criteria."
)


class PlannerSessionNotFoundError(Exception):
    """Raised when research planning targets an unknown session ID."""


def generate_research_plan(
    db: Session,
    session_id: int,
    settings: Settings,
    *,
    target_papers: int = 15,
    llm_fn: Callable[..., tuple[ResearchPlanDraft, LLMUsage]] = generate_structured,
) -> ResearchPlanOut:
    """Generate and persist a structured research plan and search queries.

    Args:
        db: Open SQLAlchemy session.
        session_id: ResearchSession ID to plan.
        settings: Application settings specifying Gemini model configuration.
        target_papers: Desired extracted paper count for the session.
        llm_fn: Single structured-LLM entrypoint (overrideable in tests).

    Returns:
        ResearchPlanOut containing refined question, scope, and search queries.

    Raises:
        PlannerSessionNotFoundError: If session_id does not exist.
    """
    research_session = db.get(ResearchSession, session_id)
    if research_session is None:
        raise PlannerSessionNotFoundError(f"Session {session_id} not found.")

    if research_session.plan is not None:
        return ResearchPlanOut.model_validate(research_session.plan)

    prompt = (
        f"Research question:\n{research_session.question}\n\n"
        f"Target corpus size: {target_papers} papers.\n"
        "Generate 3-5 diverse, specific academic search queries (5-8 words each) "
        "plus scope notes and inclusion/exclusion criteria."
    )
    draft, _usage = llm_fn(
        model=settings.llm_model_smart,
        prompt=prompt,
        schema=ResearchPlanDraft,
        settings=settings,
        system_instruction=PLANNER_SYSTEM_INSTRUCTION,
    )

    plan_out = ResearchPlanOut(
        refined_question=draft.refined_question.strip(),
        scope_notes=draft.scope_notes.strip(),
        search_queries=[q.strip() for q in draft.search_queries if q.strip()],
        inclusion_criteria=[c.strip() for c in draft.inclusion_criteria if c.strip()],
        exclusion_criteria=[c.strip() for c in draft.exclusion_criteria if c.strip()],
        target_papers=target_papers,
    )
    research_session.plan = plan_out.model_dump()
    research_session.status = "plan_ready"
    db.commit()
    return plan_out
