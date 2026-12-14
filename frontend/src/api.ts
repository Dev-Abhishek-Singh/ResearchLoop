import type {
  ClaimSummary,
  ExperimentPlanDetail,
  GapAnalysisResponse,
  GapDetail,
  PaperSummary,
  RelationDetail,
  RelationLabel,
  ReportSummary,
  SessionSummary,
  WorkflowStatus,
} from "./types";

const API_BASE = "/api";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let message = `Request failed with HTTP ${response.status}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        message = payload.detail;
      }
    } catch {
      // Fall back to status code message when error body is not JSON.
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export function listSessions(): Promise<SessionSummary[]> {
  return apiFetch("/sessions");
}

export function startWorkflow(
  question: string,
  targetPapers: number,
): Promise<WorkflowStatus> {
  return apiFetch("/workflows/start", {
    method: "POST",
    body: JSON.stringify({ question, target_papers: targetPapers }),
  });
}

export function getWorkflowStatus(sessionId: number): Promise<WorkflowStatus> {
  return apiFetch(`/sessions/${sessionId}/workflow`);
}

export function resumeWorkflow(
  sessionId: number,
  decision: Record<string, unknown>,
): Promise<WorkflowStatus> {
  return apiFetch(`/sessions/${sessionId}/workflow/resume`, {
    method: "POST",
    body: JSON.stringify({ decision }),
  });
}

export function listSessionPapers(sessionId: number): Promise<PaperSummary[]> {
  return apiFetch(`/sessions/${sessionId}/papers`);
}

export function listSessionClaims(
  sessionId: number,
  verifiedOnly = true,
): Promise<ClaimSummary[]> {
  return apiFetch(`/sessions/${sessionId}/claims?verified_only=${verifiedOnly}`);
}

export function listSessionRelations(
  sessionId: number,
  includeRejected = false,
): Promise<RelationDetail[]> {
  return apiFetch(
    `/sessions/${sessionId}/relations?include_rejected=${includeRejected}`,
  );
}

export function patchRelation(
  relationId: number,
  update: {
    user_verdict?: string;
    label?: RelationLabel;
    reason?: string;
  },
): Promise<RelationDetail> {
  return apiFetch(`/relations/${relationId}`, {
    method: "PATCH",
    body: JSON.stringify(update),
  });
}

export function getSessionGaps(sessionId: number): Promise<GapAnalysisResponse> {
  return apiFetch(`/sessions/${sessionId}/gaps`);
}

export function patchGap(
  gapId: number,
  update: { status?: string; title?: string; description?: string },
): Promise<GapDetail> {
  return apiFetch(`/gaps/${gapId}`, {
    method: "PATCH",
    body: JSON.stringify(update),
  });
}

export function listSessionExperiments(
  sessionId: number,
): Promise<ExperimentPlanDetail[]> {
  return apiFetch(`/sessions/${sessionId}/experiments`);
}

export function patchExperiment(
  experimentId: number,
  update: Partial<
    Pick<
      ExperimentPlanDetail,
      "status" | "hypothesis" | "baseline" | "dataset" | "metrics" | "procedure"
    >
  >,
): Promise<ExperimentPlanDetail> {
  return apiFetch(`/experiments/${experimentId}`, {
    method: "PATCH",
    body: JSON.stringify(update),
  });
}

export function listSessionReports(sessionId: number): Promise<ReportSummary[]> {
  return apiFetch(`/sessions/${sessionId}/reports`);
}

export function generateFullReport(sessionId: number): Promise<ReportSummary> {
  return apiFetch(`/sessions/${sessionId}/report`, {
    method: "POST",
    body: JSON.stringify({}),
  });
}

export function generateBaselineReport(sessionId: number): Promise<ReportSummary> {
  return apiFetch(`/sessions/${sessionId}/baseline`, {
    method: "POST",
    body: JSON.stringify({ top_k: 12 }),
  });
}
