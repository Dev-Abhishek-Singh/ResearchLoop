import { useCallback, useEffect, useState } from "react";
import {
  BookOpen,
  FileText,
  FlaskConical,
  GitBranch,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import {
  generateBaselineReport,
  generateFullReport,
  getSessionGaps,
  getWorkflowStatus,
  listSessionClaims,
  listSessionExperiments,
  listSessionPapers,
  listSessionRelations,
  listSessionReports,
  listSessions,
  patchExperiment,
  patchGap,
  patchRelation,
  resumeWorkflow,
  startWorkflow,
} from "./api";
import { ClaimGraph } from "./components/ClaimGraph";
import { GapsAndExperimentPanel } from "./components/GapsAndExperimentPanel";
import { WorkflowGatePanel } from "./components/WorkflowGatePanel";
import type {
  ClaimSummary,
  ExperimentPlanDetail,
  GapAnalysisResponse,
  PaperSummary,
  RelationDetail,
  RelationLabel,
  ReportSummary,
  SessionSummary,
  WorkflowStatus,
} from "./types";

type TabId = "claims" | "graph" | "gaps" | "reports";

export function App() {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<number | null>(null);
  const [workflow, setWorkflow] = useState<WorkflowStatus | null>(null);
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const [verifiedClaims, setVerifiedClaims] = useState<ClaimSummary[]>([]);
  const [allClaimsCount, setAllClaimsCount] = useState(0);
  const [relations, setRelations] = useState<RelationDetail[]>([]);
  const [gapData, setGapData] = useState<GapAnalysisResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentPlanDetail[]>([]);
  const [reports, setReports] = useState<ReportSummary[]>([]);

  const [newQuestion, setNewQuestion] = useState("");
  const [targetPapers, setTargetPapers] = useState(15);
  const [activeTab, setActiveTab] = useState<TabId>("claims");
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadSessionData = useCallback(async (sessionId: number) => {
    setErrorMsg(null);
    const [
      wf,
      paperRows,
      verifiedRows,
      allRows,
      relRows,
      gapsResp,
      expRows,
      repRows,
    ] = await Promise.all([
      getWorkflowStatus(sessionId).catch(() => null),
      listSessionPapers(sessionId).catch(() => []),
      listSessionClaims(sessionId, true).catch(() => []),
      listSessionClaims(sessionId, false).catch(() => []),
      listSessionRelations(sessionId, false).catch(() => []),
      getSessionGaps(sessionId).catch(() => null),
      listSessionExperiments(sessionId).catch(() => []),
      listSessionReports(sessionId).catch(() => []),
    ]);

    setWorkflow(wf);
    setPapers(paperRows);
    setVerifiedClaims(verifiedRows);
    setAllClaimsCount(allRows.length);
    setRelations(relRows);
    setGapData(gapsResp);
    setExperiments(expRows);
    setReports(repRows);
  }, []);

  const refreshSessions = useCallback(async () => {
    const rows = await listSessions();
    setSessions(rows);
    if (rows.length > 0 && activeSessionId === null) {
      setActiveSessionId(rows[0].id);
      await loadSessionData(rows[0].id);
    }
  }, [activeSessionId, loadSessionData]);

  useEffect(() => {
    void refreshSessions().catch((err) =>
      setErrorMsg(err instanceof Error ? err.message : String(err)),
    );
  }, [refreshSessions]);

  const handleSelectSession = async (sessionId: number) => {
    setActiveSessionId(sessionId);
    await loadSessionData(sessionId);
  };

  const handleStartWorkflow = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newQuestion.trim()) {
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    try {
      const wf = await startWorkflow(newQuestion.trim(), targetPapers);
      setNewQuestion("");
      const rows = await listSessions();
      setSessions(rows);
      setActiveSessionId(wf.session_id);
      await loadSessionData(wf.session_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleResumeGate = async (decision: Record<string, unknown>) => {
    if (activeSessionId === null) {
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    try {
      await resumeWorkflow(activeSessionId, decision);
      const rows = await listSessions();
      setSessions(rows);
      await loadSessionData(activeSessionId);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleUpdateRelation = async (
    relationId: number,
    update: { user_verdict?: string; label?: RelationLabel; reason?: string },
  ) => {
    await patchRelation(relationId, update);
    if (activeSessionId !== null) {
      setRelations(await listSessionRelations(activeSessionId, false));
    }
  };

  const handleUpdateGap = async (
    gapId: number,
    update: { status?: string },
  ) => {
    await patchGap(gapId, update);
    if (activeSessionId !== null) {
      setGapData(await getSessionGaps(activeSessionId));
    }
  };

  const handleUpdateExperiment = async (
    experimentId: number,
    update: Partial<
      Pick<
        ExperimentPlanDetail,
        "status" | "hypothesis" | "baseline" | "dataset"
      >
    >,
  ) => {
    await patchExperiment(experimentId, update);
    if (activeSessionId !== null) {
      setExperiments(await listSessionExperiments(activeSessionId));
    }
  };

  const handleGenerateReport = async (kind: "full" | "baseline") => {
    if (activeSessionId === null) {
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    try {
      if (kind === "full") {
        await generateFullReport(activeSessionId);
      } else {
        await generateBaselineReport(activeSessionId);
      }
      setReports(await listSessionReports(activeSessionId));
      setActiveTab("reports");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const droppedClaimsCount = Math.max(0, allClaimsCount - verifiedClaims.length);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900">
              ResearchLoop
            </h1>
            <p className="text-xs text-slate-500">
              The LLM proposes. Deterministic quote checks, counter-searches, and
              you verify.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <select
              value={activeSessionId ?? ""}
              onChange={(e) => void handleSelectSession(Number(e.target.value))}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm"
            >
              {sessions.length === 0 && <option value="">No sessions yet</option>}
              {sessions.map((s) => (
                <option key={s.id} value={s.id}>
                  Session #{s.id} ({s.status}) — {s.question.slice(0, 48)}
                </option>
              ))}
            </select>

            {activeSessionId !== null && (
              <button
                type="button"
                onClick={() => void loadSessionData(activeSessionId)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Refresh
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-6 py-6">
        <form
          onSubmit={(e) => void handleStartWorkflow(e)}
          className="flex flex-wrap items-end gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
        >
          <div className="min-w-[260px] flex-1">
            <label className="block text-xs font-medium text-slate-700">
              New Research Question (LangGraph Checkpointed Run)
            </label>
            <input
              type="text"
              placeholder="e.g., graph neural networks for encrypted network intrusion detection"
              value={newQuestion}
              onChange={(e) => setNewQuestion(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div className="w-28">
            <label className="block text-xs font-medium text-slate-700">
              Papers
            </label>
            <input
              type="number"
              min={1}
              max={30}
              value={targetPapers}
              onChange={(e) => setTargetPapers(Number(e.target.value) || 15)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <button
            type="submit"
            disabled={busy || !newQuestion.trim()}
            className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {busy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            Start Workflow
          </button>
        </form>

        {errorMsg && (
          <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-800">
            {errorMsg}
          </div>
        )}

        {workflow && (
          <div className="grid gap-3 rounded-xl border border-slate-200 bg-white p-4 sm:grid-cols-4">
            <div>
              <div className="text-xs text-slate-500">Status / Step</div>
              <div className="text-sm font-semibold text-slate-900">
                {workflow.status} ({workflow.current_step})
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Corpus</div>
              <div className="text-sm font-semibold text-slate-900">
                {papers.length} papers
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Verified Claims</div>
              <div className="text-sm font-semibold text-emerald-700">
                {verifiedClaims.length} verified ({droppedClaimsCount} dropped)
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Evidence Graph</div>
              <div className="text-sm font-semibold text-slate-900">
                {relations.length} relations · {gapData?.gaps.length ?? 0} gaps
              </div>
            </div>
          </div>
        )}

        {workflow && (
          <WorkflowGatePanel
            workflow={workflow}
            busy={busy}
            onResume={handleResumeGate}
          />
        )}

        <div className="flex flex-wrap gap-2 border-b border-slate-200 pb-2">
          {(
            [
              { id: "claims", label: "Papers & Verified Claims", icon: ShieldCheck },
              { id: "graph", label: "Claim Graph", icon: GitBranch },
              { id: "gaps", label: "Gaps & Experiment", icon: FlaskConical },
              { id: "reports", label: "Reports", icon: FileText },
            ] as const
          ).map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setActiveTab(id)}
              className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition ${
                activeTab === id
                  ? "bg-slate-900 text-white"
                  : "bg-white text-slate-700 border border-slate-200 hover:bg-slate-100"
              }`}
            >
              <Icon className="h-4 w-4" />
              {label}
            </button>
          ))}
        </div>

        {activeTab === "claims" && (
          <div className="grid gap-6 lg:grid-cols-3">
            <section className="space-y-2">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <BookOpen className="h-4 w-4" />
                Session Papers ({papers.length})
              </h2>
              <div className="max-h-[600px] space-y-2 overflow-y-auto pr-1">
                {papers.map((paper) => (
                  <div
                    key={paper.id}
                    className="rounded-lg border border-slate-200 bg-white p-3 text-xs"
                  >
                    <div className="font-semibold text-slate-900">
                      [Paper {paper.id}] {paper.title}
                    </div>
                    <div className="mt-1 text-slate-500">
                      {paper.year ?? "n.d."} · {paper.source} · {paper.page_count}{" "}
                      pages · {paper.extraction_status}
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="space-y-2 lg:col-span-2">
              <h2 className="text-sm font-semibold text-slate-900">
                Quote-Verified Claims ({verifiedClaims.length} verified,{" "}
                {droppedClaimsCount} unverified dropped)
              </h2>
              <div className="max-h-[600px] space-y-2.5 overflow-y-auto pr-1">
                {verifiedClaims.map((claim) => (
                  <div
                    key={claim.id}
                    className="rounded-lg border border-slate-200 bg-white p-3.5 text-sm"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                      <span>
                        <strong>Paper #{claim.paper_id}</strong> · Page{" "}
                        {claim.page_number}
                      </span>
                      <span className="rounded bg-emerald-50 px-2 py-0.5 font-medium text-emerald-700">
                        {claim.claim_type} · verified quote
                      </span>
                    </div>
                    <p className="mt-1 font-medium text-slate-900">
                      {claim.claim_text}
                    </p>
                    <blockquote className="mt-1.5 border-l-2 border-emerald-400 pl-2.5 text-xs italic text-slate-600">
                      “{claim.quote}”
                    </blockquote>
                  </div>
                ))}
              </div>
            </section>
          </div>
        )}

        {activeTab === "graph" && (
          <ClaimGraph
            relations={relations}
            onUpdateRelation={handleUpdateRelation}
          />
        )}

        {activeTab === "gaps" && (
          <GapsAndExperimentPanel
            gapData={gapData}
            experiments={experiments}
            onUpdateGap={handleUpdateGap}
            onUpdateExperiment={handleUpdateExperiment}
          />
        )}

        {activeTab === "reports" && (
          <div className="space-y-4">
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={busy || activeSessionId === null}
                onClick={() => void handleGenerateReport("full")}
                className="rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
              >
                Generate Full Cited Report
              </button>
              <button
                type="button"
                disabled={busy || activeSessionId === null}
                onClick={() => void handleGenerateReport("baseline")}
                className="rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
              >
                Run Baseline RAG Report
              </button>
            </div>

            {reports.length === 0 ? (
              <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
                No reports generated for this session yet.
              </div>
            ) : (
              <div className="grid gap-4 lg:grid-cols-2">
                {reports.map((report) => (
                  <article
                    key={report.id}
                    className="rounded-xl border border-slate-200 bg-white p-5"
                  >
                    <div className="flex items-center justify-between border-b border-slate-100 pb-2 text-xs text-slate-500">
                      <span className="font-semibold uppercase tracking-wide text-slate-900">
                        Report #{report.id} · {report.kind}
                      </span>
                      <span>
                        {report.model} · {report.prompt_tokens + report.output_tokens}{" "}
                        tokens · {report.latency_seconds.toFixed(1)}s
                      </span>
                    </div>
                    <pre className="mt-3 max-h-[560px] overflow-y-auto whitespace-pre-wrap font-sans text-sm leading-relaxed text-slate-800">
                      {report.content}
                    </pre>
                  </article>
                ))}
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
