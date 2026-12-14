import { useEffect, useState } from "react";
import { CheckCircle2, Loader2 } from "lucide-react";
import type { WorkflowStatus } from "../types";

interface Props {
  workflow: WorkflowStatus;
  busy: boolean;
  onResume: (decision: Record<string, unknown>) => Promise<void>;
}

interface CandidatePaperOption {
  id: number;
  title: string;
  year: number | null;
  source: string;
  pdf_url: string | null;
}

interface CandidateGapOption {
  id: number;
  title: string;
  method_name: string;
  dataset_name: string;
  status: string;
  why_proposed: string;
}

export function WorkflowGatePanel({ workflow, busy, onResume }: Props) {
  const payload = workflow.interrupt_payload ?? {};

  const [queriesText, setQueriesText] = useState("");
  const [targetPapers, setTargetPapers] = useState(15);
  const [selectedPaperIds, setSelectedPaperIds] = useState<number[]>([]);
  const [selectedGapId, setSelectedGapId] = useState<number | null>(null);

  useEffect(() => {
    if (workflow.pending_gate === "approve_plan") {
      const plan = (payload.plan ?? {}) as {
        search_queries?: string[];
        target_papers?: number;
      };
      setQueriesText((plan.search_queries ?? []).join("\n"));
      setTargetPapers(plan.target_papers ?? 15);
    } else if (workflow.pending_gate === "approve_papers") {
      const papers = (payload.papers ?? []) as CandidatePaperOption[];
      const target = Number(payload.target_papers ?? 15);
      const defaults = papers
        .filter((p) => Boolean(p.pdf_url))
        .slice(0, target)
        .map((p) => p.id);
      setSelectedPaperIds(defaults);
    } else if (workflow.pending_gate === "approve_gap") {
      const gaps = (payload.gaps ?? []) as CandidateGapOption[];
      const preferred = gaps.find((g) => g.status === "candidate") ?? gaps[0];
      setSelectedGapId(preferred ? preferred.id : null);
    }
  }, [workflow.pending_gate, workflow.interrupt_payload]);

  if (!workflow.paused || !workflow.pending_gate) {
    return null;
  }

  if (workflow.pending_gate === "approve_plan") {
    const plan = (payload.plan ?? {}) as {
      refined_question?: string;
      scope_notes?: string;
    };
    return (
      <div className="rounded-xl border border-amber-300 bg-amber-50 p-5 shadow-sm">
        <div className="flex items-center justify-between">
          <div>
            <span className="text-xs font-semibold uppercase tracking-wide text-amber-800">
              Gate 1 · Approval Required
            </span>
            <h2 className="text-lg font-semibold text-slate-900">
              Review Research Plan & Search Queries
            </h2>
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={() => {
              const queries = queriesText
                .split("\n")
                .map((q) => q.trim())
                .filter(Boolean);
              void onResume({
                search_queries: queries,
                target_papers: targetPapers,
              });
            }}
            className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {busy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <CheckCircle2 className="h-4 w-4" />
            )}
            Approve Plan & Discover Papers
          </button>
        </div>

        {plan.refined_question && (
          <p className="mt-2 text-sm text-slate-700">
            <span className="font-medium">Refined scope:</span>{" "}
            {plan.refined_question} — {plan.scope_notes}
          </p>
        )}

        <div className="mt-4 grid gap-4 md:grid-cols-3">
          <div className="md:col-span-2">
            <label className="block text-xs font-medium text-slate-700">
              Search queries (one per line)
            </label>
            <textarea
              rows={4}
              value={queriesText}
              onChange={(e) => setQueriesText(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white p-2.5 text-sm font-mono"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-700">
              Target papers
            </label>
            <input
              type="number"
              min={1}
              max={30}
              value={targetPapers}
              onChange={(e) => setTargetPapers(Number(e.target.value) || 15)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white p-2.5 text-sm"
            />
          </div>
        </div>
      </div>
    );
  }

  if (workflow.pending_gate === "approve_papers") {
    const papers = (payload.papers ?? []) as CandidatePaperOption[];
    const toggle = (id: number) => {
      setSelectedPaperIds((prev) =>
        prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
      );
    };

    return (
      <div className="rounded-xl border border-amber-300 bg-amber-50 p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <span className="text-xs font-semibold uppercase tracking-wide text-amber-800">
              Gate 2 · Approval Required
            </span>
            <h2 className="text-lg font-semibold text-slate-900">
              Select Papers for PDF Extraction & Claim Verification (
              {selectedPaperIds.length} selected / {papers.length} discovered)
            </h2>
          </div>
          <button
            type="button"
            disabled={busy || selectedPaperIds.length === 0}
            onClick={() => void onResume({ paper_ids: selectedPaperIds })}
            className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {busy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <CheckCircle2 className="h-4 w-4" />
            )}
            Approve Selected Papers & Analyze
          </button>
        </div>

        <div className="mt-4 max-h-72 space-y-2 overflow-y-auto pr-1">
          {papers.map((paper) => (
            <label
              key={paper.id}
              className="flex cursor-pointer items-start gap-3 rounded-lg border border-slate-200 bg-white p-3 hover:border-slate-400"
            >
              <input
                type="checkbox"
                checked={selectedPaperIds.includes(paper.id)}
                onChange={() => toggle(paper.id)}
                className="mt-1 h-4 w-4 rounded border-slate-300"
              />
              <div className="min-w-0 flex-1 text-sm">
                <div className="font-medium text-slate-900">{paper.title}</div>
                <div className="mt-0.5 flex flex-wrap gap-2 text-xs text-slate-500">
                  <span>ID #{paper.id}</span>
                  <span>{paper.year ?? "n.d."}</span>
                  <span className="rounded bg-slate-100 px-1.5 py-0.5">
                    {paper.source}
                  </span>
                  <span>
                    {paper.pdf_url ? "PDF available" : "No direct PDF URL"}
                  </span>
                </div>
              </div>
            </label>
          ))}
        </div>
      </div>
    );
  }

  if (workflow.pending_gate === "approve_gap") {
    const gaps = (payload.gaps ?? []) as CandidateGapOption[];
    return (
      <div className="rounded-xl border border-amber-300 bg-amber-50 p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <span className="text-xs font-semibold uppercase tracking-wide text-amber-800">
              Gate 3 · Approval Required
            </span>
            <h2 className="text-lg font-semibold text-slate-900">
              Choose Candidate Research Gap for Experiment Design
            </h2>
          </div>
          <button
            type="button"
            disabled={busy || selectedGapId === null}
            onClick={() => void onResume({ gap_id: selectedGapId })}
            className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {busy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <CheckCircle2 className="h-4 w-4" />
            )}
            Approve Gap & Generate Report
          </button>
        </div>

        <div className="mt-4 space-y-2">
          {gaps.map((gap) => (
            <label
              key={gap.id}
              className="flex cursor-pointer items-start gap-3 rounded-lg border border-slate-200 bg-white p-3 hover:border-slate-400"
            >
              <input
                type="radio"
                name="selectedGap"
                checked={selectedGapId === gap.id}
                onChange={() => setSelectedGapId(gap.id)}
                className="mt-1 h-4 w-4"
              />
              <div className="text-sm">
                <div className="flex items-center gap-2">
                  <span className="font-semibold text-slate-900">
                    {gap.title}
                  </span>
                  <span className="rounded bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-700">
                    {gap.status}
                  </span>
                </div>
                <div className="text-xs text-slate-500">
                  {gap.method_name} × {gap.dataset_name}
                </div>
                <p className="mt-1 text-slate-700">{gap.why_proposed}</p>
              </div>
            </label>
          ))}
        </div>
      </div>
    );
  }

  return null;
}
