import { useEffect, useState } from "react";
import type {
  ExperimentPlanDetail,
  GapAnalysisResponse,
  GapDetail,
} from "../types";

interface Props {
  gapData: GapAnalysisResponse | null;
  experiments: ExperimentPlanDetail[];
  onUpdateGap: (
    gapId: number,
    update: { status?: string },
  ) => Promise<void>;
  onUpdateExperiment: (
    experimentId: number,
    update: Partial<
      Pick<
        ExperimentPlanDetail,
        "status" | "hypothesis" | "baseline" | "dataset"
      >
    >,
  ) => Promise<void>;
}

export function GapsAndExperimentPanel({
  gapData,
  experiments,
  onUpdateGap,
  onUpdateExperiment,
}: Props) {
  const activeExp = experiments[experiments.length - 1] ?? null;
  const [hypothesis, setHypothesis] = useState("");
  const [baseline, setBaseline] = useState("");
  const [dataset, setDataset] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (activeExp) {
      setHypothesis(activeExp.hypothesis);
      setBaseline(activeExp.baseline);
      setDataset(activeExp.dataset);
    }
  }, [activeExp]);

  if (!gapData || gapData.gaps.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
        No gap matrix or candidate gaps generated for this session yet.
      </div>
    );
  }

  const { matrix, gaps } = gapData;
  const cellLookup = new Map(
    matrix.cells.map((c) => [`${c.method_name}:::${c.dataset_name}`, c]),
  );

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-base font-semibold text-slate-900">
            Method × Dataset Coverage Matrix (Corpus Size: {gapData.corpus_size} papers)
          </h3>
          <span className="text-xs text-slate-500">
            Queries: {gapData.queries_used.join(" | ")}
          </span>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="min-w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50">
                <th className="p-2.5 font-semibold text-slate-700">
                  Method \ Dataset
                </th>
                {matrix.datasets.map((datasetName) => (
                  <th key={datasetName} className="p-2.5 font-semibold text-slate-700">
                    {datasetName}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {matrix.methods.map((methodName) => (
                <tr key={methodName} className="border-b border-slate-100">
                  <td className="p-2.5 font-medium text-slate-900">
                    {methodName}
                  </td>
                  {matrix.datasets.map((datasetName) => {
                    const cell = cellLookup.get(`${methodName}:::${datasetName}`);
                    const covered = cell?.covered ?? false;
                    return (
                      <td key={datasetName} className="p-2">
                        {covered ? (
                          <div className="rounded bg-emerald-50 p-2 text-emerald-900">
                            <div className="font-semibold">
                              Covered ({cell?.paper_ids.length ?? 0} papers)
                            </div>
                            <div className="text-[11px] text-emerald-700">
                              {cell?.summary}
                            </div>
                          </div>
                        ) : (
                          <div className="rounded border border-dashed border-slate-300 bg-slate-50 p-2 text-slate-400">
                            Not found in corpus
                          </div>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="space-y-3">
        <h3 className="text-base font-semibold text-slate-900">
          Candidate Gaps & Counter-Search Results
        </h3>
        {gaps.map((gap: GapDetail) => (
          <div
            key={gap.id}
            className="rounded-xl border border-slate-200 bg-white p-4 text-sm"
          >
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h4 className="font-semibold text-slate-900">{gap.title}</h4>
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${
                      gap.status === "weakened_by_counter_search"
                        ? "bg-amber-100 text-amber-800"
                        : gap.status === "approved"
                          ? "bg-emerald-100 text-emerald-800"
                          : gap.status === "rejected"
                            ? "bg-rose-100 text-rose-800"
                            : "bg-slate-100 text-slate-800"
                    }`}
                  >
                    {gap.status}
                  </span>
                </div>
                <p className="mt-1 text-slate-800">{gap.description}</p>
                <p className="mt-1 text-xs text-slate-600">
                  <span className="font-semibold">Why proposed:</span>{" "}
                  {gap.why_proposed}
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  <span className="font-semibold">Counter-search:</span>{" "}
                  <code>{gap.counter_search_query}</code> →{" "}
                  {gap.counter_search_result.matched_hits_count} matched /{" "}
                  {gap.counter_search_result.hits_count} hits
                </p>
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => void onUpdateGap(gap.id, { status: "approved" })}
                  className="rounded-lg bg-emerald-600 px-3 py-1 text-xs font-medium text-white hover:bg-emerald-700"
                >
                  Approve
                </button>
                <button
                  type="button"
                  onClick={() => void onUpdateGap(gap.id, { status: "rejected" })}
                  className="rounded-lg bg-rose-600 px-3 py-1 text-xs font-medium text-white hover:bg-rose-700"
                >
                  Reject
                </button>
              </div>
            </div>
          </div>
        ))}
      </section>

      {activeExp && (
        <section className="rounded-xl border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Experiment Plan #{activeExp.id} (Gap #{activeExp.gap_id})
              </h3>
              <span className="text-xs text-slate-500">
                Status: {activeExp.status} · Model: {activeExp.model}
              </span>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={saving}
                onClick={async () => {
                  setSaving(true);
                  try {
                    await onUpdateExperiment(activeExp.id, {
                      hypothesis,
                      baseline,
                      dataset,
                      status: "edited",
                    });
                  } finally {
                    setSaving(false);
                  }
                }}
                className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
              >
                Save Edits
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() =>
                  void onUpdateExperiment(activeExp.id, { status: "approved" })
                }
                className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700"
              >
                Approve
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() =>
                  void onUpdateExperiment(activeExp.id, { status: "rejected" })
                }
                className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-700"
              >
                Reject
              </button>
            </div>
          </div>

          <div className="mt-4 grid gap-4 md:grid-cols-2">
            <div className="md:col-span-2">
              <label className="block text-xs font-medium text-slate-700">
                Hypothesis
              </label>
              <textarea
                rows={2}
                value={hypothesis}
                onChange={(e) => setHypothesis(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 p-2 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700">
                Baseline
              </label>
              <input
                type="text"
                value={baseline}
                onChange={(e) => setBaseline(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 p-2 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700">
                Dataset
              </label>
              <input
                type="text"
                value={dataset}
                onChange={(e) => setDataset(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 p-2 text-sm"
              />
            </div>
          </div>

          <div className="mt-4 grid gap-4 text-xs md:grid-cols-2">
            <div className="rounded-lg bg-slate-50 p-3">
              <div className="font-semibold text-slate-800">Metrics</div>
              <ul className="mt-1 list-disc pl-4 text-slate-700">
                {activeExp.metrics.map((m) => (
                  <li key={m}>{m}</li>
                ))}
              </ul>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <div className="font-semibold text-slate-800">Variables</div>
              <p className="mt-1 text-slate-700">
                <strong>IV:</strong> {activeExp.independent_variables.join(", ")}
              </p>
              <p className="mt-1 text-slate-700">
                <strong>DV:</strong> {activeExp.dependent_variables.join(", ")}
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3 md:col-span-2">
              <div className="font-semibold text-slate-800">Procedure</div>
              <ol className="mt-1 list-decimal space-y-1 pl-4 text-slate-700">
                {activeExp.procedure.map((step) => (
                  <li key={step}>{step}</li>
                ))}
              </ol>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
