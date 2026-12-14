import { useEffect, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronUp,
  FlaskConical,
  Loader2,
  Save,
  SearchCheck,
  X,
} from "lucide-react";
import { cn } from "cn";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Separator } from "@/components/ui/separator";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Textarea } from "@/components/ui/textarea";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import type {
  ExperimentPlanDetail,
  GapAnalysisResponse,
  GapDetail,
} from "@/types";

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

const GAP_BADGE_MAP: Record<string, string> = {
  candidate:
    "border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  approved:
    "border-emerald-500/45 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300",
  weakened_by_counter_search:
    "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  rejected:
    "border-rose-500/35 bg-rose-500/10 text-rose-700 dark:text-rose-300",
};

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
  const [expandedHitsGapId, setExpandedHitsGapId] = useState<number | null>(
    null,
  );

  useEffect(() => {
    if (activeExp) {
      setHypothesis(activeExp.hypothesis);
      setBaseline(activeExp.baseline);
      setDataset(activeExp.dataset);
    }
  }, [activeExp]);

  if (!gapData || gapData.gaps.length === 0) {
    return (
      <Card className="border-dashed">
        <CardContent className="flex flex-col items-center justify-center py-12 text-center">
          <FlaskConical className="mb-2 size-6 text-muted-foreground" />
          <p className="text-sm font-medium text-foreground">
            No gap matrix or candidate gaps yet
          </p>
          <p className="mt-1 text-xs text-muted-foreground">
            Complete claim relation synthesis to compute the coverage matrix and
            run OpenAlex counter-searches.
          </p>
        </CardContent>
      </Card>
    );
  }

  const { matrix, gaps } = gapData;
  const cellLookup = new Map(
    matrix.cells.map((c) => [`${c.method_name}:::${c.dataset_name}`, c]),
  );

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader className="border-b border-border/70">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <CardTitle className="text-base">
                Method × Dataset Coverage Matrix
              </CardTitle>
              <CardDescription className="text-xs">
                Built from quote-verified corpus evidence ({gapData.corpus_size}{" "}
                extracted papers). Empty cells are candidates, never proofs of
                universal novelty.
              </CardDescription>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {gapData.queries_used.slice(0, 4).map((q) => (
                <Badge key={q} variant="outline" className="font-mono text-[10px]">
                  {q}
                </Badge>
              ))}
            </div>
          </div>
        </CardHeader>

        <CardContent>
          <div className="overflow-x-auto rounded-lg border border-border">
            <Table>
              <TableHeader>
                <TableRow className="bg-muted/40">
                  <TableHead className="w-[180px] font-semibold text-foreground">
                    Method \ Dataset
                  </TableHead>
                  {matrix.datasets.map((datasetName) => (
                    <TableHead
                      key={datasetName}
                      className="min-w-[140px] font-semibold text-foreground"
                    >
                      {datasetName}
                    </TableHead>
                  ))}
                </TableRow>
              </TableHeader>
              <TableBody>
                {matrix.methods.map((methodName) => (
                  <TableRow key={methodName}>
                    <TableCell className="font-medium text-foreground">
                      {methodName}
                    </TableCell>
                    {matrix.datasets.map((datasetName) => {
                      const cell = cellLookup.get(
                        `${methodName}:::${datasetName}`,
                      );
                      const covered = cell?.covered ?? false;

                      if (!covered) {
                        return (
                          <TableCell key={datasetName} className="align-top">
                            <div className="rounded-md border border-dashed border-border bg-muted/20 px-2.5 py-2 text-[11px] text-muted-foreground">
                              Not found in corpus
                            </div>
                          </TableCell>
                        );
                      }

                      return (
                        <TableCell key={datasetName} className="align-top">
                          <Tooltip>
                            <TooltipTrigger asChild>
                              <div className="cursor-default rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-2 text-xs">
                                <div className="font-semibold tabular-nums text-emerald-700 dark:text-emerald-300">
                                  {cell?.paper_ids.length ?? 0}{" "}
                                  {(cell?.paper_ids.length ?? 0) === 1
                                    ? "paper"
                                    : "papers"}
                                </div>
                                <div className="mt-0.5 line-clamp-2 text-[11px] text-muted-foreground">
                                  {cell?.summary}
                                </div>
                              </div>
                            </TooltipTrigger>
                            <TooltipContent className="max-w-xs text-xs">
                              <p className="font-medium">
                                Papers: {cell?.paper_ids.join(", ")}
                              </p>
                              {cell?.summary && (
                                <p className="mt-1 opacity-90">{cell.summary}</p>
                              )}
                            </TooltipContent>
                          </Tooltip>
                        </TableCell>
                      );
                    })}
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </CardContent>
      </Card>

      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-foreground">
            Candidate Gaps & External Counter-Search ({gaps.length})
          </h3>
          <span className="text-xs text-muted-foreground">
            Queried against all OpenAlex works (including paywalled works)
          </span>
        </div>

        <div className="grid gap-3">
          {gaps.map((gap: GapDetail) => {
            const hitsOpen = expandedHitsGapId === gap.id;
            const cs = gap.counter_search_result;
            return (
              <Card key={gap.id}>
                <CardContent className="space-y-3">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 flex-1 space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-foreground">
                          {gap.title}
                        </span>
                        <Badge
                          variant="outline"
                          className={cn(
                            "text-[10px]",
                            GAP_BADGE_MAP[gap.status] ?? "",
                          )}
                        >
                          {gap.status}
                        </Badge>
                        <Badge
                          variant="secondary"
                          className="font-mono text-[10px]"
                        >
                          {gap.method_name} × {gap.dataset_name}
                        </Badge>
                      </div>

                      <p className="text-sm leading-relaxed text-foreground/90">
                        {gap.description}
                      </p>

                      <p className="text-xs leading-relaxed text-muted-foreground">
                        <span className="font-medium text-foreground">
                          Why proposed:
                        </span>{" "}
                        {gap.why_proposed}
                      </p>
                    </div>

                    <div className="flex shrink-0 items-center gap-1.5">
                      <Button
                        type="button"
                        size="xs"
                        variant="outline"
                        className="border-emerald-500/40 text-emerald-700 hover:bg-emerald-500/10 dark:text-emerald-300"
                        onClick={() =>
                          void onUpdateGap(gap.id, { status: "approved" })
                        }
                      >
                        <Check />
                        Approve
                      </Button>
                      <Button
                        type="button"
                        size="xs"
                        variant="destructive"
                        onClick={() =>
                          void onUpdateGap(gap.id, { status: "rejected" })
                        }
                      >
                        <X />
                        Reject
                      </Button>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/70 bg-muted/30 px-3 py-2 text-xs">
                    <div className="flex flex-wrap items-center gap-2">
                      <SearchCheck className="size-3.5 text-muted-foreground" />
                      <span className="text-muted-foreground">
                        Counter-search:
                      </span>
                      <code className="rounded bg-background px-1.5 py-0.5 font-mono text-[11px] text-foreground">
                        {gap.counter_search_query}
                      </code>
                      <span className="tabular-nums text-muted-foreground">
                        → {cs.matched_hits_count} matched / {cs.hits_count} hits
                      </span>
                    </div>

                    {cs.top_hits.length > 0 && (
                      <Button
                        type="button"
                        variant="ghost"
                        size="xs"
                        onClick={() =>
                          setExpandedHitsGapId(hitsOpen ? null : gap.id)
                        }
                      >
                        {hitsOpen ? "Hide Hits" : "Inspect Hits"}
                        {hitsOpen ? <ChevronUp /> : <ChevronDown />}
                      </Button>
                    )}
                  </div>

                  {hitsOpen && cs.top_hits.length > 0 && (
                    <div className="space-y-1.5 rounded-md border border-border/70 p-2.5 text-xs">
                      {cs.top_hits.map((hit, idx) => (
                        <div
                          key={`${hit.title}-${idx}`}
                          className="flex flex-wrap items-center justify-between gap-2 rounded px-2 py-1.5 odd:bg-muted/30"
                        >
                          <div className="min-w-0 flex-1">
                            <span className="font-medium text-foreground">
                              {hit.title}
                            </span>{" "}
                            <span className="text-muted-foreground">
                              ({hit.year ?? "n.d."}
                              {hit.doi ? ` · ${hit.doi}` : ""})
                            </span>
                          </div>
                          {hit.matches_method_and_dataset && (
                            <Badge
                              variant="outline"
                              className="border-amber-500/40 bg-amber-500/10 text-[10px] text-amber-700 dark:text-amber-300"
                            >
                              matches cell
                            </Badge>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </CardContent>
              </Card>
            );
          })}
        </div>
      </div>

      {activeExp && (
        <Card>
          <CardHeader className="border-b border-border/70">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <CardTitle className="text-base">
                    Validation Experiment Plan #{activeExp.id}
                  </CardTitle>
                  <Badge variant="secondary" className="text-[11px]">
                    {activeExp.status}
                  </Badge>
                </div>
                <CardDescription className="text-xs">
                  Targeting Gap #{activeExp.gap_id} · Generated with{" "}
                  <code>{activeExp.model}</code>
                </CardDescription>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <Button
                  type="button"
                  size="sm"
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
                >
                  {saving ? <Loader2 className="animate-spin" /> : <Save />}
                  Save Edits
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={saving}
                  className="border-emerald-500/40 text-emerald-700 hover:bg-emerald-500/10 dark:text-emerald-300"
                  onClick={() =>
                    void onUpdateExperiment(activeExp.id, {
                      status: "approved",
                    })
                  }
                >
                  <Check />
                  Approve
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="destructive"
                  disabled={saving}
                  onClick={() =>
                    void onUpdateExperiment(activeExp.id, {
                      status: "rejected",
                    })
                  }
                >
                  <X />
                  Reject
                </Button>
              </div>
            </div>
          </CardHeader>

          <CardContent className="space-y-5">
            <div className="grid gap-4 md:grid-cols-2">
              <div className="space-y-1.5 md:col-span-2">
                <Label htmlFor="exp-hypothesis" className="text-xs">
                  Hypothesis
                </Label>
                <Textarea
                  id="exp-hypothesis"
                  rows={2}
                  value={hypothesis}
                  onChange={(e) => setHypothesis(e.target.value)}
                  className="text-sm leading-relaxed"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="exp-baseline" className="text-xs">
                  Baseline
                </Label>
                <Input
                  id="exp-baseline"
                  value={baseline}
                  onChange={(e) => setBaseline(e.target.value)}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="exp-dataset" className="text-xs">
                  Dataset
                </Label>
                <Input
                  id="exp-dataset"
                  value={dataset}
                  onChange={(e) => setDataset(e.target.value)}
                />
              </div>
            </div>

            <Separator />

            <div className="grid gap-4 text-xs md:grid-cols-3">
              <div className="space-y-2 rounded-lg border border-border/70 bg-muted/25 p-3">
                <div className="font-semibold text-foreground">Metrics</div>
                <div className="flex flex-wrap gap-1.5">
                  {activeExp.metrics.map((m) => (
                    <Badge key={m} variant="secondary" className="text-[11px]">
                      {m}
                    </Badge>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5 rounded-lg border border-border/70 bg-muted/25 p-3 md:col-span-2">
                <div className="font-semibold text-foreground">
                  Experimental Variables
                </div>
                <p className="text-muted-foreground">
                  <strong className="text-foreground">Independent:</strong>{" "}
                  {activeExp.independent_variables.join(", ")}
                </p>
                <p className="text-muted-foreground">
                  <strong className="text-foreground">Dependent:</strong>{" "}
                  {activeExp.dependent_variables.join(", ")}
                </p>
                {activeExp.control_variables.length > 0 && (
                  <p className="text-muted-foreground">
                    <strong className="text-foreground">Controlled:</strong>{" "}
                    {activeExp.control_variables.join(", ")}
                  </p>
                )}
              </div>
            </div>

            <div className="space-y-2 rounded-lg border border-border/70 bg-muted/25 p-3.5 text-xs">
              <div className="font-semibold text-foreground">
                Evaluation Protocol
              </div>
              <ol className="list-decimal space-y-1.5 pl-4 text-muted-foreground">
                {activeExp.procedure.map((step) => (
                  <li key={step} className="leading-relaxed">
                    {step}
                  </li>
                ))}
              </ol>
              {activeExp.expected_outcome && (
                <p className="pt-2 text-muted-foreground">
                  <strong className="text-foreground">Expected outcome:</strong>{" "}
                  {activeExp.expected_outcome}
                </p>
              )}
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
