import { useEffect, useMemo, useState } from "react";
import { CheckCircle2, FileCheck2, Loader2, Search, ShieldAlert } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Textarea } from "@/components/ui/textarea";
import type { WorkflowStatus } from "@/types";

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
  const [paperFilter, setPaperFilter] = useState("");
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
      setPaperFilter("");
    } else if (workflow.pending_gate === "approve_gap") {
      const gaps = (payload.gaps ?? []) as CandidateGapOption[];
      const preferred = gaps.find((g) => g.status === "candidate") ?? gaps[0];
      setSelectedGapId(preferred ? preferred.id : null);
    }
  }, [workflow.pending_gate, workflow.interrupt_payload]);

  const rawPapers = (payload.papers ?? []) as CandidatePaperOption[];
  const filteredPapers = useMemo(() => {
    const q = paperFilter.trim().toLowerCase();
    if (!q) {
      return rawPapers;
    }
    return rawPapers.filter(
      (p) =>
        p.title.toLowerCase().includes(q) ||
        p.source.toLowerCase().includes(q) ||
        String(p.year ?? "").includes(q),
    );
  }, [rawPapers, paperFilter]);

  if (!workflow.paused || !workflow.pending_gate) {
    return null;
  }

  if (workflow.pending_gate === "approve_plan") {
    const plan = (payload.plan ?? {}) as {
      refined_question?: string;
      scope_notes?: string;
    };
    return (
      <Card className="border-amber-500/40 bg-card shadow-xs">
        <CardHeader className="border-b border-border/70">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1">
              <div className="flex items-center gap-2">
                <Badge
                  variant="outline"
                  className="border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300"
                >
                  Gate 1 · Human Approval
                </Badge>
                <span className="text-xs text-muted-foreground">
                  Checkpointed thread `{workflow.thread_id}`
                </span>
              </div>
              <CardTitle className="text-base">
                Review Search Queries & Corpus Scope
              </CardTitle>
              {plan.refined_question && (
                <CardDescription className="max-w-3xl text-xs leading-relaxed">
                  {plan.refined_question}
                  {plan.scope_notes ? ` — ${plan.scope_notes}` : ""}
                </CardDescription>
              )}
            </div>

            <Button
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
            >
              {busy ? (
                <Loader2 className="animate-spin" />
              ) : (
                <CheckCircle2 />
              )}
              Approve Plan & Discover
            </Button>
          </div>
        </CardHeader>

        <CardContent className="grid gap-4 md:grid-cols-4">
          <div className="space-y-1.5 md:col-span-3">
            <Label htmlFor="gate-queries" className="text-xs">
              Academic search queries (one per line)
            </Label>
            <Textarea
              id="gate-queries"
              rows={4}
              value={queriesText}
              onChange={(e) => setQueriesText(e.target.value)}
              className="font-mono text-xs"
            />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="gate-target-papers" className="text-xs">
              Target papers
            </Label>
            <Input
              id="gate-target-papers"
              type="number"
              min={1}
              max={30}
              value={targetPapers}
              onChange={(e) => setTargetPapers(Number(e.target.value) || 15)}
              className="tabular-nums"
            />
            <p className="text-[11px] leading-snug text-muted-foreground">
              Balances free-tier Gemini claim extraction calls against corpus breadth.
            </p>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (workflow.pending_gate === "approve_papers") {
    const toggle = (id: number) => {
      setSelectedPaperIds((prev) =>
        prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
      );
    };
    const selectAllWithPdf = () => {
      setSelectedPaperIds(
        rawPapers.filter((p) => Boolean(p.pdf_url)).map((p) => p.id),
      );
    };

    return (
      <Card className="border-amber-500/40 bg-card shadow-xs">
        <CardHeader className="border-b border-border/70">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1">
              <div className="flex items-center gap-2">
                <Badge
                  variant="outline"
                  className="border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300"
                >
                  Gate 2 · Human Approval
                </Badge>
                <span className="text-xs tabular-nums text-muted-foreground">
                  {selectedPaperIds.length} of {rawPapers.length} candidates selected
                </span>
              </div>
              <CardTitle className="text-base">
                Curate Candidate Corpus Before PDF Parsing
              </CardTitle>
              <CardDescription className="text-xs">
                Inspect paper metadata and PDF availability before downloading and
                extracting verbatim claims.
              </CardDescription>
            </div>

            <Button
              disabled={busy || selectedPaperIds.length === 0}
              onClick={() => void onResume({ paper_ids: selectedPaperIds })}
            >
              {busy ? (
                <Loader2 className="animate-spin" />
              ) : (
                <CheckCircle2 />
              )}
              Analyze {selectedPaperIds.length} Selected Papers
            </Button>
          </div>
        </CardHeader>

        <CardContent className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="relative min-w-[220px] flex-1 max-w-sm">
              <Search className="pointer-events-none absolute top-2 left-2.5 size-3.5 text-muted-foreground" />
              <Input
                value={paperFilter}
                onChange={(e) => setPaperFilter(e.target.value)}
                placeholder="Filter candidate titles..."
                className="h-8 pl-8 text-xs"
              />
            </div>
            <div className="flex items-center gap-2">
              <Button
                type="button"
                variant="outline"
                size="xs"
                onClick={selectAllWithPdf}
              >
                Select All with PDF
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="xs"
                onClick={() => setSelectedPaperIds([])}
              >
                Clear
              </Button>
            </div>
          </div>

          <ScrollArea className="h-72 rounded-lg border border-border">
            <div className="divide-y divide-border/70">
              {filteredPapers.map((paper) => {
                const checked = selectedPaperIds.includes(paper.id);
                return (
                  <label
                    key={paper.id}
                    className="flex cursor-pointer items-start gap-3 px-3.5 py-2.5 transition-colors hover:bg-muted/40"
                  >
                    <Checkbox
                      checked={checked}
                      onCheckedChange={() => toggle(paper.id)}
                      className="mt-0.5"
                    />
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="text-sm font-medium leading-snug text-foreground">
                        {paper.title}
                      </div>
                      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                        <span className="font-mono text-[11px]">#{paper.id}</span>
                        <span className="tabular-nums">{paper.year ?? "n.d."}</span>
                        <Badge variant="secondary" className="h-4 px-1.5 text-[10px]">
                          {paper.source}
                        </Badge>
                        {paper.pdf_url ? (
                          <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-400">
                            <FileCheck2 className="size-3" />
                            PDF available
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-amber-700 dark:text-amber-400">
                            <ShieldAlert className="size-3" />
                            No direct PDF URL
                          </span>
                        )}
                      </div>
                    </div>
                  </label>
                );
              })}
            </div>
          </ScrollArea>
        </CardContent>
      </Card>
    );
  }

  if (workflow.pending_gate === "approve_gap") {
    const gaps = (payload.gaps ?? []) as CandidateGapOption[];
    return (
      <Card className="border-amber-500/40 bg-card shadow-xs">
        <CardHeader className="border-b border-border/70">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1">
              <Badge
                variant="outline"
                className="border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300"
              >
                Gate 3 · Human Approval
              </Badge>
              <CardTitle className="text-base">
                Select Target Gap for Experiment & Synthesis
              </CardTitle>
              <CardDescription className="text-xs">
                Gaps marked weakened returned external hits during OpenAlex
                counter-search.
              </CardDescription>
            </div>

            <Button
              disabled={busy || selectedGapId === null}
              onClick={() => void onResume({ gap_id: selectedGapId })}
            >
              {busy ? (
                <Loader2 className="animate-spin" />
              ) : (
                <CheckCircle2 />
              )}
              Approve Gap & Synthesize Report
            </Button>
          </div>
        </CardHeader>

        <CardContent>
          <RadioGroup
            value={selectedGapId !== null ? String(selectedGapId) : ""}
            onValueChange={(val) => setSelectedGapId(Number(val))}
            className="gap-2.5"
          >
            {gaps.map((gap) => (
              <label
                key={gap.id}
                htmlFor={`gate-gap-${gap.id}`}
                className="flex cursor-pointer items-start gap-3 rounded-lg border border-border p-3.5 transition-colors hover:bg-muted/40 has-data-checked:border-foreground/50 has-data-checked:bg-muted/30"
              >
                <RadioGroupItem
                  id={`gate-gap-${gap.id}`}
                  value={String(gap.id)}
                  className="mt-1"
                />
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-medium text-foreground">
                      {gap.title}
                    </span>
                    <Badge
                      variant={
                        gap.status === "weakened_by_counter_search"
                          ? "destructive"
                          : "secondary"
                      }
                      className="text-[10px]"
                    >
                      {gap.status}
                    </Badge>
                  </div>
                  <div className="font-mono text-[11px] text-muted-foreground">
                    {gap.method_name} × {gap.dataset_name}
                  </div>
                  <p className="text-xs leading-relaxed text-muted-foreground">
                    {gap.why_proposed}
                  </p>
                </div>
              </label>
            ))}
          </RadioGroup>
        </CardContent>
      </Card>
    );
  }

  return null;
}
