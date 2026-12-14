import { Check, CirclePause } from "lucide-react";
import { cn } from "cn";
import type { WorkflowStatus } from "@/types";

interface Props {
  workflow: WorkflowStatus | null;
}

const STAGES: readonly { key: string; label: string; gate?: boolean }[] = [
  { key: "plan", label: "Plan" },
  { key: "approve_plan", label: "Gate 1", gate: true },
  { key: "discover", label: "Discover" },
  { key: "approve_papers", label: "Gate 2", gate: true },
  { key: "analyze", label: "Verify Quotes" },
  { key: "relate", label: "Relate" },
  { key: "gaps", label: "Gaps" },
  { key: "approve_gap", label: "Gate 3", gate: true },
  { key: "experiment", label: "Experiment" },
  { key: "report", label: "Report" },
];

const STEP_ALIASES: Record<string, string> = {
  created: "plan",
  planning: "approve_plan",
  papers_discovered: "approve_papers",
  papers_ingested: "analyze",
  claims_extracted: "relate",
  relations_synthesized: "gaps",
  gaps_identified: "approve_gap",
  experiment_planned: "report",
  completed: "completed",
};

export function PipelineStepper({ workflow }: Props) {
  if (!workflow) {
    return null;
  }

  const normalized =
    STEP_ALIASES[workflow.current_step] ??
    STEP_ALIASES[workflow.status] ??
    workflow.current_step;

  const isCompleted =
    workflow.status === "completed" || normalized === "completed";
  const activeIdx = isCompleted
    ? STAGES.length
    : Math.max(
        0,
        STAGES.findIndex((s) => s.key === normalized),
      );

  return (
    <div className="flex items-center gap-1 overflow-x-auto pb-1">
      {STAGES.map((stage, idx) => {
        const done = idx < activeIdx;
        const active = idx === activeIdx && !isCompleted;
        const pausedHere = active && workflow.paused && Boolean(stage.gate);

        return (
          <div key={stage.key} className="flex shrink-0 items-center gap-1">
            <div
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors",
                done &&
                  "border-border bg-muted/60 text-foreground",
                pausedHere &&
                  "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300",
                active &&
                  !pausedHere &&
                  "border-foreground bg-foreground text-background",
                !done &&
                  !active &&
                  "border-transparent bg-transparent text-muted-foreground",
              )}
            >
              {done ? (
                <Check className="size-3 text-emerald-600 dark:text-emerald-400" />
              ) : pausedHere ? (
                <CirclePause className="size-3" />
              ) : (
                <span
                  className={cn(
                    "size-1.5 rounded-full",
                    active ? "bg-background" : "bg-muted-foreground/40",
                  )}
                />
              )}
              <span>{stage.label}</span>
            </div>
            {idx < STAGES.length - 1 && (
              <div className="h-px w-2 bg-border shrink-0" />
            )}
          </div>
        );
      })}
    </div>
  );
}
