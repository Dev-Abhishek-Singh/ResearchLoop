import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  FileText,
  FlaskConical,
  GitBranch,
  Loader2,
  Moon,
  Plus,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Sun,
} from "lucide-react";
import { cn } from "cn";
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
} from "@/api";
import { ClaimGraph } from "@/components/ClaimGraph";
import { GapsAndExperimentPanel } from "@/components/GapsAndExperimentPanel";
import { MarkdownReportCard } from "@/components/MarkdownReport";
import { PipelineStepper } from "@/components/PipelineStepper";
import { WorkflowGatePanel } from "@/components/WorkflowGatePanel";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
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
} from "@/types";

type TabId = "claims" | "graph" | "gaps" | "reports";

const EXAMPLE_TOPICS = [
  "graph neural networks for encrypted network intrusion detection",
  "federated graph learning for IoT botnet detection",
  "adversarial structural robustness in GNN intrusion detectors",
];

export function App() {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<number | null>(null);
  const [workflow, setWorkflow] = useState<WorkflowStatus | null>(null);
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const [verifiedClaims, setVerifiedClaims] = useState<ClaimSummary[]>([]);
  const [allClaims, setAllClaims] = useState<ClaimSummary[]>([]);
  const [relations, setRelations] = useState<RelationDetail[]>([]);
  const [gapData, setGapData] = useState<GapAnalysisResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentPlanDetail[]>([]);
  const [reports, setReports] = useState<ReportSummary[]>([]);

  const [newDialogOpen, setNewDialogOpen] = useState(false);
  const [newQuestion, setNewQuestion] = useState("");
  const [targetPapers, setTargetPapers] = useState(15);
  const [activeTab, setActiveTab] = useState<TabId>("claims");
  const [selectedPaperFilter, setSelectedPaperFilter] = useState<number | null>(
    null,
  );
  const [claimSearch, setClaimSearch] = useState("");
  const [claimTypeFilter, setClaimTypeFilter] = useState<string>("all");
  const [showDroppedClaims, setShowDroppedClaims] = useState(false);

  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    if (typeof window === "undefined") {
      return false;
    }
    return localStorage.getItem("researchloop-theme") === "dark";
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
    localStorage.setItem("researchloop-theme", darkMode ? "dark" : "light");
  }, [darkMode]);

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
    setAllClaims(allRows);
    setRelations(relRows);
    setGapData(gapsResp);
    setExperiments(expRows);
    setReports(repRows);
    setSelectedPaperFilter(null);
    setShowDroppedClaims(false);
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
      setNewDialogOpen(false);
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

  const droppedClaims = useMemo(
    () => allClaims.filter((c) => !c.verified),
    [allClaims],
  );

  const displayedClaims = useMemo(() => {
    const base = showDroppedClaims ? droppedClaims : verifiedClaims;
    const q = claimSearch.trim().toLowerCase();
    return base.filter((claim) => {
      if (selectedPaperFilter !== null && claim.paper_id !== selectedPaperFilter) {
        return false;
      }
      if (claimTypeFilter !== "all" && claim.claim_type !== claimTypeFilter) {
        return false;
      }
      if (
        q &&
        !claim.claim_text.toLowerCase().includes(q) &&
        !claim.quote.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [
    showDroppedClaims,
    droppedClaims,
    verifiedClaims,
    selectedPaperFilter,
    claimTypeFilter,
    claimSearch,
  ]);

  const activeSession = sessions.find((s) => s.id === activeSessionId) ?? null;

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="sticky top-0 z-30 border-b border-border bg-background/90 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex size-7 items-center justify-center rounded-md bg-foreground text-xs font-bold tracking-tight text-background">
              RL
            </div>
            <div className="flex items-baseline gap-2.5">
              <span className="text-sm font-semibold tracking-tight">
                ResearchLoop
              </span>
              <span className="hidden text-xs text-muted-foreground sm:inline">
                The LLM proposes · Code & researchers verify
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="lg:hidden">
              <Select
                value={activeSessionId !== null ? String(activeSessionId) : ""}
                onValueChange={(val) => void handleSelectSession(Number(val))}
              >
                <SelectTrigger size="sm" className="w-[180px]">
                  <SelectValue placeholder="Select session" />
                </SelectTrigger>
                <SelectContent>
                  {sessions.map((s) => (
                    <SelectItem key={s.id} value={String(s.id)}>
                      #{s.id} · {s.question.slice(0, 32)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            {activeSessionId !== null && (
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => void loadSessionData(activeSessionId)}
              >
                <RefreshCw className="size-3.5" />
                <span className="hidden sm:inline">Refresh</span>
              </Button>
            )}

            <Dialog open={newDialogOpen} onOpenChange={setNewDialogOpen}>
              <DialogTrigger asChild>
                <Button size="sm">
                  <Plus className="size-3.5" />
                  New Workflow
                </Button>
              </DialogTrigger>
              <DialogContent className="sm:max-w-lg">
                <form onSubmit={(e) => void handleStartWorkflow(e)}>
                  <DialogHeader>
                    <DialogTitle>Start Checkpointed Research Run</DialogTitle>
                    <DialogDescription>
                      Launches a PostgreSQL-checkpointed LangGraph run that
                      pauses for your approval at Gate 1 before searching.
                    </DialogDescription>
                  </DialogHeader>

                  <div className="space-y-4 py-4">
                    <div className="space-y-1.5">
                      <Label htmlFor="new-question">Research question</Label>
                      <Input
                        id="new-question"
                        placeholder="e.g., graph neural networks for encrypted intrusion detection"
                        value={newQuestion}
                        onChange={(e) => setNewQuestion(e.target.value)}
                      />
                    </div>

                    <div className="space-y-1.5">
                      <Label className="text-xs text-muted-foreground">
                        Quick domain examples
                      </Label>
                      <div className="flex flex-wrap gap-1.5">
                        {EXAMPLE_TOPICS.map((topic) => (
                          <button
                            key={topic}
                            type="button"
                            onClick={() => setNewQuestion(topic)}
                            className="rounded-md border border-border bg-muted/50 px-2 py-1 text-left text-[11px] text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                          >
                            {topic}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="w-36 space-y-1.5">
                      <Label htmlFor="new-target-papers">Target papers</Label>
                      <Input
                        id="new-target-papers"
                        type="number"
                        min={1}
                        max={30}
                        value={targetPapers}
                        onChange={(e) =>
                          setTargetPapers(Number(e.target.value) || 15)
                        }
                        className="tabular-nums"
                      />
                    </div>
                  </div>

                  <DialogFooter>
                    <Button
                      type="submit"
                      disabled={busy || !newQuestion.trim()}
                    >
                      {busy && <Loader2 className="animate-spin" />}
                      Start Workflow
                    </Button>
                  </DialogFooter>
                </form>
              </DialogContent>
            </Dialog>

            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              aria-label="Toggle theme"
              onClick={() => setDarkMode((prev) => !prev)}
            >
              {darkMode ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </Button>
          </div>
        </div>
      </header>

      <div className="mx-auto grid max-w-[1440px] gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[264px_minmax(0,1fr)]">
        <aside className="hidden lg:block">
          <div className="sticky top-20 space-y-3">
            <div className="flex items-center justify-between px-1">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Sessions ({sessions.length})
              </h2>
            </div>

            <ScrollArea className="h-[calc(100vh-8rem)] pr-2">
              <div className="space-y-1.5">
                {sessions.length === 0 ? (
                  <div className="rounded-lg border border-dashed border-border p-4 text-center text-xs text-muted-foreground">
                    No sessions yet. Start one with New Workflow.
                  </div>
                ) : (
                  sessions.map((session) => {
                    const active = session.id === activeSessionId;
                    return (
                      <button
                        key={session.id}
                        type="button"
                        onClick={() => void handleSelectSession(session.id)}
                        className={cn(
                          "w-full rounded-lg border px-3 py-2.5 text-left transition-colors",
                          active
                            ? "border-foreground/30 bg-card shadow-xs"
                            : "border-transparent bg-transparent hover:border-border hover:bg-card/60",
                        )}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono text-[11px] font-semibold text-muted-foreground">
                            Session #{session.id}
                          </span>
                          <Badge
                            variant={
                              session.status === "completed"
                                ? "secondary"
                                : "outline"
                            }
                            className="h-4 px-1.5 text-[10px]"
                          >
                            {session.status}
                          </Badge>
                        </div>
                        <p className="mt-1 line-clamp-2 text-xs font-medium leading-snug text-foreground">
                          {session.question}
                        </p>
                      </button>
                    );
                  })
                )}
              </div>
            </ScrollArea>
          </div>
        </aside>

        <main className="min-w-0 space-y-5">
          {errorMsg && (
            <Alert variant="destructive">
              <AlertCircle />
              <AlertTitle>Request failed</AlertTitle>
              <AlertDescription>{errorMsg}</AlertDescription>
            </Alert>
          )}

          {(workflow || activeSession) && (
            <Card className="bg-card shadow-xs">
              <CardHeader className="space-y-3 pb-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                      <span className="font-mono">
                        Session #{workflow?.session_id ?? activeSession?.id}
                      </span>
                      <span>·</span>
                      <span>
                        Step:{" "}
                        <strong className="font-medium text-foreground">
                          {workflow?.current_step ?? activeSession?.status}
                        </strong>
                      </span>
                    </div>
                    <h1 className="text-lg font-semibold tracking-tight text-foreground sm:text-xl">
                      {workflow?.question ?? activeSession?.question}
                    </h1>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <Badge variant="outline" className="tabular-nums">
                      {papers.length} papers
                    </Badge>
                    <Badge
                      variant="outline"
                      className="border-emerald-500/35 bg-emerald-500/10 text-emerald-700 tabular-nums dark:text-emerald-300"
                    >
                      {verifiedClaims.length} verified · {droppedClaims.length}{" "}
                      dropped
                    </Badge>
                    <Badge variant="outline" className="tabular-nums">
                      {relations.length} relations
                    </Badge>
                    <Badge variant="outline" className="tabular-nums">
                      {gapData?.gaps.length ?? 0} gaps
                    </Badge>
                  </div>
                </div>

                <Separator />
                <PipelineStepper workflow={workflow} />
              </CardHeader>
            </Card>
          )}

          {workflow && (
            <WorkflowGatePanel
              workflow={workflow}
              busy={busy}
              onResume={handleResumeGate}
            />
          )}

          <Tabs
            value={activeTab}
            onValueChange={(val) => setActiveTab(val as TabId)}
            className="space-y-4"
          >
            <TabsList variant="line" className="w-full justify-start border-b border-border pb-1">
              <TabsTrigger value="claims" className="gap-1.5">
                <ShieldCheck className="size-3.5" />
                Papers & Claims
              </TabsTrigger>
              <TabsTrigger value="graph" className="gap-1.5">
                <GitBranch className="size-3.5" />
                Evidence Graph
                <span className="font-mono text-[11px] text-muted-foreground">
                  ({relations.length})
                </span>
              </TabsTrigger>
              <TabsTrigger value="gaps" className="gap-1.5">
                <FlaskConical className="size-3.5" />
                Gaps & Experiment
              </TabsTrigger>
              <TabsTrigger value="reports" className="gap-1.5">
                <FileText className="size-3.5" />
                Reports
                <span className="font-mono text-[11px] text-muted-foreground">
                  ({reports.length})
                </span>
              </TabsTrigger>
            </TabsList>

            <TabsContent value="claims" className="mt-0">
              <div className="grid gap-5 xl:grid-cols-12">
                <Card className="pb-0 xl:col-span-4">
                  <CardHeader className="border-b border-border/70">
                    <div className="flex items-center justify-between gap-2">
                      <CardTitle className="flex items-center gap-2 text-sm">
                        <BookOpen className="size-4 text-muted-foreground" />
                        Session Papers ({papers.length})
                      </CardTitle>
                      {selectedPaperFilter !== null && (
                        <Button
                          type="button"
                          variant="ghost"
                          size="xs"
                          onClick={() => setSelectedPaperFilter(null)}
                        >
                          Show all
                        </Button>
                      )}
                    </div>
                    <CardDescription className="text-xs">
                      Click a paper to filter its extracted claims.
                    </CardDescription>
                  </CardHeader>

                  <CardContent className="-mt-(--card-spacing) p-0">
                    <ScrollArea className="h-[600px]">
                      <div className="divide-y divide-border/70">
                        {papers.length === 0 ? (
                          <div className="p-6 text-center text-xs text-muted-foreground">
                            No papers stored for this session yet.
                          </div>
                        ) : (
                          papers.map((paper) => {
                            const selected = selectedPaperFilter === paper.id;
                            return (
                              <button
                                key={paper.id}
                                type="button"
                                onClick={() =>
                                  setSelectedPaperFilter(
                                    selected ? null : paper.id,
                                  )
                                }
                                className={cn(
                                  "w-full px-4 py-3 text-left transition-colors hover:bg-muted/40",
                                  selected && "bg-muted/65",
                                )}
                              >
                                <div className="flex items-start justify-between gap-2">
                                  <span className="font-mono text-[11px] font-semibold text-muted-foreground">
                                    Paper #{paper.id}
                                  </span>
                                  <Badge
                                    variant={
                                      paper.extraction_status === "extracted"
                                        ? "secondary"
                                        : "outline"
                                    }
                                    className="h-4 px-1.5 text-[10px]"
                                  >
                                    {paper.extraction_status}
                                  </Badge>
                                </div>
                                <div className="mt-1 text-xs font-medium leading-snug text-foreground">
                                  {paper.title}
                                </div>
                                <div className="mt-1.5 flex flex-wrap gap-2 text-[11px] text-muted-foreground">
                                  <span className="tabular-nums">
                                    {paper.year ?? "n.d."}
                                  </span>
                                  <span>·</span>
                                  <span>{paper.source}</span>
                                  {paper.page_count > 0 && (
                                    <>
                                      <span>·</span>
                                      <span className="tabular-nums">
                                        {paper.page_count} pp
                                      </span>
                                    </>
                                  )}
                                </div>
                              </button>
                            );
                          })
                        )}
                      </div>
                    </ScrollArea>
                  </CardContent>
                </Card>

                <Card className="pb-0 xl:col-span-8">
                  <CardHeader className="space-y-3 border-b border-border/70">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <CardTitle className="text-sm">
                          {showDroppedClaims
                            ? `Rejected Unverified Claims (${droppedClaims.length})`
                            : `Quote-Verified Claims (${verifiedClaims.length})`}
                        </CardTitle>
                        <CardDescription className="text-xs">
                          {showDroppedClaims
                            ? "Excluded from synthesis because normalized verbatim quotes failed PDF page verification."
                            : "Every claim carries an exact verbatim quote verified deterministically against its cited PDF page."}
                        </CardDescription>
                      </div>

                      <div className="flex items-center gap-1.5">
                        <Button
                          type="button"
                          size="xs"
                          variant={!showDroppedClaims ? "default" : "outline"}
                          onClick={() => setShowDroppedClaims(false)}
                        >
                          <ShieldCheck />
                          Verified ({verifiedClaims.length})
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant={showDroppedClaims ? "destructive" : "outline"}
                          onClick={() => setShowDroppedClaims(true)}
                        >
                          <ShieldAlert />
                          Dropped ({droppedClaims.length})
                        </Button>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <div className="relative min-w-[200px] flex-1">
                        <Search className="pointer-events-none absolute top-2 left-2.5 size-3.5 text-muted-foreground" />
                        <Input
                          value={claimSearch}
                          onChange={(e) => setClaimSearch(e.target.value)}
                          placeholder="Search claim text or verbatim quotes..."
                          className="h-8 pl-8 text-xs"
                        />
                      </div>
                      <div className="flex flex-wrap gap-1">
                        {(
                          ["all", "finding", "method", "dataset", "limitation"] as const
                        ).map((t) => (
                          <Button
                            key={t}
                            type="button"
                            size="xs"
                            variant={claimTypeFilter === t ? "secondary" : "ghost"}
                            onClick={() => setClaimTypeFilter(t)}
                            className="capitalize"
                          >
                            {t}
                          </Button>
                        ))}
                      </div>
                    </div>
                  </CardHeader>

                  <CardContent className="-mt-(--card-spacing) p-0">
                    <ScrollArea className="h-[550px]">
                      <div className="divide-y divide-border/70">
                        {displayedClaims.length === 0 ? (
                          <div className="p-10 text-center text-xs text-muted-foreground">
                            No claims match the active filters.
                          </div>
                        ) : (
                          displayedClaims.map((claim) => (
                            <div key={claim.id} className="space-y-2 px-4 py-3.5">
                              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                                <div className="flex items-center gap-2 font-mono text-[11px] text-muted-foreground">
                                  <span className="font-semibold text-foreground">
                                    Paper #{claim.paper_id}
                                  </span>
                                  <span>·</span>
                                  <span>p.{claim.page_number}</span>
                                </div>
                                <div className="flex items-center gap-1.5">
                                  <Badge
                                    variant="secondary"
                                    className="text-[10px] capitalize"
                                  >
                                    {claim.claim_type}
                                  </Badge>
                                  {claim.verified ? (
                                    <Badge
                                      variant="outline"
                                      className="border-emerald-500/35 bg-emerald-500/10 text-[10px] text-emerald-700 dark:text-emerald-300"
                                    >
                                      verified quote
                                    </Badge>
                                  ) : (
                                    <Badge
                                      variant="destructive"
                                      className="text-[10px]"
                                    >
                                      {claim.verification_reason ?? "unverified"}
                                    </Badge>
                                  )}
                                </div>
                              </div>

                              <p className="text-sm font-medium leading-snug text-foreground">
                                {claim.claim_text}
                              </p>
                              <blockquote
                                className={cn(
                                  "border-l-2 pl-3 text-xs italic leading-relaxed text-muted-foreground",
                                  claim.verified
                                    ? "border-emerald-500/50"
                                    : "border-rose-500/50",
                                )}
                              >
                                “{claim.quote}”
                              </blockquote>
                            </div>
                          ))
                        )}
                      </div>
                    </ScrollArea>
                  </CardContent>
                </Card>
              </div>
            </TabsContent>

            <TabsContent value="graph" className="mt-0">
              <ClaimGraph
                relations={relations}
                onUpdateRelation={handleUpdateRelation}
              />
            </TabsContent>

            <TabsContent value="gaps" className="mt-0">
              <GapsAndExperimentPanel
                gapData={gapData}
                experiments={experiments}
                onUpdateGap={handleUpdateGap}
                onUpdateExperiment={handleUpdateExperiment}
              />
            </TabsContent>

            <TabsContent value="reports" className="mt-0 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap gap-2">
                  <Button
                    type="button"
                    size="sm"
                    disabled={busy || activeSessionId === null}
                    onClick={() => void handleGenerateReport("full")}
                  >
                    {busy ? <Loader2 className="animate-spin" /> : <Sparkles />}
                    Generate Full Cited Report
                  </Button>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    disabled={busy || activeSessionId === null}
                    onClick={() => void handleGenerateReport("baseline")}
                  >
                    Run Baseline RAG Report
                  </Button>
                </div>
                <span className="text-xs text-muted-foreground">
                  References are rendered solely from PostgreSQL records.
                </span>
              </div>

              {reports.length === 0 ? (
                <Card className="border-dashed">
                  <CardContent className="flex flex-col items-center justify-center py-12 text-center">
                    <FileText className="mb-2 size-6 text-muted-foreground" />
                    <p className="text-sm font-medium text-foreground">
                      No reports generated yet
                    </p>
                    <p className="mt-1 text-xs text-muted-foreground">
                      Run a full cited synthesis or plain RAG baseline report
                      above.
                    </p>
                  </CardContent>
                </Card>
              ) : (
                <div
                  className={cn(
                    "grid gap-4",
                    reports.length > 1 ? "xl:grid-cols-2" : "grid-cols-1",
                  )}
                >
                  {reports.map((report) => (
                    <MarkdownReportCard key={report.id} report={report} />
                  ))}
                </div>
              )}
            </TabsContent>
          </Tabs>
        </main>
      </div>
    </div>
  );
}

export default App;
