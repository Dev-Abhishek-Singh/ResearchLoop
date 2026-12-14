import { useMemo, useState } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Check, GitBranch, Loader2, Pencil, X } from "lucide-react";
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
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Textarea } from "@/components/ui/textarea";
import type { RelationDetail, RelationLabel } from "@/types";

interface Props {
  relations: RelationDetail[];
  onUpdateRelation: (
    relationId: number,
    update: {
      user_verdict?: string;
      label?: RelationLabel;
      reason?: string;
    },
  ) => Promise<void>;
}

interface ClaimNodeData extends Record<string, unknown> {
  paperId: number;
  pageNumber: number;
  claimType: string;
  claimText: string;
  highlighted: boolean;
}

type ClaimFlowNode = Node<ClaimNodeData, "claimNode">;

const EDGE_COLORS: Record<RelationLabel, string> = {
  supports: "#10b981",
  contradicts: "#ef4444",
  qualifies: "#f59e0b",
  insufficient: "#71717a",
};

const LABEL_BADGE_STYLES: Record<RelationLabel, string> = {
  supports:
    "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  contradicts:
    "border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300",
  qualifies:
    "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  insufficient: "border-border bg-muted text-muted-foreground",
};

function ClaimNodeView({ data }: NodeProps<ClaimFlowNode>) {
  return (
    <div
      className={cn(
        "w-[244px] rounded-lg border bg-card px-3 py-2.5 text-left text-card-foreground shadow-xs transition-colors",
        data.highlighted
          ? "border-foreground ring-2 ring-foreground/15"
          : "border-border",
      )}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!size-2 !border-background !bg-muted-foreground/60"
      />
      <div className="mb-1 flex items-center justify-between gap-2">
        <span className="font-mono text-[10px] font-medium text-muted-foreground">
          Paper #{data.paperId} · p.{data.pageNumber}
        </span>
        <span className="rounded bg-muted px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground">
          {data.claimType}
        </span>
      </div>
      <p className="line-clamp-3 text-xs font-medium leading-snug text-foreground">
        {data.claimText}
      </p>
      <Handle
        type="source"
        position={Position.Right}
        className="!size-2 !border-background !bg-muted-foreground/60"
      />
    </div>
  );
}

const NODE_TYPES = { claimNode: ClaimNodeView };

export function ClaimGraph({ relations, onUpdateRelation }: Props) {
  const [labelFilter, setLabelFilter] = useState<RelationLabel | "all">(
    "contradicts",
  );
  const [selectedRelationId, setSelectedRelationId] = useState<number | null>(
    null,
  );
  const [editReason, setEditReason] = useState("");
  const [editLabel, setEditLabel] = useState<RelationLabel>("supports");
  const [saving, setSaving] = useState(false);

  const visibleRelations = useMemo(() => {
    const filtered =
      labelFilter === "all"
        ? relations
        : relations.filter((rel) => rel.label === labelFilter);
    return filtered.slice(0, 60);
  }, [relations, labelFilter]);

  const selectedRelation = useMemo(
    () => relations.find((r) => r.id === selectedRelationId) ?? null,
    [relations, selectedRelationId],
  );

  const { nodes, edges } = useMemo(() => {
    const claimsMap = new Map<number, RelationDetail["claim_a"]>();
    for (const rel of visibleRelations) {
      claimsMap.set(rel.claim_a.id, rel.claim_a);
      claimsMap.set(rel.claim_b.id, rel.claim_b);
    }

    const byPaper = new Map<number, RelationDetail["claim_a"][]>();
    for (const claim of claimsMap.values()) {
      const bucket = byPaper.get(claim.paper_id) ?? [];
      bucket.push(claim);
      byPaper.set(claim.paper_id, bucket);
    }

    const highlightedIds = new Set<number>();
    if (selectedRelation) {
      highlightedIds.add(selectedRelation.claim_a.id);
      highlightedIds.add(selectedRelation.claim_b.id);
    }

    const graphNodes: ClaimFlowNode[] = [];
    const sortedPaperIds = [...byPaper.keys()].sort((a, b) => a - b);
    sortedPaperIds.forEach((paperId, colIdx) => {
      const paperClaims = byPaper.get(paperId) ?? [];
      paperClaims.forEach((claim, rowIdx) => {
        graphNodes.push({
          id: String(claim.id),
          type: "claimNode",
          position: { x: colIdx * 290, y: rowIdx * 138 },
          data: {
            paperId: claim.paper_id,
            pageNumber: claim.page_number,
            claimType: claim.claim_type,
            claimText: claim.claim_text,
            highlighted: highlightedIds.has(claim.id),
          },
        });
      });
    });

    const graphEdges: Edge[] = visibleRelations.map((rel) => {
      const stroke = EDGE_COLORS[rel.label] ?? "#71717a";
      const isSelected = rel.id === selectedRelationId;
      return {
        id: String(rel.id),
        source: String(rel.claim_a.id),
        target: String(rel.claim_b.id),
        label: rel.label,
        animated: rel.label === "contradicts",
        labelStyle: {
          fontSize: 10,
          fontWeight: 600,
          fill: "var(--foreground)",
        },
        labelBgStyle: {
          fill: "var(--card)",
          fillOpacity: 0.9,
          stroke: "var(--border)",
          strokeWidth: 1,
        },
        labelBgPadding: [5, 2],
        labelBgBorderRadius: 4,
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: stroke,
        },
        style: {
          stroke,
          strokeWidth: isSelected ? 3 : 1.75,
          opacity: selectedRelationId && !isSelected ? 0.45 : 1,
        },
      };
    });

    return { nodes: graphNodes, edges: graphEdges };
  }, [visibleRelations, selectedRelation, selectedRelationId]);

  const selectEdge = (relId: number) => {
    setSelectedRelationId(relId);
    const found = relations.find((r) => r.id === relId);
    if (found) {
      setEditLabel(found.label);
      setEditReason(found.reason);
    }
  };

  const counts = useMemo(() => {
    const map: Record<RelationLabel, number> = {
      supports: 0,
      contradicts: 0,
      qualifies: 0,
      insufficient: 0,
    };
    for (const rel of relations) {
      map[rel.label] = (map[rel.label] ?? 0) + 1;
    }
    return map;
  }, [relations]);

  if (relations.length === 0) {
    return (
      <Card className="border-dashed">
        <CardContent className="flex flex-col items-center justify-center py-12 text-center">
          <GitBranch className="mb-2 size-6 text-muted-foreground" />
          <p className="text-sm font-medium text-foreground">
            No cross-paper relations yet
          </p>
          <p className="mt-1 text-xs text-muted-foreground">
            Run claim extraction and synthesis to populate cross-paper edges.
          </p>
        </CardContent>
      </Card>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {(
            ["contradicts", "qualifies", "supports", "insufficient", "all"] as const
          ).map((key) => (
            <Button
              key={key}
              type="button"
              size="xs"
              variant={labelFilter === key ? "default" : "outline"}
              onClick={() => setLabelFilter(key)}
              className="capitalize tabular-nums"
            >
              {key === "all"
                ? `All (${relations.length})`
                : `${key} (${counts[key]})`}
            </Button>
          ))}
        </div>

        <span className="text-xs text-muted-foreground">
          Showing {visibleRelations.length} of {relations.length} active edges ·
          Click any edge to inspect quotes
        </span>
      </div>

      <div className="grid gap-4 lg:grid-cols-12">
        <Card className="h-[560px] overflow-hidden py-0 lg:col-span-7">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={NODE_TYPES}
            onEdgeClick={(_event, edge) => selectEdge(Number(edge.id))}
            fitView
            fitViewOptions={{ padding: 0.2 }}
          >
            <Controls position="top-right" />
            <MiniMap
              pannable
              zoomable
              className="!border !border-border !bg-card"
              nodeColor="var(--muted)"
              maskColor="rgba(0,0,0,0.06)"
            />
            <Background
              variant={BackgroundVariant.Dots}
              gap={18}
              size={1}
              color="var(--border)"
            />
          </ReactFlow>
        </Card>

        <Card className="lg:col-span-5">
          {selectedRelation ? (
            <>
              <CardHeader className="border-b border-border/70">
                <div className="flex items-center justify-between gap-2">
                  <div className="space-y-0.5">
                    <CardTitle className="text-sm font-semibold">
                      Relation #{selectedRelation.id}
                    </CardTitle>
                    <CardDescription className="font-mono text-[11px] tabular-nums">
                      Cosine similarity:{" "}
                      {(selectedRelation.similarity * 100).toFixed(1)}%
                    </CardDescription>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <Badge
                      variant="outline"
                      className={cn(
                        "capitalize",
                        LABEL_BADGE_STYLES[selectedRelation.label],
                      )}
                    >
                      {selectedRelation.label}
                    </Badge>
                    <Badge variant="secondary" className="text-[11px]">
                      {selectedRelation.user_verdict}
                    </Badge>
                  </div>
                </div>
              </CardHeader>

              <CardContent className="space-y-4 text-sm">
                {[
                  { tag: "Claim A", item: selectedRelation.claim_a },
                  { tag: "Claim B", item: selectedRelation.claim_b },
                ].map(({ tag, item }) => (
                  <div
                    key={item.id}
                    className="space-y-1.5 rounded-lg border border-border/80 bg-muted/35 p-3"
                  >
                    <div className="flex items-center justify-between text-[11px] text-muted-foreground">
                      <span className="font-semibold text-foreground">{tag}</span>
                      <span className="font-mono">
                        Paper #{item.paper_id} · p.{item.page_number}
                      </span>
                    </div>
                    <p className="text-xs font-medium leading-relaxed text-foreground">
                      {item.claim_text}
                    </p>
                    <blockquote className="border-l-2 border-foreground/25 pl-2.5 text-[11px] italic leading-relaxed text-muted-foreground">
                      “{item.quote}”
                    </blockquote>
                  </div>
                ))}

                <Separator />

                <div className="grid gap-3">
                  <div className="space-y-1.5">
                    <Label className="text-xs">Classification label</Label>
                    <Select
                      value={editLabel}
                      onValueChange={(val) =>
                        setEditLabel(val as RelationLabel)
                      }
                    >
                      <SelectTrigger className="w-full capitalize">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="supports">supports</SelectItem>
                        <SelectItem value="contradicts">contradicts</SelectItem>
                        <SelectItem value="qualifies">qualifies</SelectItem>
                        <SelectItem value="insufficient">
                          insufficient
                        </SelectItem>
                      </SelectContent>
                    </Select>
                  </div>

                  <div className="space-y-1.5">
                    <Label htmlFor="relation-reason" className="text-xs">
                      Adjudication note
                    </Label>
                    <Textarea
                      id="relation-reason"
                      rows={3}
                      value={editReason}
                      onChange={(e) => setEditReason(e.target.value)}
                      className="text-xs leading-relaxed"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap gap-2 pt-1">
                  <Button
                    type="button"
                    size="sm"
                    disabled={saving}
                    onClick={async () => {
                      setSaving(true);
                      try {
                        await onUpdateRelation(selectedRelation.id, {
                          label: editLabel,
                          reason: editReason,
                          user_verdict: "edited",
                        });
                      } finally {
                        setSaving(false);
                      }
                    }}
                  >
                    {saving ? (
                      <Loader2 className="animate-spin" />
                    ) : (
                      <Pencil />
                    )}
                    Save Edit
                  </Button>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    disabled={saving}
                    className="border-emerald-500/40 text-emerald-700 hover:bg-emerald-500/10 dark:text-emerald-300"
                    onClick={async () => {
                      setSaving(true);
                      try {
                        await onUpdateRelation(selectedRelation.id, {
                          user_verdict: "accepted",
                        });
                      } finally {
                        setSaving(false);
                      }
                    }}
                  >
                    <Check />
                    Accept
                  </Button>
                  <Button
                    type="button"
                    size="sm"
                    variant="destructive"
                    disabled={saving}
                    onClick={async () => {
                      setSaving(true);
                      try {
                        await onUpdateRelation(selectedRelation.id, {
                          user_verdict: "rejected",
                        });
                        setSelectedRelationId(null);
                      } finally {
                        setSaving(false);
                      }
                    }}
                  >
                    <X />
                    Reject
                  </Button>
                </div>
              </CardContent>
            </>
          ) : (
            <CardContent className="flex h-full flex-col items-center justify-center py-20 text-center">
              <GitBranch className="mb-2 size-5 text-muted-foreground" />
              <p className="text-sm font-medium text-foreground">
                No edge selected
              </p>
              <p className="mt-1 max-w-xs text-xs leading-relaxed text-muted-foreground">
                Click any directed relation edge in the graph to compare both
                verbatim quotes side-by-side and accept, edit, or reject the LLM
                classification.
              </p>
            </CardContent>
          )}
        </Card>
      </div>
    </div>
  );
}
