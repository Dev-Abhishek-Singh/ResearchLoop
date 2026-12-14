import { useMemo, useState } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { RelationDetail, RelationLabel } from "../types";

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

const EDGE_COLORS: Record<RelationLabel, string> = {
  supports: "#10b981",
  contradicts: "#ef4444",
  qualifies: "#f59e0b",
  insufficient: "#94a3b8",
};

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

    const graphNodes: Node[] = [];
    const sortedPaperIds = [...byPaper.keys()].sort((a, b) => a - b);
    sortedPaperIds.forEach((paperId, colIdx) => {
      const paperClaims = byPaper.get(paperId) ?? [];
      paperClaims.forEach((claim, rowIdx) => {
        graphNodes.push({
          id: String(claim.id),
          position: { x: colIdx * 280, y: rowIdx * 135 },
          data: {
            label: `[P${claim.paper_id} p.${claim.page_number}] ${claim.claim_text.slice(0, 75)}${claim.claim_text.length > 75 ? "..." : ""}`,
          },
          style: {
            width: 240,
            fontSize: "12px",
            borderRadius: "10px",
            padding: "8px 10px",
            background: "#ffffff",
            border: "1px solid #cbd5e1",
            color: "#0f172a",
          },
        });
      });
    });

    const graphEdges: Edge[] = visibleRelations.map((rel) => ({
      id: String(rel.id),
      source: String(rel.claim_a.id),
      target: String(rel.claim_b.id),
      label: rel.label,
      animated: rel.label === "contradicts",
      markerEnd: {
        type: MarkerType.ArrowClosed,
        color: EDGE_COLORS[rel.label] ?? "#64748b",
      },
      style: {
        stroke: EDGE_COLORS[rel.label] ?? "#64748b",
        strokeWidth: rel.id === selectedRelationId ? 3.5 : 2,
      },
    }));

    return { nodes: graphNodes, edges: graphEdges };
  }, [visibleRelations, selectedRelationId]);

  const selectedRelation = useMemo(
    () => relations.find((r) => r.id === selectedRelationId) ?? null,
    [relations, selectedRelationId],
  );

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
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
        No cross-paper relations synthesized for this session yet.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-2">
          {(["contradicts", "qualifies", "supports", "insufficient", "all"] as const).map(
            (key) => (
              <button
                key={key}
                type="button"
                onClick={() => setLabelFilter(key)}
                className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                  labelFilter === key
                    ? "bg-slate-900 text-white"
                    : "bg-white text-slate-700 border border-slate-300 hover:bg-slate-100"
                }`}
              >
                {key === "all"
                  ? `All (${relations.length})`
                  : `${key} (${counts[key]})`}
              </button>
            ),
          )}
        </div>
        <span className="text-xs text-slate-500">
          Click any edge to inspect both verbatim quotes and accept/reject/edit.
        </span>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="h-[520px] overflow-hidden rounded-xl border border-slate-200 bg-white lg:col-span-2">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            onEdgeClick={(_event, edge) => selectEdge(Number(edge.id))}
            fitView
          >
            <Controls position="top-right" />
            <Background
              variant={BackgroundVariant.Dots}
              gap={16}
              size={1}
              color="#e2e8f0"
            />
          </ReactFlow>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          {selectedRelation ? (
            <div className="space-y-3 text-sm">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-900">
                  Relation #{selectedRelation.id}
                </span>
                <span className="rounded bg-slate-100 px-2 py-0.5 text-xs text-slate-700">
                  verdict: {selectedRelation.user_verdict}
                </span>
              </div>

              <div className="rounded-lg bg-slate-50 p-3">
                <div className="text-xs font-semibold text-slate-700">
                  Claim A · Paper #{selectedRelation.claim_a.paper_id} (p.
                  {selectedRelation.claim_a.page_number})
                </div>
                <p className="mt-1 font-medium text-slate-900">
                  {selectedRelation.claim_a.claim_text}
                </p>
                <blockquote className="mt-1.5 border-l-2 border-slate-300 pl-2 text-xs italic text-slate-600">
                  “{selectedRelation.claim_a.quote}”
                </blockquote>
              </div>

              <div className="rounded-lg bg-slate-50 p-3">
                <div className="text-xs font-semibold text-slate-700">
                  Claim B · Paper #{selectedRelation.claim_b.paper_id} (p.
                  {selectedRelation.claim_b.page_number})
                </div>
                <p className="mt-1 font-medium text-slate-900">
                  {selectedRelation.claim_b.claim_text}
                </p>
                <blockquote className="mt-1.5 border-l-2 border-slate-300 pl-2 text-xs italic text-slate-600">
                  “{selectedRelation.claim_b.quote}”
                </blockquote>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700">
                  Relation Label
                </label>
                <select
                  value={editLabel}
                  onChange={(e) => setEditLabel(e.target.value as RelationLabel)}
                  className="mt-1 w-full rounded-lg border border-slate-300 p-2 text-sm"
                >
                  <option value="supports">supports</option>
                  <option value="contradicts">contradicts</option>
                  <option value="qualifies">qualifies</option>
                  <option value="insufficient">insufficient</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700">
                  Explanation
                </label>
                <textarea
                  rows={3}
                  value={editReason}
                  onChange={(e) => setEditReason(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 p-2 text-xs"
                />
              </div>

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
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
                  className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
                >
                  Save Edit
                </button>
                <button
                  type="button"
                  disabled={saving}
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
                  className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700 disabled:opacity-50"
                >
                  Accept
                </button>
                <button
                  type="button"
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
                  className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-700 disabled:opacity-50"
                >
                  Reject
                </button>
              </div>
            </div>
          ) : (
            <div className="py-12 text-center text-sm text-slate-500">
              Select a graph edge on the left to inspect quotes and adjudicate the
              LLM classification.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
