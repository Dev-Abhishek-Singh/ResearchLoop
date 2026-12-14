import { useState } from "react";
import { Check, Code2, Copy, Eye } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
} from "@/components/ui/card";
import { ScrollArea } from "@/components/ui/scroll-area";
import type { ReportSummary } from "@/types";

interface Props {
  report: ReportSummary;
}

const KIND_LABELS: Record<string, string> = {
  full: "Full Cited Report",
  baseline_rag: "Plain RAG Baseline",
  ablation_no_quote_check: "Ablation: No Quote Check",
  ablation_no_relations: "Ablation: No Relations",
};

export function MarkdownReportCard({ report }: Props) {
  const [rawMode, setRawMode] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(report.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard may be restricted in non-HTTPS contexts.
    }
  };

  const totalTokens = report.prompt_tokens + report.output_tokens;
  const kindLabel = KIND_LABELS[report.kind] ?? report.kind;

  return (
    <Card className="flex flex-col border-border bg-card pb-0 shadow-xs">
      <CardHeader className="border-b border-border/70">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-xs text-muted-foreground">
              #{report.id}
            </span>
            <Badge
              variant={report.kind === "full" ? "default" : "secondary"}
              className="text-[11px]"
            >
              {kindLabel}
            </Badge>
            <span className="text-xs text-muted-foreground tabular-nums">
              {report.model} · {totalTokens.toLocaleString()} tok ·{" "}
              {report.latency_seconds.toFixed(1)}s
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <Button
              type="button"
              variant="ghost"
              size="xs"
              onClick={() => setRawMode((prev) => !prev)}
            >
              {rawMode ? <Eye /> : <Code2 />}
              {rawMode ? "Formatted" : "Markdown"}
            </Button>
            <Button
              type="button"
              variant="outline"
              size="xs"
              onClick={() => void handleCopy()}
            >
              {copied ? <Check className="text-emerald-600" /> : <Copy />}
              {copied ? "Copied" : "Copy"}
            </Button>
          </div>
        </div>

        {report.cited_paper_ids.length > 0 && (
          <div className="mt-2 flex flex-wrap items-center gap-1 text-[11px] text-muted-foreground">
            <span className="mr-1">DB References:</span>
            {report.cited_paper_ids.map((pid) => (
              <span
                key={pid}
                className="rounded border border-border bg-muted/60 px-1.5 py-0.5 font-mono text-[10px] text-foreground"
              >
                Paper {pid}
              </span>
            ))}
          </div>
        )}
      </CardHeader>

      <CardContent className="p-0 -mt-(--card-spacing)">
        <ScrollArea className="h-[580px] px-5 py-4">
          {rawMode ? (
            <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-foreground">
              {report.content}
            </pre>
          ) : (
            <div className="research-prose">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {report.content}
              </ReactMarkdown>
            </div>
          )}
        </ScrollArea>
      </CardContent>
    </Card>
  );
}
