export type RelationLabel = "supports" | "contradicts" | "qualifies" | "insufficient";

export interface SessionSummary {
  id: number;
  question: string;
  status: string;
  plan: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface WorkflowStatus {
  session_id: number;
  thread_id: string;
  question: string;
  status: string;
  current_step: string;
  paused: boolean;
  pending_gate: "approve_plan" | "approve_papers" | "approve_gap" | string | null;
  interrupt_payload: Record<string, unknown> | null;
  state_values: Record<string, unknown>;
}

export interface PaperSummary {
  id: number;
  title: string;
  authors: string[];
  year: number | null;
  abstract: string;
  doi: string | null;
  arxiv_id: string | null;
  openalex_id: string | null;
  source: string;
  pdf_url: string | null;
  page_count: number;
  extraction_status: string;
  extraction_error: string | null;
}

export interface ClaimSummary {
  id: number;
  session_id: number;
  paper_id: number;
  paper_title: string | null;
  page_number: number;
  claim_text: string;
  claim_type: string;
  quote: string;
  verified: boolean;
  verification_reason: string | null;
}

export interface RelationDetail {
  id: number;
  session_id: number;
  label: RelationLabel;
  reason: string;
  similarity: number;
  user_verdict: string;
  claim_a: ClaimSummary;
  claim_b: ClaimSummary;
}

export interface MatrixCell {
  method_name: string;
  dataset_name: string;
  covered: boolean;
  paper_ids: number[];
  claim_ids: number[];
  summary: string;
}

export interface CounterSearchHit {
  title: string;
  year: number | null;
  doi: string | null;
  arxiv_id: string | null;
  openalex_id: string | null;
  pdf_url: string | null;
  source: string;
  matches_method_and_dataset: boolean;
}

export interface GapDetail {
  id: number;
  session_id: number;
  title: string;
  description: string;
  method_name: string;
  dataset_name: string;
  why_proposed: string;
  supporting_claim_ids: number[];
  supporting_relation_ids: number[];
  queries_used: string[];
  counter_search_query: string;
  counter_search_result: {
    query: string;
    hits_count: number;
    matched_hits_count: number;
    source_errors: string[];
    top_hits: CounterSearchHit[];
  };
  status: string;
}

export interface GapAnalysisResponse {
  session_id: number;
  model: string;
  corpus_size: number;
  queries_used: string[];
  matrix: {
    corpus_size: number;
    methods: string[];
    datasets: string[];
    cells: MatrixCell[];
  };
  gaps: GapDetail[];
}

export interface ExperimentPlanDetail {
  id: number;
  session_id: number;
  gap_id: number;
  hypothesis: string;
  baseline: string;
  independent_variables: string[];
  dependent_variables: string[];
  control_variables: string[];
  dataset: string;
  metrics: string[];
  procedure: string[];
  expected_outcome: string;
  status: string;
  model: string;
  prompt_tokens: number;
  output_tokens: number;
  latency_seconds: number;
}

export interface ReportSummary {
  id: number;
  session_id: number;
  kind: string;
  model: string;
  content: string;
  cited_paper_ids: number[];
  prompt_tokens: number;
  output_tokens: number;
  latency_seconds: number;
  created_at: string;
}
