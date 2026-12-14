# Phase 6 Walkthrough: LangGraph Approvals, Claim Graph UI, and MCP v2 Server

This walkthrough explains how Phase 6 wires the entire ResearchLoop pipeline into a pause-and-resume LangGraph workflow backed by PostgreSQL checkpoints, a React + `@xyflow/react` UI, and an MCP v2 server.

## What Phase 6 Built

1. **Research planner & full cited report (`backend/app/planner.py`, `backend/app/report.py`):**
   - `generate_research_plan()` converts a question into 3–5 concrete search queries and scoping rules before discovery runs.
   - `generate_full_report()` synthesizes strictly quote-verified claims, non-rejected cross-paper relations, counter-searched gaps, and the chosen experiment plan into Markdown, always reporting corpus size, queries used, dropped unverified claim count, and database-rendered references.
2. **Pause-and-resume LangGraph orchestration (`backend/app/graph.py`):**
   - Models the end-to-end flow as a linear `StateGraph`:
     `plan -> approve_plan -> discover -> approve_papers -> analyze -> relate -> gaps -> approve_gap -> experiment -> report`.
   - Every approval node places `interrupt(...)` **before** any database mutation so resuming a restarted node never repeats side effects.
   - `PostgresSaver` backed by a `psycopg_pool.ConnectionPool` (`autocommit=True`, `row_factory=dict_row`) saves every checkpoint to PostgreSQL (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`), allowing a run paused at any approval gate to survive a complete server restart.
3. **MCP v2 tool server (`backend/app/mcp_server.py`):**
   Uses `from mcp.server import MCPServer` (`mcp==2.3.0`) to expose `search_literature`, `get_verified_claims`, `get_candidate_gaps`, and `get_paper_pages` over `stdio` or `streamable-http`.
4. **Interactive React + `@xyflow/react` frontend (`frontend/src/`):**
   - Launches checkpointed workflows (`POST /workflows/start`) and renders live approval gates (`WorkflowGatePanel.tsx`) for editing search queries, picking papers, and selecting a gap.
   - Displays quote-verified claims with exact page/quote citations (`App.tsx`), an interactive `@xyflow/react` claim graph (`ClaimGraph.tsx`) where clicking edges shows both verbatim quotes and lets the user Accept, Edit, or Reject relations, an editable Method × Dataset + Experiment panel (`GapsAndExperimentPanel.tsx`), and full vs. baseline report comparison.

---

## Five Likely Viva Questions and Answers

### 1. Why must there be no side effects before `interrupt()` inside a LangGraph approval node?
When LangGraph resumes from a checkpoint with `Command(resume=...)`, it re-executes the interrupted node function **from line 1**. Any database write or API call placed before `interrupt()` would run twice (once before pausing and again on resume). Putting `interrupt()` first ensures database updates only happen after the human decision is returned.

### 2. How does a LangGraph run survive a server restart while paused for approval?
`WorkflowState` holds only JSON-serializable values (`session_id`, `question`, IDs, strings), never live sockets or ORM sessions. `PostgresSaver` writes the serialized graph state and pending interrupt metadata into PostgreSQL (`thread_id = "session-{id}"`). When a new FastAPI process starts, `get_state` and `Command(resume=...)` reload the exact checkpoint from PostgreSQL.

### 3. Why separate Gate 2 (`approve_papers`) from downloading and parsing all PDFs?
Search APIs return ~40–60 candidate papers quickly from metadata alone, whereas downloading and parsing every PDF takes time and bandwidth—and some candidates may be off-topic or lack usable PDFs. Pausing after candidate search lets the researcher inspect titles, years, and PDF availability first, then download and analyze only the approved selection.

### 4. Why use `MCPServer` from `mcp.server` instead of `FastMCP`, and how does it relate to the core app?
The official MCP Python SDK v2 (`mcp>=2,<3`) renamed `FastMCP` to `MCPServer`. In ResearchLoop, `mcp_server.py` is a thin wrapper around the existing `search.py`, `db.py`, and `gaps.py` functions—proving that the core pipeline works independently without requiring an MCP client.

### 5. Why choose React + `@xyflow/react` instead of Streamlit for the UI?
An evidence graph requires clicking individual edges between claims, inspecting both underlying quotes side-by-side in a drawer, and submitting targeted `PATCH` updates (`accept`, `reject`, `edit`) without re-running the entire Python script on every widget interaction. React + `@xyflow/react` gives fine-grained node/edge interactivity and clean state synchronization with FastAPI.
