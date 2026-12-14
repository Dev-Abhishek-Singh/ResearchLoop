# Phase 1 Walkthrough: Search, Deduplication, PDF Download, and Page Extraction

This walkthrough explains how Phase 1 turns a single research question into stored academic papers and 1-indexed page text in PostgreSQL.

## What Phase 1 Built

1. **Database tables and migration (`backend/app/db.py`, `backend/migrations/versions/0002_add_sessions_papers_and_pages.py`):**
   - `sessions`: tracks each research question and its pipeline status.
   - `papers`: stores deduplicated paper metadata (`title`, `normalized_title`, `authors`, `year`, `abstract`, `doi`, `arxiv_id`, `openalex_id`, `source`, `pdf_url`, `pdf_path`, `page_count`, `extraction_status`, `extraction_error`).
   - `session_papers`: links a session to the papers discovered for it, ordered by `rank`, with an `approved` flag for human review in later phases.
   - `paper_pages`: stores 1-indexed extracted page text (`page_number`, `text`, `char_count`) per paper so Phase 2 can chunk/embed pages and Phase 3 can verify verbatim quotes by page number.
2. **Academic search and deduplication (`backend/app/search.py`):**
   - `search_arxiv`: formats natural questions into `all:term1 AND all:term2` queries, enforces at least 3 seconds between requests, parses Atom XML with `feedparser`, caches responses on disk, and raises `SearchRateLimitError` on persistent `429`.
   - `search_openalex`: queries `/works` (`filter=is_oa:true`), rebuilds abstracts from `abstract_inverted_index` via `rebuild_abstract`, inspects `best_oa_location`, `locations`, `primary_location`, `open_access`, and `ids.arxiv` to locate downloadable PDFs, and caches responses on disk without writing `OPENALEX_API_KEY` into cache files.
   - `deduplicate_candidates`: merges duplicate records across arXiv and OpenAlex by normalized DOI, unversioned arXiv ID, OpenAlex ID, or `(normalized_title, year)` into one record marked `source="both"`.
3. **PDF downloading and page-level extraction (`backend/app/pdf.py`):**
   - `download_pdf`: streams PDFs atomically through a `.part` temporary file, checks `%PDF-` magic bytes in the first 1024 bytes (catching HTML login/paywall pages even if served with HTTP 200), enforces a size cap, and raises explicit `NoPDFError` or `PDFRateLimitError` failures.
   - `extract_pages`: extracts text page-by-page using PyMuPDF with ligatures expanded (`~TEXT_PRESERVE_LIGATURES`), strips `\x00` bytes that PostgreSQL `TEXT` rejects, and raises `ScannedPDFError` when total non-whitespace text is below the scanned-PDF threshold.
4. **API routes (`backend/app/main.py`, `backend/app/schemas.py`):**
   - `POST /sessions/discover` runs the full search -> deduplicate -> download -> extract -> store pipeline and reports both extracted papers and explicit failure reasons.
   - `GET /sessions/{session_id}/papers` and `GET /papers/{paper_id}` expose stored papers and their page text.

## How Failure Handling Keeps the Pipeline Honest

In real academic corpora, many open-access entries fail to yield usable text: publisher pages return HTML paywalls, servers rate-limit with HTTP `429`, and older papers are scanned images without an embedded text layer. Phase 1 never fakes empty text or swallows exceptions:

- Each failure raises a typed exception (`SearchRateLimitError`, `NoPDFError`, `ScannedPDFError`, `PDFExtractionError`), is logged with a warning, and is stored on `papers.extraction_status` / `papers.extraction_error` and returned in `DiscoverResponse.failures`.
- `discover_and_extract_papers` fetches enough candidates (default `40` per source) so that even when several candidates fail PDF download or extraction, it keeps going until `target_papers` (default `15`) verified, text-bearing papers are stored.

---

## Five Likely Viva Questions and Answers

### 1. Why does OpenAlex return `abstract_inverted_index` instead of plain text, and how do you rebuild it?
Publishers often hold copyright over raw abstract prose, so OpenAlex distributes abstracts as a bag-of-words mapping `{word: [pos1, pos2, ...]}` instead of raw strings. `rebuild_abstract()` flattens every `(position, word)` pair into a list, sorts by `position`, and joins the words with spaces to recover the exact word order.

### 2. Why did you add a `paper_pages` table when `proposed.pdf` lists `chunks` for Phase 2?
In Phase 3, every extracted claim must cite a `paper_id`, `page_number`, and verbatim quote verified against the text of **that exact page**. Storing clean 1-indexed page text in `paper_pages` in Phase 1 means Phase 2 can chunk pages into `chunks` without re-reading PDFs, and Phase 3 can verify quotes against the full page rather than truncated chunk boundaries.

### 3. Why do you check `%PDF-` magic bytes during download instead of trusting `.pdf` URLs or `HTTP 200`?
Many academic publisher URLs (like DOI links or repository landing pages) redirect to an HTML paywall, cookie consent page, or Cloudflare challenge with status `200 OK`, while valid PDF endpoints like `https://arxiv.org/pdf/2103.16329` omit a `.pdf` file extension. Checking the `%PDF-` signature in the streamed payload rejects HTML pages before writing corrupt files to disk.

### 4. Why do you disable `TEXT_PRESERVE_LIGATURES` and avoid `sort=True` in PyMuPDF `get_text("text")`?
Two-column IEEE/ACM/arXiv PDFs store left-column blocks followed by right-column blocks; passing `sort=True` sorts strictly by `(y, x)` across the whole page width and interleaves sentences from both columns. Using default reading order preserves columns, while turning off `TEXT_PRESERVE_LIGATURES` expands `ﬁ`/`ﬂ` glyphs into standard `"fi"`/`"fl"` characters so search, embeddings, and verbatim quote matching behave consistently.

### 5. How do you deduplicate papers across arXiv and OpenAlex when identifiers differ?
`deduplicate_candidates()` matches records in priority order: normalized DOI (lowercased without URL prefix), unversioned arXiv ID (for example `2103.16329v8` -> `2103.16329`), OpenAlex ID, and finally `(normalized_title, year)`. When a paper matches across both sources, the records merge with `source="both"`, retaining all external IDs, the longer abstract, and any working PDF URL.
