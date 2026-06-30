# Documentation — Regulatory RAG Pipeline

> A fully local Retrieval-Augmented Generation (RAG) system designed to
> query regulatory documents (ECB, ACPR, EBA…) without sending any data to
> an external service. Everything runs on Ollama (local LLM + embeddings)
> and ChromaDB (local vector store).

## Table of contents

1. [Overview](#1-overview)
2. [Pipeline flow diagram](#2-pipeline-flow-diagram)
3. [Script-by-script detail](#3-script-by-script-detail)
   - [3.1 `config.py`](#31-configpy)
   - [3.2 Step 1 — Extraction (`src/1_extractors/`)](#32-step-1--extraction-src1_extractors)
   - [3.3 Step 2 — LLM Analysis + Cleanup (`src/2_analyzers/`)](#33-step-2--llm-analysis--cleanup-src2_analyzers)
   - [3.4 Step 3 — Chunking + Indexing (`src/3_chunkers/`)](#34-step-3--chunking--indexing-src3_chunkers)
   - [3.5 Step 5 — RAG Query (`src/5_query/`)](#35-step-5--rag-query-src5_query)
   - [3.6 Utilities (`src/utils/`)](#36-utilities-srcutils)
   - [3.7 `reset_pipeline.py`](#37-reset_pipelinepy)
4. [Legacy / unused code](#4-legacy--unused-code)
5. [Known bugs fixed during this review](#5-known-bugs-fixed-during-this-review)
6. [Possible alternatives](#6-possible-alternatives)
7. [Glossary](#7-glossary)

---

## 1. Overview

The project turns raw regulatory PDFs into a reliable, traceable, 100%
local question-answering engine. It is organized into **5 sequential
steps**, each living in its own numbered folder under `src/`:

| Step | Folder              | Role                                                              | Input               | Output                |
|------|----------------------|---------------------------------------------------------------------|-----------------------|------------------------|
| 1    | `1_extractors/`      | Extract text from PDFs (layout → structured Markdown)               | `*.pdf`               | `*_docling.json`       |
| 2    | `2_analyzers/`       | Analyze content with a local LLM + clean up generated tags          | `*_docling.json`      | `*_clean.json` (Golden)|
| 3    | `3_chunkers/`        | Split into chunks, generate embeddings, index into ChromaDB         | `*_clean.json`        | ChromaDB collections   |
| 5    | `5_query/`           | Answer a question: hybrid search + LLM generation                   | User question          | Answer + HTML session  |

> Note: there is no `4_` folder. The vector-store layer was originally
> planned as a separate abstraction step, but `chunker.py` (step 3) ended
> up handling ChromaDB indexing directly, so step 4 was never built out.
> The numbering is kept as-is for continuity with existing scripts and
> data folder names.

The `utils/` folder holds cross-cutting scripts (hashing, one-off
patching), and `reset_pipeline.py` at the project root cleans the data
store between two runs.

**Why this architecture of separate, numbered steps?**
Each step reads files from disk and writes others — there is no in-memory
pipeline chaining everything in a single program. This is deliberate:
- a single step can be re-run (e.g. re-chunking after a bug) without
  redoing everything;
- intermediate output from any step can be inspected by hand (open a
  `_docling.json` or a `_clean.json` in a text editor);
- each step has very different dependencies and runtimes (PDF extraction
  is fast, LLM analysis is slow, chunking depends on GPU throughput).

**Why everything local (Ollama) instead of a cloud API (OpenAI, etc.)?**
The documents are regulatory/financial in nature: the project is designed
so that no data ever leaves the machine. `instructor` + `OpenAI` are used
purely as an *OpenAI-compatible HTTP client* pointed at
`http://localhost:11434` (Ollama), never at the real OpenAI API.

---

## 2. Pipeline flow diagram

```
                     +----------------------+
   Raw PDFs    --->  | 1. pdf_extractor.py  |   (Docling: layout -> Markdown)
  (raw/*.pdf)        +-----------+----------+
                                  |  *_docling.json
                                  v
                     +---------------------------+
                     | 2a. metadata_processor.py |  (local LLM: tags, summary, metadata)
                     +-----------+---------------+
                                  |  *_metadata.json
                                  v
                     +----------------------------+
                     | 2b. quality_analyzer.py    |  (tag cleanup via stopwords)
                     +-----------+----------------+
                                  |  *_clean.json   (= "Golden Data", source of truth)
                                  v
                     +----------------------+
                     |   3. chunker.py      |  (LangChain splitting + Ollama embeddings)
                     +-----------+----------+
                                  |  upsert
                                  v
                     +----------------------+
                     |      ChromaDB        |  (2 collections: parent + child)
                     +-----------+----------+
                                  |
                                  v
                     +----------------------+
   User        --->  |   5. rag_query.py    |  (BM25 + vector + RRF + cross-encoder + LLM)
  question            +-----------+----------+
                                  |
                                  v
                          Answer + session.html
```

**Auxiliary tools (not part of the main flow, run on demand):**
- `src/3_chunkers/quality_chunker.py`: read-only audit of what's stored in ChromaDB.
- `src/5_query/rag_diagnostic.py`: traces a specific keyword through every step to
  diagnose why the RAG doesn't find it (or finds it poorly).
- `src/utils/patch_section_body.py`: one-off fix, only needed if a past bug
  generated `_metadata.json` files without `section_body`.
- `reset_pipeline.py`: cleans the data store between two runs, step by step.

---

## 3. Script-by-script detail

### 3.1 `config.py`

**Role:** single entry point for every path used by the project. No other
script should hard-code a path — everything goes through `Config.XXX_DIR`.

**Why a class with only class attributes (never instantiated)?**
A simplicity choice: this project never needs several different
configurations at once, so a class used as a static namespace
(`Config.CHROMA_DB_DIR`) is simpler than an object you'd instantiate. It's
the equivalent of a large dict of constants, but with IDE auto-completion.

**Configurable via environment variables (portable across machines):**
- `RAG_CODE_DIR` — where the source code lives (defaults to the directory
  containing `config.py`).
- `RAG_DATA_DIR` — where PDFs, intermediate JSON, and the ChromaDB store
  are written (defaults to `<code_dir>/data`).

**Key function:**
- `Config.create_directories()` — creates (if needed) the entire output
  tree on the data disk. Called at the start of every pipeline step
  script, so a directory never needs to be created by hand.

**Possible alternative:** a `.env` file + a library like `pydantic-settings`
or `python-dotenv`, for more advanced configuration (per-environment
overrides, type validation). The current choice (env vars read directly
by a plain Python class) is simpler to read but offers less validation.

---

### 3.2 Step 1 — Extraction (`src/1_extractors/`)

#### `pdf_extractor.py` — active script

**Role:** converts each raw PDF into a structured JSON file containing:
- the full text in Markdown (headings, paragraphs, tables preserved);
- Docling's full structural tree (for future use);
- basic metadata (page count).

**Key library: [Docling](https://github.com/docling-project/docling)**
Docling is an AI tool that *understands PDF page layout* (unlike plain
text extraction): it recognizes a heading, a paragraph, a table, a bullet
list, etc., and renders all of that as clean Markdown. It's the "computer
vision + NLP" equivalent of reading a PDF.

**Main functions:**
- `DoclingExtractor.__init__()`: loads Docling's layout model once
  (expensive operation — this is why the class is instantiated once for
  all PDFs, not a new object per file).
- `DoclingExtractor.process_pdf(pdf_path)`: converts a PDF → a Python dict
  ready to be saved as JSON.
- `process_all_raw_pdfs()`: loops over every PDF in the `raw/` folder,
  calls `process_pdf` on each, and writes two files per PDF:
  - `*_docling.json` (consumed by step 2);
  - `*_audit.md` (purely so a human can re-read the extracted text and
    check that nothing important was missed).

**Advantages of Docling:**
- no manual OCR needed for most PDFs (handles native text);
- preserves structure (`##` headings, tables), which strongly helps later
  steps (per-section splitting, LLM comprehension);
- runs 100% locally, no data sent to a third party.

**Limitations / alternatives:**
- **PyMuPDF (`fitz`) + Tesseract OCR**: this is the approach of the legacy
  `legacy/pdf_engine.py` module (kept in the repo but **not used in the
  active pipeline**, see [§4](#4-legacy--unused-code)). Faster and lighter
  than Docling, but doesn't understand layout — a table becomes loose
  text, headings aren't distinguished from paragraphs. Best used only on
  scanned PDFs (images) where Docling would be too slow, paired with OCR
  (Tesseract).
- **`unstructured`** (Python library): a Docling alternative with a
  similar approach (layout detection), sometimes faster but with less
  accurate models on complex tables.
- **Azure Document Intelligence / AWS Textract**: cloud solutions, far
  more accurate on complex tables and forms, but **send the PDF to a
  third-party service** — to be avoided here since the project is built
  to stay 100% local with sensitive regulatory documents.

---

### 3.3 Step 2 — LLM Analysis + Cleanup (`src/2_analyzers/`)

This step is split into **two separate scripts**, deliberately: one calls
an LLM (slow, GPU-intensive, sometimes unpredictable), the other is purely
deterministic cleanup (fast, no AI). Separating them lets the cleanup pass
be re-run dozens of times without ever calling the LLM again.

#### `metadata_processor.py`

**Role:** for each document, asks a local LLM (via Ollama) for:
1. an overall summary + metadata (regulator, document type, year);
2. for each section of the document, conceptual tags and precise
   technical keywords.

**Key libraries:**
- **`instructor`**: a layer on top of the OpenAI client that forces the
  LLM to answer in a **structured, validated** format (a Pydantic object)
  rather than free text that would otherwise need fragile regex parsing.
  This is the most important piece of this script.
- **`pydantic.BaseModel`**: defines the expected "mold" of the LLM's
  response. If the LLM returns a missing field or the wrong type,
  `instructor` automatically retries the request with an explicit error
  message sent back to the LLM.
- **`sklearn.feature_extraction.text.TfidfVectorizer`**: computes, *in
  addition* to the LLM, a statistical index (TF-IDF) of the words most
  specific to each section relative to the rest of the document. These
  words are then slipped into the prompt as a "hint" to guide the LLM — a
  way of combining classic statistics with generative AI for better
  results.

**Pydantic schemas (the LLM's response "molds"):**
- `GlobalMetadata`: `regulator`, `document_type`, `reference_year`, `global_summary`.
- `SectionAnalysis`: `section_title`, `section_summary`, `semantic_tags`
  (5 to 8 tags), `technical_keywords` (10 to 15 keywords).

**Main functions of `DocumentAnalyzer`:**
- `_call_llm(text_chunk, schema_class, system_prompt)`: wraps the LLM call
  with **retry + exponential backoff** (if the call fails, retries while
  waiting progressively longer: 2s, 4s, 8s…). An initial pause
  (`gpu_pause_seconds`) is also applied before every call to avoid keeping
  the GPU continuously hot on a personal machine.
- `_split_markdown(markdown_text)`: splits the document into sections,
  based on the `##` (level-2) headings generated by Docling in step 1.
- `_calculate_tfidf(sections_text)` / `_get_top_keywords_for_section(...)`:
  compute the TF-IDF index mentioned above.
- `process_single_document(input_json_path, output_json_path)`: the
  orchestration function — reads the Docling JSON, calls the LLM section
  by section, combines everything, writes the enriched JSON.

**Why keep `section_body` (the full raw text) in the output JSON?**
See the `FIX 1` comment in the code: without this field, step 3
(chunking) would only have the one-sentence LLM-generated summary to
build the Parent-Document Retrieval "parents" — which would severely
reduce RAG quality (the final LLM would only see a summary, not the real
text).

**Advantages of this approach:**
- guaranteed structured, typed output (no broken JSON to fix by hand);
- combines the best of both worlds: LLM (semantic understanding) + TF-IDF
  (statistical rigor, won't miss a rare acronym just because the LLM
  didn't deem it "interesting");
- runs on a local model (`Phi4` by default) — no API cost, no data sent
  externally.

**Limitations / alternatives:**
- **Without `instructor`**: the LLM could be asked to answer in raw JSON
  and the response parsed by hand (`json.loads`). Simpler to understand at
  first glance, but much more fragile — the LLM occasionally drops a
  comma or adds text before/after the JSON, and everything breaks
  silently.
- **Cloud LLM (GPT-4o, Claude, Gemini)**: better extraction quality on
  hard cases, but requires sending documents to a third party — to be
  avoided here for regulatory confidentiality reasons, and generates
  per-call costs (whereas local Ollama is free after the hardware
  investment).
- **spaCy / rule-based extraction** for technical keywords (no LLM):
  faster and deterministic, but unable to produce a natural-language
  summary or understand a section's meaning.

#### `quality_analyzer.py`

**Role:** cleans the `semantic_tags` and `technical_keywords` produced by
the LLM in the previous step, removing noise (overly short words,
standalone numbers, duplicates, words from the `custom_stopwords.txt`
blocklist).

**Why is this cleanup necessary?**
An LLM, even well guided, sometimes generates tags of little use
("document", "text", "page 12"...) that would later pollute BM25/vector
search. This script applies **fast, deterministic** rules (no LLM) to
filter that noise, without needing to call the model again.

**Main functions:**
- `load_custom_stopwords(filepath)`: loads the blocklist from
  `src/utils/custom_stopwords.txt` (one word per line, `#` for comments).
- `clean_tag(tag)`: normalizes a tag (lowercase, strips stray punctuation,
  replaces underscores with spaces).
- `is_valid_tag(tag, stopwords)`: decides whether a tag deserves to be
  kept (rejects 1-2 character tags except known acronyms like
  "EU"/"UK"/"US", standalone numbers, odd numeric patterns, and blocklist
  words).
- `process_quality_pass(input_file, output_file, stopwords)`: applies the
  cleanup to a whole file and writes the result — this output file
  (`*_clean.json`) is what the rest of the pipeline calls the **"Golden
  Data"**, the final source of truth before indexing.
- `run_inspection()`: loops over every `*_metadata.json` in the input
  folder and produces the corresponding `*_clean.json` files.

**Advantages:**
- fast (no LLM call), so it can be re-run freely to tune the stopword list
  without wasting time;
- the blocklist is externalized into a text file — editable without
  touching the code.

**Alternatives:**
- **ML classification model** (e.g. a small classifier trained to judge
  tag relevance): more powerful but requires training data and
  maintenance — overkill for this need.
- **Doing everything in the LLM prompt** (previous step) by asking it to
  be stricter: possible, but LLMs remain unpredictable from one call to
  the next; a deterministic downstream filter remains a necessary safety
  net even with an excellent prompt.

---

### 3.4 Step 3 — Chunking + Indexing (`src/3_chunkers/`)

#### `chunker.py` — active script

**Role:** transforms each "Golden" section into:
1. a **"parent"**: the full text of the section (used only at answer time,
   not for search);
2. several **"children"**: smaller fragments (800 characters, 150-character
   overlap) split from the same text, **each turned into a vector
   (embedding)** for semantic search.

This is the so-called **Parent-Document Retrieval (PDR)** architecture:
search with small, precise fragments (the children, better at matching a
specific question), but hand the final LLM the full context of the whole
section (the parent), so it doesn't lack information.

**Key libraries:**
- **`chromadb`**: a local vector database, stored on disk (no separate
  server to run — `PersistentClient`). Two "collections" (= two tables)
  are used: `rag_documents_parent` and `rag_documents_child`.
- **`langchain_text_splitters.RecursiveCharacterTextSplitter`**: splits a
  long text into chunks of controlled size, first trying to cut at the
  best possible boundaries (double newline, then single newline, then
  sentence, then word — in that order of preference, defined by
  `separators=["\n\n", "\n", ".", " ", ""]`).
- **Ollama `/api/embeddings`** (model `nomic-embed-text`): turns a text
  into a numerical vector (a list of ~768 numbers) capturing its meaning.
  Two texts with similar meaning will have close vectors.

**Main functions:**
- `embed_text(text, max_retries)`: calls Ollama to get a text's embedding,
  with retry + exponential backoff (same logic as the LLM in step 2).
- `get_chroma_collections(reset)`: opens (or recreates, if `reset=True`)
  the two ChromaDB collections.
- `build_metadata(...)`: merges the document's global metadata (regulator,
  type, year) and the section's local metadata (tags, keywords) into a
  single "flat" dictionary — necessary because **ChromaDB doesn't accept
  Python lists as metadata values**, only simple types (str/int/float/bool).
  This is why tag lists are converted into a single comma-separated string
  (`", ".join(tags)`).
- `process_golden_json(json_path, child_col, parent_col, splitter)`: the
  orchestration function — reads a Golden file, generates parents +
  children, computes embeddings, and inserts them into ChromaDB in
  batches (`upsert` in batches of 60, to avoid overloading the API with a
  single giant call).
- `make_chunk_id(...)`: generates a unique and **stable** identifier
  (based on a SHA-256 hash of the file name + indices) — stable meaning
  that re-running the chunker on the same file regenerates exactly the
  same IDs, so `upsert` updates existing chunks instead of creating
  duplicates.

**Why is a metadata "footer" appended to children's text (FIX 6)?**
See the code comment: BM25 search (strict keywords, see §3.5) only
indexes the raw document text stored in ChromaDB. If tags/keywords only
exist in the metadata (not in the text), BM25 never "sees" them. They're
therefore appended in summarized form at the end of the indexed text.

**Checkpoint system (`.chunk_checkpoint.json`):**
Allows `chunker.py` to be restarted after an interruption (crash, Ollama
network outage) without reindexing everything from scratch — only Golden
files not yet listed in the checkpoint are (re)processed. `--reset`
ignores it and rebuilds everything from zero.

**Advantages of the PDR architecture:**
- search is precise (short, targeted chunks);
- generation is context-rich (the LLM receives the whole section, not
  just the small fragment that matched);
- reduces the risk of out-of-context answers since the LLM sees the
  sentences surrounding the matched passage.

**Alternatives:**
- **Fixed chunking without PDR** (a single chunk level, no parent/child
  split): simpler to implement, but the final LLM only ever sees the small
  matched fragment — risk of incomplete answers if the useful information
  sits just before/after the fragment.
- **Semantic chunking** (splitting based on embeddings of consecutive
  sentences rather than a fixed character count): potentially more
  relevant, but slower to compute and more complex to implement.
- **A single ChromaDB collection with a `chunk_type` flag** instead of two
  separate collections: would slightly simplify query code, at the cost
  of a systematic `where` filter. The current choice (two collections)
  makes query code more explicit.

#### `quality_chunker.py` — audit tool (run manually)

**Role:** connects to ChromaDB and prints a status report: how many
parents/children are indexed, and a detailed sample of one child chunk
(text, metadata, embedding vector dimension). Purely read-only — never
modifies the database. Useful after a first `chunker.py` run to visually
confirm indexing worked.

---

### 3.5 Step 5 — RAG Query (`src/5_query/`)

> *(There is no "step 4" folder — see the note in [§1](#1-overview).)*

#### `rag_engine.py` — the engine (reusable logic, no `main()`)

**Role:** contains all search and generation logic, without handling
command-line arguments or display — `rag_query.py` orchestrates,
`rag_engine.py` computes.

**Key functions and classes:**

- `tokenize_bm25(text)` — **FR/EN-aware tokenization**. Before this fix
  (see `FIX 5` in the code), a simple `text.split()` tokenization treated
  "défaut" and "défauts" as two different words and kept accents (so a
  search without accents found nothing). The new version:
  1. strips accents (Unicode NFKD normalization);
  2. lowercases the text;
  3. splits on alphanumeric characters only;
  4. removes the most common French/English stop words.

  **This function MUST be strictly identical at indexing time and at
  query time** — otherwise BM25 compares inconsistent tokens and misses
  matches that would be obvious to a human.

- `detect_hardware(force_profile)` — detects whether an NVIDIA GPU is
  available (`torch.cuda.is_available()`) and its free VRAM (via
  `nvidia-smi`), to automatically choose between a "high" profile
  (powerful GPU → larger LLM model) and a "mid" profile (more modest GPU →
  lighter model).

- **`RAGEngine` class** — groups every operation that requires shared
  state (the cross-encoder loaded in memory, the hardware profile):
  - `translate_to_english(question)`: if the question is in French (or
    German/Spanish/Italian/Dutch/Portuguese), translates it to English
    before vector search. **Why?** The `nomic-embed-text` embedding model
    is mostly trained on English text — a French question would produce a
    lower-quality vector.
  - `embed(text)` / `chat(prompt, temperature)`: raw HTTP calls to the
    Ollama endpoints (`/api/embed` and `/api/chat`).
  - `build_bm25(collection, cache_path)`: builds (or reloads from a disk
    cache `bm25_cache.pkl`) the BM25 index over the entire corpus of
    children. The cache is automatically invalidated if the document
    count has changed OR if the tokenizer version has changed (`FIX 4` in
    the code) — without this check, a stale cache would silently keep
    being used after a reindex.
  - `fetch_parents(parent_col, selected)`: replaces, for each selected
    result, the child's text with the matching parent's full text (this
    is "Parent-Document Retrieval" in action at query time).
  - `retrieve(question, ...)`: **the central function**. See detail below.

**Detail of `retrieve()` — hybrid search:**

1. Translate the question if needed (`translate_to_english`).
2. **Vector (semantic) search**: embed the question →
   `collection.query()` in ChromaDB → up to `vector_candidates` results
   ranked by cosine similarity.
3. **BM25 search** (strict keywords, "smart Ctrl+F") on the same corpus,
   with the same `where` filter as vector search (`FIX 3` in the code —
   before this fix, BM25 ignored the filter and could surface
   out-of-scope documents).
4. **RRF fusion (Reciprocal Rank Fusion)**: combines both rankings into a
   single list, without needing to normalize scores on different scales
   (a cosine score ∈ [-1, 1] isn't directly comparable to a BM25 score
   that can exceed 10). RRF sidesteps this by only looking at each
   document's **rank** in each list: `score = 1 / (60 + rank)`.
5. **Cross-encoder reranking**: over the set of candidates retained by
   both methods, a reranking model (`ms-marco-MiniLM-L-6-v2`, loaded once
   in `RAGEngine.__init__`) computes a much more precise relevance score
   (but slower, so applied only to this small candidate set, not the
   whole corpus).
6. **Minimum threshold filtering** (`min_score`) then truncation to
   `n_results`.

**Why hybrid search (BM25 + vector) instead of just one?**
- **Vector** search alone is excellent for general meaning ("reporting
  obligations" finds a text about "periodic disclosure requirements" even
  without the exact words), but can miss a **rare acronym** or a precise
  article number that the embedding hasn't learned to distinguish finely;
- **BM25** search alone is excellent for exact keywords (a regulation
  number, an acronym), but understands no synonyms or paraphrasing;
- combining both (then reranking with a cross-encoder, more precise than
  either alone) gives the best of both worlds — this is the standard
  approach recommended in current (2023-2025) RAG literature.

#### `rag_query.py` — CLI entry point

**Role:** parses command-line arguments, orchestrates the call to
`RAGEngine`, builds the final prompt, calls the LLM, saves a browsable
HTML session.

**Main functions:**
- `build_context(selected, pdr_active)`: assembles the selected excerpts
  into a single numbered text block (`[SOURCE 1/N] File: … | Section: …`),
  so the LLM can precisely cite its source in the answer.
- `main()`: the full scenario — see the diagram in section 2.

**The prompt sent to the LLM** enforces strict rules:
- answer **only** from the provided excerpts (no general model knowledge);
- cite the exact source for every factual claim;
- answer in French (the documents and target audience are French
  regulatory professionals; the prompt's output-language instruction can
  be changed for other use cases);
- add a confidence marker `[HIGH]`/`[MEDIUM]`/`[LOW]` after every claim, so
  the user knows whether the information is explicit in the text,
  deduced, or ambiguous. This is a guard against silent hallucinations:
  the LLM is forced to self-assess its certainty.

**Output:** a standalone `session.html` file (CSS included, no external
dependency) saved under `<DATA_DIR>/rag_sessions/<timestamp>_<hash>/`,
viewable directly in a browser — shows the answer, the average relevance
score, and the detail of every source (vector/BM25/cross-encoder scores,
tags, full excerpt).

**Advantages of this engine/CLI split:**
- `rag_engine.py` is testable and reusable independently of a
  command-line interface (a web UI could be plugged in without changing
  the engine at all);
- the hybrid search + reranking logic is isolated and documented once,
  instead of being duplicated across every entry point.

**Possible alternatives for step 5:**
- **LangChain / LlamaIndex**: all-in-one RAG frameworks providing
  equivalent building blocks (hybrid retrievers, reranking, etc.) out of
  the box. Advantage: less custom code to maintain. Drawback: less
  fine-grained control over each step, dependency on these frameworks'
  evolution (often fast-moving and sometimes breaking), and an extra
  abstraction layer that complicates debugging when something doesn't
  behave as expected — which is exactly why `rag_diagnostic.py` exists and
  couldn't have been written nearly as simply on top of a black box.
- **RRF replaced by manual weighted fusion** (`score = a*vec + b*bm25`):
  simpler to understand, but requires hand-calibrating `a` and `b` and
  normalizing incompatible score scales — RRF avoids this problem by
  construction.
- **Remote cross-encoder (API)** instead of a local model: potentially
  better quality (larger models available as SaaS), but loses the
  project's 100%-local guarantee.
- **Re-ranking by the LLM itself** (asking it to score each excerpt):
  possible, but much slower and more expensive than a dedicated
  cross-encoder, which is trained specifically for this relevance-scoring
  task.

#### `rag_exporters.py`

**Role:** generates human-readable output files:
- `save_html(...)`: builds the `session.html` page (inline HTML + CSS,
  with JavaScript tabs if several answers are compared side by side —
  useful for comparing different settings on the same question).
- `save_csv(...)`: appends a row to a cumulative `session.csv` file, to
  keep a tabular history of every past query (useful for analyzing system
  performance in a spreadsheet).

**Utility function:** `_esc(text)` escapes special HTML characters (`&`,
`<`, `>`) and replaces newlines with `<br>`, to prevent a regulatory text
excerpt from breaking the HTML layout.

**Possible alternative:** a PDF export (via the project's `pdf` skill) for
a printable rendering, or an export to a tracking tool (Notion,
Confluence) via their API — not currently implemented.

#### `rag_diagnostic.py` — debugging tool (run manually)

**Role:** answers the question *"why doesn't the RAG find this specific
keyword?"* by tracing it, step by step, through the entire pipeline:

1. **Golden JSON**: does the word exist in the `_clean.json` files (source
   of truth)? If not → the problem is in step 1 or 2 (PDF extraction or
   the LLM dropping the term).
2. **ChromaDB Parents**: is the word in the parent's indexed text? If not,
   while it was in the JSON → bug in step 3 (chunking).
3. **ChromaDB Children**: same check on the children side.
4. **Vector search**: does the embedding model "understand" the term?
   (a low similarity score → the term is probably too specialized for
   `nomic-embed-text`, which hasn't seen that vocabulary during training).
5. **BM25 cache**: does the word survive tokenization (`tokenize_bm25`)? A
   word that's too short or part of the stopword list would be invisible
   to BM25 even if it's clearly present in the text.

**Why this tool exists:** debugging a RAG system "blindly" (only looking
at the LLM's final answer) is very inefficient, since a bad answer could
come from any of the 5 steps above. This script isolates each step to
precisely locate the root cause.

**Current limitation:** if the ChromaDB collection doesn't exist yet
(before the first `chunker.py` run), steps 2 through 5 print a generic
error message instead of a clear "ChromaDB isn't initialized yet, run
chunker.py first" message. A possible improvement, but not blocking
(diagnostic step 1 alone is already enough to point in the right direction
in that case).

---

### 3.6 Utilities (`src/utils/`)

#### `patch_section_body.py` — one-off maintenance patch

**Role:** retroactively fixes `_metadata.json` files that would have been
generated by an older version of `metadata_processor.py`, missing the
`section_body` field. It re-reads the original text from the
`_docling.json` files (step 1) and re-injects it into the `_metadata.json`
files (step 2), **without ever calling the LLM again** — so it's fast and
free of GPU compute cost.

**Main functions:**
- `split_markdown(markdown_text)`: reproduces exactly the same splitting
  logic as `metadata_processor._split_markdown` — necessary so the
  docling sections line up with the metadata sections.
- `extract_title(section_text)`: retrieves the `##` title of a block.
- `patch_file(docling_path, metadata_path, apply)`: the fix logic —
  matches each metadata section with its original text in the docling
  file, first by exact title, then by position if the title doesn't match
  (imperfect OCR, slightly different titles…).

**Why a dry-run mode by default (`--apply` required to actually apply)?**
Safety: this script modifies existing files irreversibly. The default
mode only shows what *would* change, to verify the title/position
matching looks correct before writing anything.

**Use only if necessary** — a fresh pipeline run (using the current
version of `metadata_processor.py`) never has this problem, since
`section_body` is already natively populated.

#### `custom_stopwords.txt`

Not a Python script, but a text resource consumed by `quality_analyzer.py`
(step 2b). One word per line, lines starting with `#` are ignored. Freely
editable without touching any code.

#### `hashing.py` — currently unused, see [§4](#4-legacy--unused-code).

---

### 3.7 `reset_pipeline.py`

**Role:** maintenance utility to start from a clean slate between two
runs, without having to manually delete everything from the data disk by
hand. Lets you target precisely which step(s) to reset (for example: keep
the extracted PDFs and the LLM analyses, but fully reindex ChromaDB after
changing a chunking parameter).

**Why a separate script instead of `rm -rf` by hand?**
Avoids human error (deleting the wrong folder), and lets the reset
procedure be documented and run reproducibly.

---

## 4. Legacy / unused code

The project contains a few files **not wired into the current execution
flow**. They cause no bugs (they're never imported by the active
pipeline), but are worth flagging for clarity:

| File                                          | State                          | Notes |
|------------------------------------------------|---------------------------------|-------|
| `src/1_extractors/legacy/pdf_engine.py`        | Functional, not imported        | Earlier extraction approach (PyMuPDF + Tesseract OCR), superseded by Docling in `pdf_extractor.py`. Kept as a possible fallback for very large scanned PDFs where Docling would be too slow. Moved into a dedicated `legacy/` folder to make its status unambiguous. |
| `src/1_extractors/legacy/text_cleaners.py`     | Functional, not imported        | Used only by `pdf_engine.py` above — orphaned from the active flow as well. |
| `src/utils/hashing.py`                         | Functional, not imported        | `compute_file_sha256` isn't called anywhere in the current pipeline. Kept as a small utility for a likely future need (PDF deduplication by content hash). |

Two previously-empty placeholder files (`quality_extractor.py`,
`quality_checks.py`) and an empty `4_vectorstore/` folder
(`vector_store.py`, `quality_vectorstore.py`, both 0 bytes) were removed
entirely during this review — they contained no code and were never
imported, so there was nothing to preserve.

**Recommendation followed in this revision:** legacy-but-functional code
was moved into an explicit `legacy/` subfolder with a module docstring
explaining its status, rather than deleted outright — this keeps the OCR
fallback option available without it being mistaken for part of the
active pipeline. Pure dead weight (empty files) was removed; Git history
preserves them if ever needed.

---

## 5. Known bugs fixed during this review

In addition to the bugs already fixed in earlier iterations of this
project (still flagged in the code as `FIX N` / `BUGFIX` comments — search
for these markers to find them with full context), this review found and
fixed the following:

### 5.1 Missing citation format in the LLM prompt (`rag_query.py`)

The system prompt sent to the LLM instructed it to cite sources but the
citation format itself had been lost, leaving an empty instruction:
`"Every factual claim MUST cite its exact source using this format: ."`
Since `build_context()` numbers every excerpt as `[SOURCE rank/N]`, the
LLM had no actual format to follow, making citations inconsistent or
absent in practice.

**Fix:** the format was restored: `"...using this format: [SOURCE N],
where N is the source number shown in the excerpts below."`

### 5.2 Wrong relative path depth in `reset_pipeline.py`

The script computed the project root as
`Path(__file__).resolve().parents[1]` to import `config.py`. Since
`reset_pipeline.py` lives at the project root (the same level as
`config.py`), this pointed one directory too high, which would have made
`from config import Config` fail (or silently import an unrelated
`config` module) as soon as the script was run from a different working
directory than expected.

**Fix:** changed to `parents[0]` (i.e. the script's own directory).

### 5.3 Dead branch in `chunker.py`'s section text resolution

`process_golden_json()` looked for a section's full text via
`section.get("text_markdown") or section.get("section_body") or
section.get("section_summary", "")`. The `SectionAnalysis` schema
produced by `metadata_processor.py` never has a `text_markdown` key (that
field only exists at the whole-document level, in the Docling JSON) — so
this branch could never match and was silently dead code that suggested a
data source that doesn't exist.

**Fix:** removed the unreachable `text_markdown` branch; the fallback is
now `section_body` (the real, full section text) then `section_summary`
(a one-sentence fallback for data predating the `section_body` fix).

### 5.4 Hard-coded, machine-specific paths

`config.py` hard-coded `~/PycharmProjects/RAG_Reglementaire` and
`/mnt/RAG_SSD/RAG_Reglementaire`; `rag_query.py` hard-coded
`/mnt/RAG_SSD/models/ms-marco-MiniLM-L-6-v2` for the cross-encoder model.
None of these paths exist on a fresh clone of the repository.

**Fix:** both are now driven by environment variables (`RAG_CODE_DIR`,
`RAG_DATA_DIR`, `RAG_CROSS_ENCODER_PATH`) with sensible defaults — the
code directory defaults to wherever the repo was cloned, the data
directory defaults to `<repo>/data`, and the cross-encoder defaults to
its public Hugging Face Hub id (`cross-encoder/ms-marco-MiniLM-L-6-v2`),
which `sentence-transformers` downloads and caches automatically. Ollama's
base URL (`OLLAMA_BASE_URL`) was similarly made overridable, in case
Ollama runs on a different host than the pipeline scripts.

### 5.5 Leftover debugging comment

`pdf_extractor.py` contained a stray comment left over from an earlier
debugging session and never cleaned up, roughly translating to "ADD THIS
LINE TO FIX THE ERROR:". The line itself (`output_dir.mkdir(...)`) was
correct and necessary — only the comment was noise.

**Fix:** comment removed, code kept.

### 5.6 Unused imports

- `src/3_chunkers/quality_chunker.py` imported `time` without ever using
  it.
- `src/5_query/rag_exporters.py` imported `python-docx`
  (`Document`, `WD_ALIGN_PARAGRAPH`, `Inches`/`Pt`/`RGBColor`) without any
  of it being used anywhere in the file — apparently a leftover from an
  abandoned DOCX export feature. `python-docx` was also removed from
  `pyproject.toml`'s dependency list as a result.

**Fix:** both sets of imports were removed.

---

## 6. Possible alternatives (project-wide overview)

Beyond the alternatives detailed script by script above, here are the
broader architectural alternatives for this type of project:

| Current building block | Alternative | Trade-off |
|---|---|---|
| Docling (PDF extraction) | PyMuPDF + Tesseract OCR | Faster/lighter, but loses layout understanding |
| Local LLM via Ollama | Cloud API (OpenAI, Anthropic, Mistral) | Better raw quality, but data sent externally + per-call cost |
| `instructor` + Pydantic | Manual JSON parsing | Simpler-looking, far more fragile in practice |
| ChromaDB | Qdrant, Weaviate, FAISS, pgvector | ChromaDB is the simplest to deploy locally with no separate server; the others offer more features at scale (clustering, sharding) |
| BM25 + vector + RRF | LangChain/LlamaIndex all-in-one retrievers | Less code to maintain, but less fine-grained control and a third-party framework dependency |
| Separate-scripts architecture (files on disk) | Orchestrated pipeline (Airflow, Prefect, Dagster) | Useful if the document volume grows very large or regular automated scheduling is needed; overkill for the current single-user use case |

---

## 7. Glossary

- **RAG (Retrieval-Augmented Generation)**: a technique consisting of
  *retrieving* relevant excerpts from a document base before *generating*
  an answer with an LLM, so the answer is grounded in real facts rather
  than only the model's "memory".
- **Embedding**: a numerical representation (vector) of a text's meaning.
  Two texts with similar meaning have vectors close together in this
  space.
- **Chunk**: a fragment of text, small enough to be efficiently indexed
  and searched.
- **Parent-Document Retrieval (PDR)**: searching with small fragments
  (children) but answering with the full document they came from
  (parent), to combine search precision with rich context.
- **BM25**: a keyword search algorithm (statistical relevance computation
  based on term frequency), with no understanding of meaning — the
  evolved equivalent of a "Ctrl+F".
- **Cross-encoder**: a model that takes a (question, excerpt) pair and
  returns a relevance score — more precise than plain vector similarity
  because it "reads" both texts together, but slower (so used only on a
  small set of candidates, as a final step).
- **RRF (Reciprocal Rank Fusion)**: a method to combine several rankings
  (e.g. BM25 and vector) into one, based only on each result's rank in
  each list, without having to compare scores on incompatible scales.
- **Ollama**: a tool for running LLMs (and embedding models) locally on
  your own machine, exposed via an HTTP API compatible with the Python
  `openai` client.
- **Golden Data**: in this project, refers to the `*_clean.json` files —
  the final, cleaned, validated version of the extracted metadata, used
  as the single source of truth for the chunking/indexing step.
