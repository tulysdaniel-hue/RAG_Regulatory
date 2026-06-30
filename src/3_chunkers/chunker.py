#!/usr/bin/env python3
"""
chunker.py - Pipeline step 3: chunking + ChromaDB indexing.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
This script reads the `*_clean.json` files ("Golden Data", step 2b
output), and for each section of each document:
  1. Creates a "PARENT": a copy of the FULL text of the section, stored in
     ChromaDB without being split any further.
  2. Splits that same text into several small fragments ("CHILDREN") of
     ~800 characters with a slight overlap, and computes an embedding
     vector for each one via Ollama.
  3. Stores parents and children in two separate ChromaDB "collections".

WHY TWO LEVELS (PARENT + CHILDREN)? -- Parent-Document Retrieval (PDR)
-----------------------------------------------------------------------------------
Imagine a library where you search for a book using a one-page summary
card per PAGE rather than per whole book: you easily find the right page
(the search is precise), but by reading ONLY that page you risk missing
context given by the neighboring pages.

That's exactly the trade-off here:
  - CHILDREN (small fragments) are what we use to SEARCH -- the shorter
    and more focused a text is, the more precise the search (both vector
    and keyword) becomes;
  - but at ANSWER time, we don't hand the LLM the small fragment that
    matched: we go back up to the PARENT (the whole section) so it has
    all the necessary context, not just an isolated sentence.

It's step 5 (`rag_engine.py`, the `fetch_parents` function) that performs
this "matched child -> parent returned to the LLM" substitution.

HOW TO RUN THIS SCRIPT:
-----------------------------
    python src/3_chunkers/chunker.py             # incremental mode (resumes where it left off)
    python src/3_chunkers/chunker.py --reset      # starts from scratch, reindexes everything

Prerequisite: Ollama must be running (`ollama serve`) with the
"nomic-embed-text" model already downloaded (`ollama pull nomic-embed-text`).
"""

import logging
import sys

# WARNING: configure logging BEFORE chromadb/langchain:
# ChromaDB and LangChain install their own handler on the root logger as
# soon as they're imported. Without `force=True`, our basicConfig call
# would be ignored and those libraries' format (with date/time) would win.
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s',
    force=True,
)

import json
import os
import time
import hashlib
import argparse
from pathlib import Path
from typing import Optional, List, Dict

import requests
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Add the project root to PATH so config.py can be imported
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import Config

logger = logging.getLogger(__name__)

# ════════════════════════════════════════════════════════════════
#  CHUNKER PARAMETERS
# ════════════════════════════════════════════════════════════════

# ── LangChain Text Splitter (Child Chunks) ──────────────────────
# Sizes are in characters for LangChain.
# 800 characters ≈ 200 tokens (a good size for semantic search)
# For a beginner: "overlap" means the end of one chunk and the start of
# the next chunk share 150 characters in common. Without overlap, an
# important sentence cut exactly at the boundary between two chunks could
# lose its meaning in both fragments.
CHILD_CHUNK_SIZE = 800
CHILD_CHUNK_OVERLAP = 150

# ── Ollama embeddings ────────────────────────────────────────────
# For a beginner: an "embedding" is a list of numbers (a vector) that
# represents the MEANING of a text. Two texts with similar meaning have
# vectors that are close together in this space -- this is what enables
# "semantic" search (by meaning) rather than just exact keyword matching.
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/api")
OLLAMA_URL = f"{OLLAMA_BASE_URL}/embeddings"
EMBED_MODEL = "nomic-embed-text"
EMBED_TIMEOUT = 90
BATCH_SIZE = 60  # number of documents sent to ChromaDB in a single upsert call

# ── ChromaDB collections ────────────────────────────────────────
# For a beginner: a ChromaDB "collection" is the equivalent of a table in
# a classic database. There are two: one for parents (full sections), one
# for children (small, searchable fragments).
CHILD_COLLECTION = "rag_documents_child"
PARENT_COLLECTION = "rag_documents_parent"
CHUNK_CHECKPOINT = Config.CHROMA_DB_DIR / ".chunk_checkpoint.json"


# ════════════════════════════════════════════════════════════════
#  CHECKPOINT & UTILITIES
# ════════════════════════════════════════════════════════════════
def load_chunk_checkpoint() -> set:
    """
    Loads the list of already-indexed Golden files from a small JSON
    "checkpoint" file on disk.

    For a beginner -- what is this mechanism for?
    Indexing hundreds of documents can take a while (every fragment must
    be sent to Ollama to compute its embedding). If the script is
    interrupted (crash, network outage, Ctrl+C) after processing 50 out of
    100 documents, we don't want to start over from zero on the next run.
    This "checkpoint" simply remembers which files have already been
    processed successfully, so they can be skipped on a restart.

    Returns an empty `set` if the file doesn't exist yet or is corrupted
    (JSON read error) -- in the latter case, a warning is logged and we
    fall back to a full reindex rather than crashing the script.
    """
    if CHUNK_CHECKPOINT.exists():
        try:
            data = json.loads(CHUNK_CHECKPOINT.read_text(encoding="utf-8"))
            return set(data.get("indexed", []))
        except Exception as exc:
            logger.warning(f"Corrupted checkpoint ({exc}) -- full reindex.")
    return set()


def save_chunk_checkpoint(indexed: set):
    """
    Saves the list of already-indexed Golden files to disk, so a future
    run of the script can skip them (see `load_chunk_checkpoint` above).

    Called after EVERY successfully processed file (not just at the end
    of the script) -- this way, even if the script stops abruptly midway
    through processing, all the work already done up to that point is
    properly saved.
    """
    CHUNK_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    CHUNK_CHECKPOINT.write_text(
        json.dumps({"indexed": sorted(list(indexed))}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def make_chunk_id(filename: str, prefix: str, section_idx: int, child_idx: int = 0) -> str:
    """
    Generates a unique and STABLE identifier for a ChromaDB chunk.

    For a beginner -- why "stable" matters:
    The identifier is computed from a hash (SHA-256) of the file name and
    the section/chunk indices -- NOT a random number. This means that
    re-running this script on EXACTLY the same document produces EXACTLY
    the same identifiers. Combined with `collection.upsert(...)` (which
    "inserts or updates" depending on whether the ID already exists), this
    avoids creating duplicates in the database on every reindex of the
    same content.
    """
    raw = f"{filename}::{prefix}_{section_idx:03d}_{child_idx:03d}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def safe_xml(text: str) -> str:
    """
    Strips the NUL character (`\\x00`), which can crash some XML/database
    parsers downstream if this text is ever reused in a DOCX export or
    another format sensitive to this character.
    """
    return text.replace("\x00", "")


# ════════════════════════════════════════════════════════════════
#  EMBEDDING & CHROMA
# ════════════════════════════════════════════════════════════════
def embed_text(text: str, max_retries: int = 3) -> Optional[list]:
    """
    Asks Ollama to compute the embedding (numerical vector) of a text.

    For a beginner -- why an exponential backoff retry system?
    A network call (even locally to Ollama) can occasionally fail:
    timeout, temporary overload of the Ollama server already processing
    another request... Rather than giving up immediately, we retry
    several times, waiting progressively longer between attempts
    (`(2 ** attempt) * 2` seconds: 2s, 4s, 8s) -- the same principle as in
    `metadata_processor.py` for LLM calls.

    Returns `None` if every attempt fails (instead of raising an
    exception) -- the calling code (`process_golden_json`) handles this
    case by counting the chunk as an "embedding failure" and continuing
    with the rest, rather than stopping the whole document's processing.
    """
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={"model": EMBED_MODEL, "prompt": text},
                timeout=EMBED_TIMEOUT,
            )
            if resp.status_code == 200:
                embedding = resp.json().get("embedding")
                if embedding:
                    return embedding
                logger.warning(f"Ollama response without an embedding (attempt {attempt + 1}/{max_retries}).")
            else:
                logger.warning(
                    f"Ollama embed HTTP {resp.status_code} (attempt {attempt + 1}/{max_retries})."
                )
        except requests.exceptions.Timeout:
            logger.warning(f"Ollama embedding timeout (attempt {attempt + 1}/{max_retries}).")
        except Exception as exc:
            logger.warning(f"Embedding error (attempt {attempt + 1}/{max_retries}): {exc}")
        time.sleep((2 ** attempt) * 2)
    logger.error(f"Embedding permanently failed after {max_retries} attempts.")
    return None


def get_chroma_collections(reset: bool = False):
    """
    Opens (or creates, if they don't exist) the two ChromaDB collections
    used throughout the project: the "parent" collection and the "child"
    collection (see the module docstring above).

    Parameter:
        reset: if True, DELETES the two existing collections first before
               recreating them empty -- useful to start from a clean
               database after changing a chunking parameter (e.g. changing
               `CHILD_CHUNK_SIZE` makes old chunks inconsistent with new
               ones).

    For a beginner -- `chromadb.PersistentClient(path=...)`:
    "Persistent" means the database is saved to disk (not just in
    memory) -- it survives the script stopping and will still be there on
    the next run, without needing to start a separate ChromaDB server.

    `metadata={"hnsw:space": "cosine"}` on the child collection configures
    the vector search algorithm (HNSW) to use "cosine similarity" -- the
    standard measure for comparing text embeddings (it compares the
    direction of vectors, not their length).
    """
    client = chromadb.PersistentClient(path=str(Config.CHROMA_DB_DIR))
    if reset:
        for name in [CHILD_COLLECTION, PARENT_COLLECTION]:
            try:
                client.delete_collection(name)
                logger.info(f"ChromaDB collection deleted: {name}")
            except Exception as exc:
                logger.warning(f"Could not delete collection {name}: {exc}")

    child_col = client.get_or_create_collection(
        name=CHILD_COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    parent_col = client.get_or_create_collection(name=PARENT_COLLECTION)
    return child_col, parent_col


# ════════════════════════════════════════════════════════════════
#  METADATA
# ════════════════════════════════════════════════════════════════
def build_metadata(source_file: str, global_meta: dict, section: dict,
                   chunk_type: str, parent_id: str = "") -> dict:
    """
    Merges the document's global metadata (regulator, type, year) and the
    section's local metadata (tags, keywords) into a single flat
    dictionary.

    For a beginner -- why convert lists to strings?
    `meta["semantic_tags"] = ", ".join(tags)` turns a Python list
    `["risk", "credit", "Basel III"]` into a simple string
    `"risk, credit, Basel III"`. This is a ChromaDB CONSTRAINT: a
    document's metadata values can only be simple types (text, number,
    boolean) -- never a list or a nested dictionary. We therefore
    "flatten" lists into a single comma-separated string, which can always
    be split back later with `.split(", ")` if needed.

    Parameters:
        source_file  : name of the original source PDF.
        global_meta  : dict of the document's global metadata (from
                        `GlobalMetadata` in step 2a).
        section      : dict of the relevant section (from
                        `SectionAnalysis` in step 2a, after cleanup in
                        step 2b).
        chunk_type   : `"parent"` or `"child"` -- used to filter/distinguish
                        the two chunk types if needed.
        parent_id    : children only -- the ID of the associated parent,
                        so it can be retrieved during the PDR fetch (step 5).
    """
    meta = {
        "source_file": source_file,
        "chunk_type": chunk_type,
        "section_title": section.get("section_title", "")[:100],  # Truncated for Chroma
        "regulator": global_meta.get("regulator", ""),
        "document_type": global_meta.get("document_type", "")
    }

    if "reference_year" in global_meta:
        meta["reference_year"] = global_meta["reference_year"]

    # Inject the section's keywords
    tags = section.get("semantic_tags", [])
    keywords = section.get("technical_keywords", [])

    meta["semantic_tags"] = ", ".join(tags) if isinstance(tags, list) else str(tags)
    meta["technical_keywords"] = ", ".join(keywords) if isinstance(keywords, list) else str(keywords)

    if chunk_type == "child":
        meta["parent_id"] = parent_id

    return meta


# ════════════════════════════════════════════════════════════════
#  INDEXING LOGIC
# ════════════════════════════════════════════════════════════════
def process_golden_json(json_path: Path, child_col, parent_col, splitter) -> Dict:
    """
    Processes ONE Golden file (`*_clean.json`): generates parents and
    children, computes their embeddings, and inserts them into ChromaDB.

    Walkthrough (for a beginner), for each section of the document:
      1. Retrieves the section's full text (priority: the document's full
         text > `section_body` > one-sentence summary -- see the FIX 1
         comment further down).
      2. Creates the PARENT: a single large chunk = the full section.
      3. Splits that text into several CHILDREN with LangChain.
      4. For each child: builds a context-enriched text (document +
         section + keywords + content), sends it to Ollama to get its
         embedding, then stores it with its metadata.
      5. Inserts everything in batches into ChromaDB rather than one at a
         time.

    Returns a stats dict `{parents, children, skipped}` for the reporting
    printed by `main()`.
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    source_file = data.get("source_file", json_path.name)
    global_meta = data.get("global_metadata", {})
    sections = data.get("sections", [])

    logger.info(f"      Source file          : {source_file}")
    logger.info(f"      Regulator / type     : {global_meta.get('regulator', '?')} / "
                f"{global_meta.get('document_type', '?')} (year {global_meta.get('reference_year', '?')})")
    logger.info(f"      Sections to index    : {len(sections)}")

    p_ids, p_docs, p_metas = [], [], []
    c_ids, c_docs, c_metas, c_embs = [], [], [], []

    skipped = 0
    empty_sections = 0
    total_chars = 0

    for s_idx, section in enumerate(sections):
        title = section.get("section_title", "")

        # Full section text for the parent (PDR).
        # Priority: section_body (full raw text, set by metadata_processor.py's
        # FIX 1) > section_summary (one-sentence fallback for older data
        # that predates that fix). An empty parent would starve the LLM of
        # context during the PDR fetch.
        full_text = (
            section.get("section_body")
            or section.get("section_summary", "")
        )
        # Children are split from the full text.
        # The summary remains available as a separate metadata field.
        child_source = full_text

        if not child_source.strip():
            empty_sections += 1
            continue

        total_chars += len(child_source)

        # 1. Parent processing -- stores the full text for the PDR fetch
        parent_id = make_chunk_id(source_file, "parent", s_idx)
        parent_text = f"# {title}\n\n{full_text}"

        p_ids.append(parent_id)
        p_docs.append(safe_xml(parent_text))
        p_metas.append(build_metadata(source_file, global_meta, section, "parent"))

        # 2. Children processing (LangChain Splitter) -- splits the full text
        child_texts = splitter.split_text(child_source)

        for c_idx, child_text in enumerate(child_texts):
            child_id = make_chunk_id(source_file, "child", s_idx, c_idx)

            # Enrich the context sent for embedding.
            # For a beginner: we don't send ONLY the fragment's raw text
            # to the embedding model -- we prepend a header (document,
            # section, keywords). This gives the embedding model a bit of
            # extra context to better "understand" what this fragment is
            # about, even though it's short and isolated from its source
            # document.
            tags_str = ", ".join(section.get('technical_keywords', []))
            embed_context = (
                f"Document: {global_meta.get('document_type', '')} - {global_meta.get('regulator', '')}\n"
                f"Section: {title}\n"
                f"Keywords: {tags_str}\n"
                f"Content:\n{child_text}"
            )

            emb = embed_text(embed_context)
            if emb is None:
                skipped += 1
                continue

            c_ids.append(child_id)
            # ─────────────────────────────────────────────────────────────
            # FIX 6: we append a structural footer to the document stored
            # in ChromaDB so BM25 sees the same tags as the vector path.
            # Without this, BM25 only indexes the raw text and misses the
            # acronyms/technical terms that only appear in the section's
            # metadata.
            # In PDR mode (the default mode), the parent replaces the
            # child before being sent to the LLM, so this footer never
            # reaches generation -- it's only used for retrieval.
            # ─────────────────────────────────────────────────────────────
            semantic_str = ", ".join(section.get('semantic_tags', []))
            meta_footer = (
                f"\n\n[section: {title}]"
                f"\n[regulator: {global_meta.get('regulator', '')}]"
                f"\n[type: {global_meta.get('document_type', '')}]"
                f"\n[keywords: {tags_str}]"
                f"\n[tags: {semantic_str}]"
            )
            c_docs.append(safe_xml(child_text + meta_footer))
            c_metas.append(build_metadata(source_file, global_meta, section, "child", parent_id))
            c_embs.append(emb)

    avg_children = len(c_ids) / max(len(p_ids), 1)
    logger.info(f"      Text processed        : {total_chars:,} characters")
    logger.info(f"      Parents generated      : {len(p_ids)} "
                f"(empty sections skipped: {empty_sections})")
    logger.info(f"      Children embedded      : {len(c_ids)} "
                f"(avg. {avg_children:.1f} children/parent, "
                f"{skipped} embedding failure(s))")

    # 3. Batched upsert
    n_batches_p = (len(p_ids) + BATCH_SIZE - 1) // BATCH_SIZE
    for b_idx, start in enumerate(range(0, len(p_ids), BATCH_SIZE), 1):
        parent_col.upsert(
            ids=p_ids[start:start + BATCH_SIZE],
            documents=p_docs[start:start + BATCH_SIZE],
            metadatas=p_metas[start:start + BATCH_SIZE],
        )
        logger.info(f"      Parent upsert         : batch {b_idx}/{n_batches_p} "
                    f"({min(BATCH_SIZE, len(p_ids) - start)} docs)")

    n_batches_c = (len(c_ids) + BATCH_SIZE - 1) // BATCH_SIZE
    for b_idx, start in enumerate(range(0, len(c_ids), BATCH_SIZE), 1):
        child_col.upsert(
            ids=c_ids[start:start + BATCH_SIZE],
            embeddings=c_embs[start:start + BATCH_SIZE],
            documents=c_docs[start:start + BATCH_SIZE],
            metadatas=c_metas[start:start + BATCH_SIZE],
        )
        logger.info(f"      Child upsert          : batch {b_idx}/{n_batches_c} "
                    f"({min(BATCH_SIZE, len(c_ids) - start)} docs)")

    return {"parents": len(p_ids), "children": len(c_ids), "skipped": skipped}


# ════════════════════════════════════════════════════════════════
#  MAIN EXECUTOR
# ════════════════════════════════════════════════════════════════
def main():
    """
    Script entry point: indexes all Golden files not yet processed
    (incremental mode), or reindexes EVERYTHING if `--reset` is passed.

    Command-line arguments:
        --reset : deletes the existing ChromaDB collections and the
                  checkpoint, then reindexes absolutely everything from
                  scratch. Use this after changing a chunking parameter
                  (CHILD_CHUNK_SIZE, etc.) or if the database seems
                  corrupted.

    Without `--reset`, the script uses the checkpoint (see
    `load_chunk_checkpoint`) to process ONLY the Golden files not yet
    indexed -- useful for adding new documents without recomputing
    everything.
    """
    parser = argparse.ArgumentParser(description="Golden Data RAG Chunker")
    parser.add_argument("--reset", action="store_true", help="Reset ChromaDB and reindex everything")
    args = parser.parse_args()

    Config.create_directories()

    golden_dir = Config.GOLDEN_DATA_DIR
    json_files = sorted(golden_dir.glob("*.json"))

    print("+- Step 3: Chunking + ChromaDB indexing -------------------")
    print(f"| Golden folder          : {golden_dir}")
    print(f"| ChromaDB               : {Config.CHROMA_DB_DIR}")
    print(f"| Embedding              : {EMBED_MODEL} via {OLLAMA_URL}")
    print(f"| Child chunk size       : {CHILD_CHUNK_SIZE} chars (overlap {CHILD_CHUNK_OVERLAP})")
    print(f"| Batch upsert           : {BATCH_SIZE}")
    print(f"| Mode                   : {'RESET (full reindex)' if args.reset else 'incremental (checkpoint)'}")

    if not json_files:
        print(f"| No file found in {golden_dir}")
        print("+------------------------------------------------------------")
        sys.exit(1)

    child_col, parent_col = get_chroma_collections(reset=args.reset)
    print(f"| Collections opened     : parent={parent_col.count()} docs, "
          f"child={child_col.count()} docs (before indexing)")

    already_indexed = set() if args.reset else load_chunk_checkpoint()
    todo = [jf for jf in json_files if jf.name not in already_indexed]

    print(f"| Golden files detected  : {len(json_files)} file(s)")
    print(f"| Already indexed        : {len(already_indexed)} (checkpoint)")
    print(f"| To index now           : {len(todo)}")

    if not todo:
        print("| Everything is already up to date, nothing to do.")
        print("+------------------------------------------------------------")
        return

    # Initialize the LangChain splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_CHUNK_SIZE,
        chunk_overlap=CHILD_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    t0 = time.time()
    tot_p, tot_c, tot_skip = 0, 0, 0

    for i, jf in enumerate(todo, 1):
        t_file = time.time()
        size_ko = jf.stat().st_size / 1024
        print(f"| [{i}/{len(todo)}] {jf.name} ({size_ko:.1f} KB)")
        stats = process_golden_json(jf, child_col, parent_col, text_splitter)

        tot_p += stats["parents"]
        tot_c += stats["children"]
        tot_skip += stats["skipped"]

        if stats["children"] > 0:
            already_indexed.add(jf.name)
            save_chunk_checkpoint(already_indexed)
            print(f"|      Indexed in {time.time() - t_file:.0f}s "
                  f"(+{stats['parents']} parents / +{stats['children']} children, "
                  f"checkpoint saved)")
        else:
            print("|      WARNING: no child indexed (file skipped from checkpoint)")

    elapsed = time.time() - t0
    print("| " + "=" * 56)
    print(f"| Indexing complete in {elapsed:.0f}s "
          f"(avg. {elapsed / len(todo):.1f}s/file)")
    print(f"|    Parents indexed         : +{tot_p}  (collection total: {parent_col.count()})")
    print(f"|    Children indexed        : +{tot_c}  (collection total: {child_col.count()})")
    print(f"|    Embedding failures      : {tot_skip}")
    print("+------------------------------------------------------------")


if __name__ == "__main__":
    main()
