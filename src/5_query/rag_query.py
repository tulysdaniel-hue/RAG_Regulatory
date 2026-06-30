#!/usr/bin/env python3
"""
rag_query.py - Pipeline step 5: command-line entry point.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
This is the script you run to ASK A QUESTION to the RAG system. It
doesn't contain the search logic itself (that lives in `rag_engine.py`)
-- its job is to ORCHESTRATE:
  1. read the question and the optional filters passed on the command line;
  2. detect the available hardware and prepare the search engine;
  3. connect to ChromaDB;
  4. call the engine to find the best excerpts;
  5. build a prompt with those excerpts and send it to the LLM;
  6. save the result to a browsable HTML page.

This is the classic "business logic" (rag_engine.py) / "user entry point"
(rag_query.py) separation: one could very well build a web interface or
an API that calls `rag_engine.py` directly without ever going through
this script -- this is just ONE way among others to use the engine.

HOW TO RUN THIS SCRIPT:
-----------------------------
    python src/5_query/rag_query.py "What are the AnaCredit reporting obligations?"
    python src/5_query/rag_query.py "Question" --regulator ECB --doc-type Manual --year 2023
    python src/5_query/rag_query.py "Question" --no-pdr     # disable Parent-Document Retrieval

Prerequisite: `chunker.py` (step 3) must have already run at least once,
so the ChromaDB collections exist and contain data.
"""
import logging
import sys

# WARNING: configure logging BEFORE chromadb / rag_engine (which loads
# torch, sentence_transformers): these libraries install their own
# handler on the root logger as soon as they're imported. Without
# `force=True`, our basicConfig call would be ignored and their format
# (with date/time) would win over every console message.
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s',
    force=True,
)

import argparse
import os
from pathlib import Path
from datetime import datetime
import hashlib
import chromadb

# Relative imports
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import Config
from rag_engine import detect_hardware, RAGEngine
import rag_exporters

# Local path to the cross-encoder reranking model. Can be overridden with
# the RAG_CROSS_ENCODER_PATH environment variable; if unset, falls back to
# downloading/caching the model from the Hugging Face Hub under the
# sentence-transformers namespace (no local-only requirement).
CROSS_ENCODER_LOCAL = os.environ.get(
    "RAG_CROSS_ENCODER_PATH", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
CHILD_COLLECTION = "rag_documents_child"
PARENT_COLLECTION = "rag_documents_parent"


def build_context(selected: list, pdr_active: bool) -> tuple:
    """
    Assembles the excerpts selected by the engine into a single, numbered
    block of text, ready to be inserted into the prompt sent to the LLM.

    For a beginner -- why number the sources (`[SOURCE 1/N]`)?
    The prompt sent to the LLM (see `main()`) explicitly asks it to CITE
    its source for every claim. By giving each excerpt a clearly visible
    number and origin (file name + section title) right before its text,
    we make it much easier for the LLM to produce precise, verifiable
    citations.

    Returns a tuple `(full_context_text, details_list)`:
      - the full text is what gets inserted into the prompt;
      - the details list (one dict per source, with every score and piece
        of metadata) is used only to generate the final HTML report
        (`rag_exporters.save_html`) -- it is never sent to the LLM.
    """
    # ─────────────────────────────────────────────────────────────────
    # BUGFIX: the previous version duplicated the 1st source at the end
    # of the list as soon as len(selected) > 2 (`selected[:] +
    # [selected[0]]`), with no comment or justification. Real side
    # effect: the top-ranked source appeared twice in the prompt sent to
    # the LLM (e.g. numbered both [SOURCE 1/7] and [SOURCE 7/7]),
    # inflating the token count and risking a duplicate citation in the
    # answer. We now use the selected list directly, with no extra copy.
    # ─────────────────────────────────────────────────────────────────
    ordered = selected
    context_parts, chunks_detail = [], []

    for rank, b in enumerate(ordered, 1):
        m = b["meta"]
        header = f"[SOURCE {rank}/{len(ordered)}] File: {m.get('source_file')} | Section: {m.get('section_title')}"
        context_parts.append(f"{header}\n{b['doc']}")

    for b in selected:
        chunks_detail.append({
            "source_file": b["meta"].get("source_file", ""),
            "section_title": b["meta"].get("section_title", ""),
            "regulator": b["meta"].get("regulator", ""),
            "document_type": b["meta"].get("document_type", ""),
            "reference_year": b["meta"].get("reference_year", ""),
            "semantic_tags": b["meta"].get("semantic_tags", ""),
            "technical_keywords": b["meta"].get("technical_keywords", ""),
            "score_ce": b["score_ce"],
            "score_vec": b["score_vec"],
            "score_bm25": b["score_bm25"],
            "text": b["doc"],
            "pdr_active": pdr_active,
            # FR->EN translation traceability
            "query_lang": b.get("query_lang", "en"),
            "query_translated": b.get("query_translated", False),
            "query_en": b.get("query_en", ""),
        })
    return "\n\n---\n\n".join(context_parts), chunks_detail


def main():
    """
    Script entry point: parses arguments, runs the hybrid search,
    generates the answer, saves an HTML session.

    Command-line arguments:
        question     : the question to ask (can contain spaces without
                        quotes thanks to `nargs="*"`, which collects every
                        remaining word into a list, later joined with
                        `" ".join(args.question)`).
        --regulator  : optional filter on the regulator (e.g. "ECB", "ACPR").
        --doc-type   : optional filter on the document type.
        --year       : optional filter on the reference year.
        --no-pdr     : disables Parent-Document Retrieval -- search will
                        use the children's text directly, without going
                        back up to the parent's full text. Useful for
                        comparing both approaches, or for shorter/more
                        targeted answers.

    The full walkthrough (steps 5a to 5f) is printed to the console with
    detailed timings at each sub-step -- see section 3.5 of
    `DOCUMENTATION.md` at the project root for details on each step.
    """
    parser = argparse.ArgumentParser(description="RAG Réglementaire Query Engine")
    parser.add_argument("question", nargs="*", help="The question to ask")
    parser.add_argument("--regulator", type=str, default="", help="Filter: ECB, ACPR, etc.")
    parser.add_argument("--doc-type", type=str, default="", help="Filter: Manual, Guideline, etc.")
    parser.add_argument("--year", type=str, default="", help="Filter by year")
    parser.add_argument("--no-pdr", action="store_true", help="Disable Parent-Document Retrieval")
    args = parser.parse_args()

    question = " ".join(args.question).strip()
    if not question:
        print("Please ask a question.")
        return

    print("+- Step 5: RAG query ---------------------------------------")
    print(f"| Question               : \"{question}\"")
    print(f"| Length                 : {len(question)} characters")
    if args.regulator: print(f"| Regulator filter       : {args.regulator}")
    if args.doc_type:  print(f"| Document type filter   : {args.doc_type}")
    if args.year:      print(f"| Year filter            : {args.year}")
    print(f"| PDR mode               : {'disabled' if args.no_pdr else 'enabled (parent retrieval)'}")

    print(f"| -> Step 5a/5: hardware detection...")
    t0 = datetime.now()
    hw = detect_hardware()
    print(f"|   Profile selected     : {hw.profile_name} (device={hw.device})")
    print(f"|   Generation model     : {hw.generation_model}")
    print(f"|   Embedding model      : {hw.embed_model}")
    print(f"|   Vector candidates    : {hw.vector_candidates}  |  Expansions: {hw.n_expansions}")

    print(f"| -> Step 5b/5: loading RAGEngine + cross-encoder ({CROSS_ENCODER_LOCAL})...")
    engine = RAGEngine(hw, CROSS_ENCODER_LOCAL)
    print(f"|   Engine ready in {(datetime.now() - t0).total_seconds():.1f}s.")

    print(f"| -> Step 5c/5: connecting to ChromaDB ({Config.CHROMA_DB_DIR})...")
    client = chromadb.PersistentClient(path=str(Config.CHROMA_DB_DIR))
    child_col = client.get_collection(CHILD_COLLECTION)
    parent_col = client.get_collection(PARENT_COLLECTION) if not args.no_pdr else None
    print(f"|   Child collection     : {CHILD_COLLECTION}  ->  {child_col.count()} chunk(s)")
    if parent_col is not None:
        print(f"|   Parent collection    : {PARENT_COLLECTION}  ->  {parent_col.count()} section(s)")
    else:
        print(f"|   Parent collection    : (disabled via --no-pdr)")

    # ChromaDB filters
    conditions = []
    if args.regulator: conditions.append({"regulator": {"$eq": args.regulator}})
    if args.doc_type: conditions.append({"document_type": {"$eq": args.doc_type}})
    if args.year:
        # ─────────────────────────────────────────────────────────────
        # BUGFIX: `reference_year` is stored as an integer in ChromaDB
        # (per the Pydantic schema GlobalMetadata.reference_year:
        # Optional[int], propagated as-is by chunker.build_metadata).
        # argparse always provides `args.year` as a string -- a `$eq`
        # comparing str vs int NEVER matches in ChromaDB, even when the
        # requested year genuinely exists in the metadata. We therefore
        # explicitly convert it before building the filter.
        # ─────────────────────────────────────────────────────────────
        try:
            year_value = int(args.year)
        except ValueError:
            print(f"| WARNING: --year must be an integer (got: {args.year!r}) -- filter ignored.")
            year_value = None
        if year_value is not None:
            conditions.append({"reference_year": {"$eq": year_value}})

    where_filter = conditions[0] if len(conditions) == 1 else {"$and": conditions} if conditions else None
    if where_filter:
        print(f"|   `where` filter       : {where_filter}")
    else:
        print(f"|   `where` filter       : (none -- searching the whole corpus)")

    print(f"| -> Step 5d/5: building/reloading the BM25 index...")
    t_bm25 = datetime.now()
    bm25, all_ids, all_docs = engine.build_bm25(child_col, Config.CHROMA_DB_DIR.parent / "bm25_cache.pkl")
    print(f"|   BM25 ready on {len(all_ids)} documents "
          f"in {(datetime.now() - t_bm25).total_seconds():.1f}s.")

    print(f"| -> Step 5e/5: hybrid retrieval (vector + BM25 + RRF + reranking)...")
    t_search = datetime.now()
    selected = engine.retrieve(question, child_col, bm25, all_ids, all_docs, n_results=6, min_score=0.15,
                               where=where_filter)
    selected, pdr_active = engine.fetch_parents(parent_col, selected)
    print(f"|   {len(selected)} excerpt(s) retained in {(datetime.now() - t_search).total_seconds():.1f}s "
          f"(PDR effective: {'yes' if pdr_active else 'no'})")

    if not selected:
        print("| No source found matching these criteria.")
        print("+------------------------------------------------------------")
        return

    # Display the retained sources
    for rank, b in enumerate(selected, 1):
        m = b["meta"]
        print(f"|     [{rank}] CE={b['score_ce']:+.3f} vec={b['score_vec']:.4f} "
              f"bm25={b['score_bm25']:.4f}  |  {m.get('source_file', '?')} "
              f"S {(m.get('section_title') or '?')[:60]}")

    excerpts_full, chunks_detail = build_context(selected, pdr_active)
    print(f"|   Context assembled    : {len(excerpts_full):,} characters "
          f"({len(chunks_detail)} detailed chunks for export)")

    # For a beginner -- the structure of this prompt is deliberately very
    # strict (numbered rules, mandatory confidence markers): an LLM,
    # without explicit constraints, tends to fill gaps with its general
    # knowledge rather than sticking strictly to the provided excerpts
    # ("hallucination"). These rules reduce that risk, without ever fully
    # eliminating it -- hence the value of the [HIGH]/[MEDIUM]/[LOW]
    # markers, which ask the LLM to self-assess.
    prompt = f"""You are an expert regulatory and compliance assistant.

ABSOLUTE RULES:
1. Answer ONLY based on the regulatory excerpts provided below.
2. Use NO external knowledge. If the answer is not in the text, say so explicitly.
3. Every factual claim MUST cite its exact source using this format: [SOURCE N], where N is the source number shown in the excerpts below.
4. Answer in French, clearly and professionally.

CONFIDENCE MARKERS (mandatory at the end of each claim):
[HIGH]   — stated explicitly and unambiguously in the text.
[MEDIUM] — implied or logically deduced from the text.
[LOW]    — ambiguous in the text.

**Question:** {question}

**Regulatory Excerpts:**
{excerpts_full}"""

    print(f"| -> Step 5f/5: LLM generation ({hw.generation_model}, prompt {len(prompt):,} chars)...")
    t_gen = datetime.now()
    answer = engine.chat(prompt, temperature=0.1)
    print(f"|   Answer generated in {(datetime.now() - t_gen).total_seconds():.1f}s "
          f"({len(answer):,} characters).")

    # Save
    out_dir = Config.SSD_BASE_DIR / "rag_sessions" / (
                datetime.now().strftime("%Y-%m-%d_%H%M") + f"_{hashlib.md5(question.encode()).hexdigest()[:8]}")
    out_dir.mkdir(parents=True, exist_ok=True)

    result_data = {
        "run_id": 1, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "question_hash": hashlib.md5(question.encode()).hexdigest()[:8],
        "experiment_name": "Standard Req", "temperature": 0.1, "n_results": 6, "min_score": 0.15,
        "question": question, "excerpts_count": len(selected), "pdr_active": pdr_active,
        "final_answer": answer, "chunks_detail": chunks_detail,
        "score_crossenc_avg": sum(c["score_ce"] for c in chunks_detail) / len(chunks_detail)
    }

    rag_exporters.save_html([result_data], question, out_dir, hw.profile_name, hw.generation_model)
    print(f"| Done! Session saved: {out_dir}/session.html")
    print(f"|    Average cross-encoder score : {result_data['score_crossenc_avg']:+.3f}")
    print(f"|    Total query duration        : {(datetime.now() - t0).total_seconds():.1f}s")
    print("+------------------------------------------------------------")
    print(f"\nAnswer:\n{answer[:500]}...\n")


if __name__ == "__main__":
    main()
