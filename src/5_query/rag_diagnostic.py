#!/usr/bin/env python3
"""
rag_diagnostic.py - Debugging tool: traces a keyword through the whole pipeline.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
This script is NOT part of the main pipeline flow -- it's a diagnostic
tool to run MANUALLY when you're wondering: "why doesn't the RAG find (or
poorly finds) this specific term?"

Instead of guessing blindly, this script checks, STEP BY STEP, whether
the keyword survives each transformation of the pipeline:
    1. Is it in the Golden JSON files (source of truth, step 2 output)?
    2. Is it in the ChromaDB Parents (step 3 output)?
    3. Is it in the ChromaDB Children (step 3 output)?
    4. Does the embedding model "understand" it semantically (step 5)?
    5. Does it survive BM25 tokenization (step 5)?

As soon as a step reveals an unexpected absence, you know exactly where to
look for the bug (failed PDF extraction? the LLM forgot the term?
chunking split it in two? a stopword filtering it out by mistake?).

HOW TO RUN THIS SCRIPT:
-----------------------------
    python src/5_query/rag_diagnostic.py "payment defaults"
    python src/5_query/rag_diagnostic.py                    # uses a sample keyword by default
"""

import sys
import os
import json
import argparse
import pickle
import chromadb
import requests
from pathlib import Path

# Import the configuration
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import Config

# FIX 5: import the same tokenization function used by the search engine,
# otherwise the BM25 diagnostic would give results different from the
# real search (and therefore be misleading).
from rag_engine import tokenize_bm25

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/api")


def step_1_check_golden_data(keyword: str):
    """
    DIAGNOSTIC STEP 1: does the keyword exist in the Golden files
    (`*_clean.json`, step 2 output)?

    This is the MOST IMPORTANT CHECK: if the word isn't even present in
    the source of truth, NO later step (chunking, vector search, BM25)
    will ever be able to make it appear -- a RAG can only search what
    genuinely exists in its source documents, never invent missing
    information.

    Searches for the keyword (case-insensitive) in 5 different places of
    each section, and reports which one it was found in first -- useful to
    know whether the term comes from the real text (`section_body`) or
    only from the LLM-generated tags.

    Returns `True` if the keyword was found at least once, `False`
    otherwise -- `main()` uses this value to decide whether to continue
    the diagnostic or stop immediately (no point testing the later steps
    if the word doesn't exist anywhere in the source).
    """
    print(f"\n{'=' * 60}\nSTEP 1: Searching the Golden JSON files (source of truth)\n{'=' * 60}")
    json_files = list(Config.GOLDEN_DATA_DIR.glob("*.json"))
    found_count = 0

    keyword_lower = keyword.lower()

    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            for s_idx, section in enumerate(data.get("sections", [])):
                content = section.get("section_summary", "").lower()
                # FIX 1 -- also check section_body if present
                body = section.get("section_body", "").lower()
                tags = str(section.get("semantic_tags", [])).lower()
                tech = str(section.get("technical_keywords", [])).lower()
                title = section.get("section_title", "").lower()

                if (keyword_lower in content or keyword_lower in body or
                        keyword_lower in tags or keyword_lower in tech or
                        keyword_lower in title):
                    print(f"FOUND in: {jf.name} -> Section: '{title}'")
                    if keyword_lower in tech or keyword_lower in tags:
                        print(f"   -> Present in metadata (tags/keywords)")
                    elif keyword_lower in body:
                        print(f"   -> Present in the section body (section_body)")
                    else:
                        print(f"   -> Present only in the summary or title")
                    found_count += 1
        except Exception as e:
            print(f"Read error on {jf.name}: {e}")

    if found_count == 0:
        print(f"NOT FOUND: '{keyword}' is COMPLETELY ABSENT from your JSON files.")
        print("   -> Diagnosis: the problem comes from step 2 (Docling extraction / LLM analysis).")
    else:
        print(f"The keyword exists in {found_count} section(s). Continuing...")
    return found_count > 0


def step_2_check_chromadb_parents(keyword: str, client: chromadb.PersistentClient):
    """
    DIAGNOSTIC STEP 2: is the keyword present in the INDEXED text of the
    ChromaDB Parents (step 3, chunking, output)?

    For a beginner -- `where_document={"$contains": keyword}` is a special
    ChromaDB query that looks for an EXACT text match (like a basic
    "Ctrl+F"), independent of any embedding computation -- it's used here
    only to verify the PHYSICAL presence of the word in the stored text,
    not its semantic relevance.

    If the word was present in step 1 (Golden JSON) but absent here, the
    bug is in `chunker.py` (step 3) -- e.g. if the section text used to
    build the parent was empty or truncated.
    """
    print(f"\n{'=' * 60}\nSTEP 2: Exact search in ChromaDB (Parent Chunks)\n{'=' * 60}")
    try:
        parent_col = client.get_collection("rag_documents_parent")
        results = parent_col.get(where_document={"$contains": keyword})

        if not results["ids"]:
            print(f"NOT FOUND: '{keyword}' is missing from the ChromaDB Parents.")
            print("   -> Diagnosis: the word is in the JSON but the Chunker didn't send it to the database.")
        else:
            print(f"FOUND in {len(results['ids'])} Parent Chunk(s).")
            for id_, meta in zip(results["ids"][:3], results["metadatas"][:3]):
                print(f"   - ID: {id_} | File: {meta.get('source_file')}")
    except Exception as e:
        print(f"ChromaDB Parents error: {e}")


def step_3_check_chromadb_children(keyword: str, client: chromadb.PersistentClient):
    """
    DIAGNOSTIC STEP 3: is the keyword present in the INDEXED text of the
    ChromaDB Children?

    Same logic as `step_2_check_chromadb_parents` above, but on the
    collection of small fragments (children) rather than full sections
    (parents). If the word was present on the Parents side but absent on
    the Children side, the LangChain split
    (`RecursiveCharacterTextSplitter` in `chunker.py`) probably cut the
    word exactly at the boundary between two chunks, or an encoding issue
    corrupted the text during splitting.
    """
    print(f"\n{'=' * 60}\nSTEP 3: Exact search in ChromaDB (Child Chunks)\n{'=' * 60}")
    try:
        child_col = client.get_collection("rag_documents_child")
        results = child_col.get(where_document={"$contains": keyword})

        if not results["ids"]:
            print(f"NOT FOUND: '{keyword}' is missing from the Child Chunks (vectors).")
            print("   -> Diagnosis: the text was oddly cut by LangChain or lost.")
        else:
            print(f"FOUND in {len(results['ids'])} Child Chunk(s).")
            for id_, meta in zip(results["ids"][:3], results["metadatas"][:3]):
                print(
                    f"   - File: {meta.get('source_file')} | Inherited keywords: {meta.get('technical_keywords', 'None')}")
    except Exception as e:
        print(f"ChromaDB Children error: {e}")


def step_4_check_semantic_search(keyword: str, client: chromadb.PersistentClient):
    """
    DIAGNOSTIC STEP 4: does the embedding model semantically "understand"
    this keyword?

    For a beginner -- how to interpret the result:
    This function computes the embedding of the keyword alone (without the
    context of a full question), then searches for the 3 closest
    fragments in ChromaDB. The displayed score is `1 - distance`: the
    closer to 1, the more the model judges the fragments to be close in
    MEANING to the keyword.

    A low score (< 0.5) for ALL results suggests the embedding model
    (`nomic-embed-text`) doesn't "know" this term well -- often the case
    for very specialized acronyms or terms rare in the model's training
    language. In that case, BM25 search (diagnostic step 5) should take
    over, since it doesn't depend on the model's "understanding", just on
    the literal presence of the word.

    Note: if the `rag_documents_child` ChromaDB collection doesn't exist
    yet (chunker.py was never run), the exception is caught by the
    generic `except Exception` block below, which prints an error
    message -- in that case, `chunker.py` (step 3) must be run first
    before this diagnostic can be used beyond step 1.
    """
    print(f"\n{'=' * 60}\nSTEP 4: Simulating semantic (vector) search\n{'=' * 60}")
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/embed",
            json={"model": "nomic-embed-text:latest", "input": keyword},
            timeout=30
        )
        if resp.status_code == 200:
            emb = resp.json()["embeddings"][0]
            child_col = client.get_collection("rag_documents_child")

            res = child_col.query(query_embeddings=[emb], n_results=3, include=["documents", "metadatas", "distances"])
            print("Top 3 semantic results (does the vector model understand this word?):")
            score = 0.0
            for i, (doc, dist) in enumerate(zip(res["documents"][0], res["distances"][0])):
                score = 1 - dist
                print(f"   #{i + 1} (score: {score:.4f}): {doc[:80]}...")

            if score < 0.5:
                print("\nWARNING: vector scores are very low.")
                print("   -> Diagnosis: 'nomic-embed-text' doesn't understand this specific term well.")
        else:
            print("Ollama API error")
    except Exception as e:
        print(f"Vector search error: {e}")


def step_5_check_bm25(keyword: str):
    """
    DIAGNOSTIC STEP 5: does the keyword survive the tokenization used by
    BM25 (`tokenize_bm25`, defined in `rag_engine.py`)?

    For a beginner -- why this check is crucial:
    BM25 never "sees" the original text as-is -- it compares it after
    tokenizing it (lowercased, accents stripped, stopwords filtered). If
    the searched keyword is itself a stopword (a very common word like
    "the" or "is") or too short (a single character), it will be filtered
    out RIGHT AT TOKENIZATION and BM25 will never be able to find it --
    even if it's literally present in the indexed text.

    Important (see the FIX 5 comment in the code): this function uses
    EXACTLY the same `tokenize_bm25` function used for indexing and the
    real search -- without this consistency, the diagnostic could give a
    result different from what actually happens during a real user query,
    making it misleading.

    Reads the BM25 cache (`bm25_cache.pkl`) already built by a previous
    normal query -- this script never rebuilds that index itself, it only
    inspects it. If it doesn't exist yet, the diagnostic stops with a
    clear message inviting you to run a normal query first
    (`rag_query.py`).
    """
    print(f"\n{'=' * 60}\nSTEP 5: Checking the BM25 cache (strict keywords)\n{'=' * 60}")
    cache_path = Config.CHROMA_DB_DIR.parent / "bm25_cache.pkl"
    if not cache_path.exists():
        print("BM25 cache not found. Run a normal query first.")
        return

    try:
        with cache_path.open("rb") as f:
            cached = pickle.load(f)
            bm25 = cached["bm25"]
            docs = cached["docs"]

        # ─────────────────────────────────────────────────────────────
        # FIX 5: use the SAME tokenization function used at indexing
        # time and at real query time.
        # ─────────────────────────────────────────────────────────────
        tokens = tokenize_bm25(keyword)
        if not tokens:
            print(f"WARNING: after tokenization, the keyword '{keyword}' is empty "
                  f"(stopwords or too short). BM25 will never find it.")
            return

        print(f"   Searched tokens (post-normalization): {tokens}")
        scores = bm25.get_scores(tokens)

        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        top_score = ranked[0][0]

        if top_score == 0.0:
            print(f"NOT FOUND: BM25 returns a score of 0.0 for '{keyword}'.")
            print("   -> Diagnosis: the word was filtered (stopwords) or doesn't appear in any indexed document.")
        else:
            print(f"FOUND: BM25 finds matches. Top score = {top_score:.2f}")
            print(f"   Best excerpt: {ranked[0][1][:100]}...")
    except Exception as e:
        print(f"BM25 error: {e}")


def main():
    """
    Diagnostic entry point: runs the 5 steps in order, stopping
    immediately after step 1 if the keyword doesn't even exist in the
    source of truth (Golden JSON) -- no point testing the later steps in
    that case, the result would necessarily be negative.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("keyword", nargs="?", default="payment defaults", help="The keyword to trace")
    args = parser.parse_args()

    kw = args.keyword
    print(f"STARTING DIAGNOSTIC FOR: '{kw}'")

    exists_in_source = step_1_check_golden_data(kw)
    if not exists_in_source:
        print("\nSTOPPING DIAGNOSTIC. If the word isn't in the JSON files, the RAG can never invent it.")
        return

    client = chromadb.PersistentClient(path=str(Config.CHROMA_DB_DIR))

    step_2_check_chromadb_parents(kw, client)
    step_3_check_chromadb_children(kw, client)
    step_4_check_semantic_search(kw, client)
    step_5_check_bm25(kw)

    print(f"\n{'=' * 60}\nDIAGNOSTIC COMPLETE\n{'=' * 60}")


if __name__ == "__main__":
    main()
