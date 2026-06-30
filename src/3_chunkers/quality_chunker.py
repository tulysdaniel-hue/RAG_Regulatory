"""
quality_chunker.py - Read-only audit tool for the ChromaDB store.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
This script is NOT part of any numbered pipeline step -- it's a
verification tool to run MANUALLY after `chunker.py` (step 3), to
visually confirm that indexing worked correctly: how many parents/children
are present, and what a typical chunk looks like (its text, its metadata,
the size of its embedding vector).

This script never MODIFIES the database -- it only reads it and prints a
summary to the terminal.

HOW TO RUN THIS SCRIPT:
-----------------------------
    python src/3_chunkers/quality_chunker.py
"""
import sys
from pathlib import Path

# Dynamic import of config.py from the project root (mirrors quality_analyzer.py)
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import Config

import chromadb


def audit_chromadb():
    """
    Connects to the existing ChromaDB database and prints:
      - the total number of indexed parents and children;
      - a detailed sample of one random child chunk (`peek(1)`), to
        visually verify that the text, metadata, and embedding vector
        dimension are consistent with what's expected.

    For a beginner -- `client.get_collection(...)` raises an exception if
    the collection doesn't exist yet (i.e. if `chunker.py` was never run).
    We catch this exception to print a clear message instead of a raw
    Python traceback.
    """
    print(f"Connecting to ChromaDB at: {Config.CHROMA_DB_DIR}")
    client = chromadb.PersistentClient(path=str(Config.CHROMA_DB_DIR))

    try:
        parent_col = client.get_collection("rag_documents_parent")
        child_col = client.get_collection("rag_documents_child")
    except Exception as e:
        print(f"ERROR: collections do not exist. ({e})")
        return

    print("\n" + "=" * 50)
    print("GLOBAL STATISTICS")
    print("=" * 50)
    print(f"Parent chunk count (sections) : {parent_col.count()}")
    print(f"Child chunk count (vectors)   : {child_col.count()}")

    if child_col.count() == 0:
        print("WARNING: no children have been indexed!")
        return

    print("\n" + "=" * 50)
    print("SAMPLE CHILD CHUNK INSPECTION")
    print("=" * 50)

    # Retrieve a single sample from the child collection
    sample = child_col.peek(1)

    print(f"Chunk ID     : {sample['ids'][0]}")
    print(f"Raw text     : {sample['documents'][0][:200]}... [truncated]")

    print("\nInjected metadata:")
    for key, value in sample['metadatas'][0].items():
        print(f"   - {key} : {value}")

    print("\nEmbedding vector dimension:", len(sample['embeddings'][0]))


if __name__ == "__main__":
    audit_chromadb()
