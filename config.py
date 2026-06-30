"""
config.py - Central configuration for the Regulatory RAG project.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
This file has a single job: define ALL the folder paths used by the
project in one place. Instead of writing a hard-coded path in every script
(e.g. "/mnt/RAG_SSD/RAG_Reglementaire/data/raw"), every script writes
`Config.RAW_DATA_DIR` -- if the storage location ever changes, you only
need to edit one line here, and the whole project follows automatically.

WHY A CLASS INSTEAD OF PLAIN GLOBAL VARIABLES?
------------------------------------------------
`Config` is never instantiated (you never write `c = Config()`). You
access its attributes directly through the class itself: `Config.RAW_DATA_DIR`.
This is what's called a "namespace": a simple logical grouping of related
constants, which benefits from editor auto-completion (typing `Config.`
shows the list of every available path).

DIRECTORY LAYOUT:
-------------------
The project deliberately separates two areas:
  1. The CODE (CODE_BASE_DIR) - where the Python scripts themselves live.
  2. The DATA (DATA_BASE_DIR) - typically a dedicated (and possibly
     external) disk used to store PDFs, intermediate results, and the
     ChromaDB vector store.
This separation allows the storage location to be changed without touching
the code, and keeps large data volumes (PDFs, vectors) out of a Git
repository meant to hold only source code.

CONFIGURING PATHS FOR YOUR OWN MACHINE:
------------------------------------------
Both base directories can be overridden with environment variables, so
nothing in this file is specific to any one machine:
    RAG_CODE_DIR  - where the project's source code lives (defaults to the
                     directory containing this file).
    RAG_DATA_DIR  - where PDFs, intermediate JSON, and the ChromaDB store
                     are written (defaults to "<code_dir>/data").

Example (Linux/macOS):
    export RAG_DATA_DIR=/mnt/my_ssd/rag_reglementaire

Example (Windows PowerShell):
    $env:RAG_DATA_DIR = "D:\rag_reglementaire"

If neither variable is set, everything is created under the project
directory itself -- convenient for a first run, but you will likely want
to point RAG_DATA_DIR at a larger or faster disk for real document
collections.
"""
import os
from pathlib import Path


class Config:
    """
    Path configuration for the Regulatory RAG project.
    Separates the development environment (code) from data storage.
    """

    # ==========================================
    # 1. SOURCE CODE PATH
    # ==========================================
    CODE_BASE_DIR = Path(
        os.environ.get("RAG_CODE_DIR", Path(__file__).resolve().parent)
    ).expanduser()

    SRC_DIR = CODE_BASE_DIR / "src"
    EXTRACTORS_DIR = SRC_DIR / "1_extractors"
    ANALYZERS_DIR = SRC_DIR / "2_analyzers"
    CHUNKERS_DIR = SRC_DIR / "3_chunkers"
    QUERY_DIR = SRC_DIR / "5_query"
    UTILS_DIR = SRC_DIR / "utils"
    STOPWORDS_FILE = UTILS_DIR / "custom_stopwords.txt"

    # ==========================================
    # 2. DATA PATH (local disk or external SSD)
    # ==========================================
    DATA_BASE_DIR = Path(
        os.environ.get("RAG_DATA_DIR", CODE_BASE_DIR / "data")
    ).expanduser()

    # Vector database
    CHROMA_DB_DIR = DATA_BASE_DIR / "chromadb"

    # Data processing folders
    DATA_DIR = DATA_BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"

    # Step 1: extractor output (Docling)
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    PROCESSED_JSON_DIR = PROCESSED_DATA_DIR / "json"

    # Step 2: analyzer output (metadata & summaries)
    ANALYZED_DATA_DIR = DATA_DIR / "analyzed"
    ANALYZED_METADATA_DIR = ANALYZED_DATA_DIR / "metadata"

    GOLDEN_DATA_DIR = DATA_DIR / "golden"

    CHUNKS_DATA_DIR = DATA_DIR / "chunks"
    QUALITY_REPORTS_DIR = DATA_DIR / "quality_reports"

    # Evaluation folders
    EVALUATION_DIR = DATA_BASE_DIR / "evaluation"
    EVAL_REPORTS_DIR = EVALUATION_DIR / "reports"
    GOLDEN_SET_FILE = EVALUATION_DIR / "golden_set.json"

    # Session exports and caches (rag_query.py, rag_engine.py)
    SSD_BASE_DIR = DATA_BASE_DIR  # kept as an alias for readability elsewhere

    @classmethod
    def create_directories(cls):
        """
        Creates all required data directories if they don't already exist.

        For a beginner: `mkdir(parents=True, exist_ok=True)` means:
          - `parents=True`  -> also creates any missing parent directories
                               (e.g. if "data/processed/json" doesn't exist
                               at all, it creates "data", then
                               "data/processed", then
                               "data/processed/json" automatically);
          - `exist_ok=True` -> doesn't raise an error if the directory
                               already exists (without this, Python would
                               crash if the script is run a second time).

        This method is called at the very start of every pipeline script
        (extraction, analysis, chunking...) -- you never need to create a
        directory by hand.

        `@classmethod` means this function belongs to the class itself
        (called as `Config.create_directories()`), not to a particular
        instance -- consistent with the choice to never instantiate
        `Config`.
        """
        directories = [
            cls.CHROMA_DB_DIR,
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.PROCESSED_JSON_DIR,
            cls.ANALYZED_DATA_DIR,
            cls.ANALYZED_METADATA_DIR,
            cls.GOLDEN_DATA_DIR,
            cls.CHUNKS_DATA_DIR,
            cls.QUALITY_REPORTS_DIR,
            cls.EVAL_REPORTS_DIR,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    Config.create_directories()
    print(f"ChromaDB store configured at: {Config.CHROMA_DB_DIR}")
    print("All data directories verified/created successfully.")
