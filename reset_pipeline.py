#!/usr/bin/env python3
"""
reset_pipeline.py - Maintenance tool: start over from a clean slate.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
During development or testing, you often need to "wipe everything and
start over" after a pipeline step (for example, if you change the
chunking parameters, or want to test the effect of a new LLM prompt from
scratch). Rather than deleting folders by hand (`rm -rf`), which is risky
and error-prone, this script automates a SELECTIVE and SAFE cleanup of the
data store.

Resets the RAG pipeline -- starts over from a clean slate.

Deletes all intermediate data and caches from the data folder, while
preserving the `raw/` folder (the source PDFs) and the code.

SAFETY -- WHY A "DRY-RUN" MODE BY DEFAULT?
--------------------------------------------------------
By default (without `--confirm`), this script deletes NOTHING -- it only
shows what WOULD be deleted (number of files, total size). You must
explicitly add `--confirm` for the deletion to actually happen. This is a
safeguard against typos or accidental runs: you can always check the
effect of a command before actually executing it.

In addition, the script explicitly verifies, BEFORE any deletion, that no
target touches the `raw/` folder (the original PDFs) -- this folder must
NEVER be erased by this script, since without the source PDFs, the rest
of the pipeline would have to be rerun from the very beginning.

Usage:
    python reset_pipeline.py                # dry-run: shows what would be deleted
    python reset_pipeline.py --confirm      # actually deletes
    python reset_pipeline.py --from 2       # only cleans from step 2 onward
    python reset_pipeline.py --only 3       # only cleans step 3
    python reset_pipeline.py --confirm -v   # verbose mode (lists every file)
"""

import sys
import shutil
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from config import Config


# ════════════════════════════════════════════════════════════════
#  PER-STEP TARGET DEFINITIONS
# ════════════════════════════════════════════════════════════════
# Each step lists its folders to empty (contents deleted, folder
# recreated empty) and its individual files to delete.
#
# For a beginner: this structure (a dict of dicts) acts as a "map" of the
# pipeline -- each numeric key (1 to 5) corresponds to a RAG pipeline
# step, and specifies WHAT to clean to start fresh at that exact step.
# This is what lets `--from 2` clean only steps 2 through 5 without
# touching the PDF extraction (step 1) already done.

STEPS = {
    1: {
        "name": "Extraction (Docling)",
        "dirs": [
            Config.PROCESSED_JSON_DIR,              # *_docling.json
        ],
        "files": [],
        "globs": [
            (Config.ANALYZED_DATA_DIR, "*_audit.md"),  # MD audit files
        ],
    },
    2: {
        "name": "Metadata + cleanup (LLM + quality_analyzer)",
        "dirs": [
            Config.ANALYZED_METADATA_DIR,            # *_metadata.json
            Config.GOLDEN_DATA_DIR,                  # *_clean.json
        ],
        "files": [],
        "globs": [],
    },
    3: {
        "name": "Chunking + indexing (ChromaDB + embeddings)",
        "dirs": [
            Config.CHROMA_DB_DIR,                    # parent/child collections
            Config.CHUNKS_DATA_DIR,                  # optional chunk export
        ],
        "files": [
            Config.CHROMA_DB_DIR / ".chunk_checkpoint.json",
        ],
        "globs": [],
    },
    4: {
        "name": "Search caches (BM25 + sessions)",
        "dirs": [
            Config.SSD_BASE_DIR / "rag_sessions",    # HTML/CSV exports
        ],
        "files": [
            Config.SSD_BASE_DIR / "bm25_cache.pkl",  # BM25 cache
        ],
        "globs": [],
    },
    5: {
        "name": "Evaluation",
        "dirs": [
            Config.EVAL_REPORTS_DIR,
            Config.QUALITY_REPORTS_DIR,
        ],
        "files": [
            Config.GOLDEN_SET_FILE,
        ],
        "globs": [],
    },
}


# ════════════════════════════════════════════════════════════════
#  CLEANUP LOGIC
# ════════════════════════════════════════════════════════════════

def human_size(nbytes: int) -> str:
    """
    Converts a number of bytes into a human-readable string (e.g.
    2,500,000 -> "2.4 MB") instead of printing a raw large number.
    """
    for unit in ("B", "KB", "MB", "GB"):
        if abs(nbytes) < 1024:
            return f"{nbytes:.0f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def count_dir(path: Path) -> tuple[int, int]:
    """
    Counts the number of files and their total size in a folder
    (recursively, via `rglob("*")`), WITHOUT deleting anything.

    Used both in dry-run mode (to show what would be deleted) and in real
    mode (to display a summary afterward).
    """
    if not path.exists():
        return 0, 0
    files = list(path.rglob("*"))
    n = sum(1 for f in files if f.is_file())
    size = sum(f.stat().st_size for f in files if f.is_file())
    return n, size


def clean_dir(path: Path, confirm: bool, verbose: bool) -> tuple[int, int]:
    """
    Completely empties the contents of a folder, then recreates it empty
    (rather than just deleting the folder, which could confuse a
    downstream script expecting the folder to already exist).

    If `confirm=False` (dry-run), just computes what WOULD be deleted
    without touching anything for real -- the `confirm` parameter decides
    whether `shutil.rmtree(...)` is actually called or not.
    """
    n, size = count_dir(path)
    if n == 0:
        return 0, 0

    if verbose:
        for f in sorted(path.rglob("*")):
            if f.is_file():
                print(f"      rm {f}")

    if confirm:
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True, exist_ok=True)

    return n, size


def clean_file(path: Path, confirm: bool, verbose: bool) -> tuple[int, int]:
    """
    Deletes a SINGLE standalone file (as opposed to `clean_dir`, which
    empties a whole folder) -- used for specific files like the BM25 cache
    or the chunker checkpoint.
    """
    if not path.exists():
        return 0, 0

    size = path.stat().st_size
    if verbose:
        print(f"      rm {path}")
    if confirm:
        path.unlink(missing_ok=True)

    return 1, size


def clean_glob(parent: Path, pattern: str, confirm: bool, verbose: bool) -> tuple[int, int]:
    """
    Deletes every file in a folder matching a glob pattern (e.g.
    `"*_audit.md"` to target only step 1's Markdown audit files, without
    touching other files in the same folder).
    """
    if not parent.exists():
        return 0, 0

    total_n, total_size = 0, 0
    for f in parent.glob(pattern):
        if f.is_file():
            size = f.stat().st_size
            if verbose:
                print(f"      rm {f}")
            if confirm:
                f.unlink()
            total_n += 1
            total_size += size

    return total_n, total_size


# ════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════

def main():
    """
    Script entry point: determines which steps to clean, runs a safety
    check (never touch `raw/`), then either really cleans (or dry-runs)
    each target defined in `STEPS`.

    Command-line arguments:
        --confirm   : without this flag, NOTHING is deleted (dry-run only).
        --from N    : cleans steps N through 5 (default --from 1 = everything).
        --only N    : cleans ONLY step N, ignoring --from.
        -v/--verbose: prints the path of every deleted file (useful to
                        verify precisely what's being removed).
    """
    parser = argparse.ArgumentParser(
        description="RAG pipeline reset -- selective data store cleanup",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  reset_pipeline.py                  Full dry-run (deletes nothing)
  reset_pipeline.py --confirm        Full cleanup (except raw/)
  reset_pipeline.py --from 2         Cleans steps 2 through 5
  reset_pipeline.py --only 3         Cleans only step 3
  reset_pipeline.py --confirm -v     Full cleanup, lists every file
        """,
    )
    parser.add_argument("--confirm", action="store_true",
                        help="Actually delete (without this flag = dry-run)")
    parser.add_argument("--from", type=int, dest="from_step", default=1, choices=[1, 2, 3, 4, 5],
                        help="Clean from this step onward (default: 1)")
    parser.add_argument("--only", type=int, choices=[1, 2, 3, 4, 5],
                        help="Clean ONLY this step")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="List every deleted file")
    args = parser.parse_args()

    if args.only:
        steps_to_clean = [args.only]
    else:
        steps_to_clean = [s for s in STEPS if s >= args.from_step]

    mode = "DELETION" if args.confirm else "DRY-RUN (nothing will be deleted)"

    print(f"\n{'═' * 60}")
    print(f"  RAG Pipeline Reset — {mode}")
    print(f"{'═' * 60}")
    print(f"  Data store     : {Config.SSD_BASE_DIR}")
    print(f"  Raw (preserved): {Config.RAW_DATA_DIR}")
    print(f"  Targeted steps : {', '.join(str(s) for s in steps_to_clean)}")
    print(f"{'═' * 60}\n")

    # Safety check: raw/ must never be touched.
    # For a beginner -- why check THREE kinds of targets (dirs/files/globs)
    # rather than just folders?
    # Before this fix, only each step's `dirs` list was checked. If a
    # future step accidentally added a file or a glob pattern targeting
    # RAW_DATA_DIR to its `files`/`globs` lists, this safety check would
    # never have caught it -- a script explicitly designed to "never touch
    # raw/" could have done exactly that, silently. All three target types
    # are therefore now checked symmetrically.
    raw_check = Config.RAW_DATA_DIR
    for step_num in steps_to_clean:
        step = STEPS[step_num]
        targets_to_check = list(step["dirs"]) + list(step["files"])
        targets_to_check += [parent for parent, _pattern in step.get("globs", [])]
        for d in targets_to_check:
            if d == raw_check or raw_check in d.parents or d in raw_check.parents:
                print(f"  SAFETY ERROR: {d} touches the raw/ folder. Aborting.")
                sys.exit(1)

    grand_total_n, grand_total_size = 0, 0

    for step_num in steps_to_clean:
        step = STEPS[step_num]
        step_n, step_size = 0, 0

        print(f"  [{step_num}] {step['name']}")

        for d in step["dirs"]:
            n, size = clean_dir(d, args.confirm, args.verbose)
            if n > 0:
                print(f"      {d.name}/ -> {n} file(s), {human_size(size)}")
            step_n += n
            step_size += size

        for f in step["files"]:
            n, size = clean_file(f, args.confirm, args.verbose)
            if n > 0:
                print(f"      {f.name} -> {human_size(size)}")
            step_n += n
            step_size += size

        for parent, pattern in step.get("globs", []):
            n, size = clean_glob(parent, pattern, args.confirm, args.verbose)
            if n > 0:
                print(f"      {parent.name}/{pattern} -> {n} file(s), {human_size(size)}")
            step_n += n
            step_size += size

        if step_n == 0:
            print(f"      (empty -- nothing to clean)")

        grand_total_n += step_n
        grand_total_size += step_size
        print()

    # Recreate the empty directory tree
    if args.confirm:
        Config.create_directories()

    print(f"{'═' * 60}")
    if grand_total_n == 0:
        print(f"  Everything is already clean.")
    elif args.confirm:
        print(f"  Deleted: {grand_total_n} file(s), {human_size(grand_total_size)}")
        print(f"  Empty directory tree recreated.")
    else:
        print(f"  To be deleted: {grand_total_n} file(s), {human_size(grand_total_size)}")
        print(f"\n  Re-run with --confirm to actually delete.")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()
