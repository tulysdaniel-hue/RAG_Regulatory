"""
quality_analyzer.py - Pipeline step 2b: tag and keyword cleanup.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
In step 2a (`metadata_processor.py`), an LLM generated "semantic tags" and
"technical keywords" for each section. But an LLM, even well guided,
sometimes produces noise: overly generic words ("document", "text"),
standalone numbers, or odd phrasing. This script applies a PURELY
DETERMINISTIC filter (no LLM call, so fast and free) to remove that noise
before final indexing.

This script reads the `*_metadata.json` files (step 2a output) and writes
`*_clean.json` files -- this "clean" version is what the whole project
calls the "Golden Data": the final source of truth, right before chunking
and indexing (step 3).

WHY SPLIT THIS CLEANUP INTO A SEPARATE SCRIPT INSTEAD OF DOING IT DIRECTLY
IN metadata_processor.py?
----------------------------------------------------------------------------
Because this cleanup is fast and deterministic (no LLM), it can be re-run
as many times as needed to tune the stopword list (`custom_stopwords.txt`)
WITHOUT ever calling the LLM again (which is slow and GPU-intensive). If
this cleanup were mixed into `metadata_processor.py`, every small
adjustment to the blocklist would force redoing everything (including the
LLM calls).

HOW TO RUN THIS SCRIPT:
-----------------------------
    python src/2_analyzers/quality_analyzer.py

Prerequisite: `metadata_processor.py` (step 2a) must have already run at
least once, to produce `*_metadata.json` files to clean.
"""
import json
import re
import logging
import sys
from pathlib import Path

# Dynamic import of config.py from the project root
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import Config

logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s',
    force=True,
)


def load_custom_stopwords(filepath: Path) -> set:
    """
    Loads the blocklist of words to exclude from a simple text file.

    Expected file format (`src/utils/custom_stopwords.txt`):
      - one word per line;
      - lines starting with `#` are comments and are ignored;
      - empty lines are ignored.

    For a beginner -- why a `set` and not a `list`?
    A `set` lets you check "is this word in the list?" almost instantly,
    even with thousands of words, whereas a `list` would have to scan them
    one by one in the worst case. Since we'll be checking a huge number of
    tags against this list (`is_valid_tag` is called for every tag of
    every section of every document), using a `set` makes the script much
    faster.
    """
    stopwords = set()
    if not filepath.exists():
        logging.warning(f"|   WARNING: stopwords file not found: {filepath}. "
                        f"The blocklist will be empty (no tag will be filtered).")
        return stopwords

    n_lines, n_comments = 0, 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            n_lines += 1
            if not line:
                continue
            if line.startswith("#"):
                n_comments += 1
                continue
            stopwords.add(line.lower())

    logging.info(f"|   Blocklist loaded from {filepath.name}: "
                 f"{len(stopwords)} excluded words "
                 f"({n_lines} lines read, {n_comments} comments ignored).")
    return stopwords


def clean_tag(tag: str) -> str:
    """
    Normalizes a single tag to make later comparison and indexing easier.

    Steps (in order):
      1. Replaces underscores with spaces ("interest_rate" -> "interest rate").
      2. Removes all punctuation except spaces, hyphens, apostrophes, and
         slashes (useful for terms like "non-compliance" or "RWA/ratio").
      3. Collapses multiple spaces into one, and lowercases everything.

    `re.sub(r'[^\\w\\s\\-\'\\/]', '', tag)` reads as: "replace with nothing
    (i.e. remove) any character that is NOT (`^`) a letter/digit (`\\w`), a
    space (`\\s`), a hyphen, an apostrophe, or a slash".
    """
    tag = tag.replace("_", " ")
    tag = re.sub(r'[^\w\s\-\'\/]', '', tag)
    tag = " ".join(tag.split()).lower()
    return tag


def is_valid_tag(tag: str, stopwords: set) -> bool:
    """
    Decides whether a tag (already cleaned by `clean_tag`) deserves to be
    kept.

    Rejection rules, in order:
      1. A tag of 2 characters or fewer, UNLESS it's a known and useful
         acronym ("EU", "UK", "US") -- a one- or two-letter tag is almost
         always noise (an extraction error, an isolated initial).
      2. A tag made up only of digits (e.g. standalone "2024") -- not
         informative for search.
      3. The pattern "number + letter + number" (e.g. "12 a 34") --
         typically a leftover from a footnote or a poorly extracted
         article reference.
      4. Presence in the external blocklist (`custom_stopwords.txt`).

    If none of these rules apply, the tag is considered valid.
    """
    if len(tag) <= 2:
        if tag.upper() not in ["EU", "UK", "US"]:
            return False
    if tag.isdigit():
        return False
    if re.match(r'^\d+\s*[a-zà-ÿ]\s*\d+$', tag, flags=re.IGNORECASE):
        return False

    # Check against the blocklist loaded from the TXT file
    if tag in stopwords:
        return False

    return True


def process_quality_pass(input_file: Path, output_file: Path, stopwords: set) -> dict:
    """
    Reads a `*_metadata.json` file, cleans its tags and keywords, and
    saves the "Golden" (clean) version to `output_file`.

    For a beginner -- why `list(set(cleaned_semantic))`?
    `set(...)` removes duplicates (an LLM can generate the same tag twice
    with slightly different casing or wording, which becomes identical
    after `clean_tag`). `list(...)` converts back to a list because JSON
    can't represent a Python `set` directly.

    Returns:
        A dict of statistics (useful for detailed logs), with the
        BEFORE/AFTER section and tag counts:
        {sections_in, sections_out, semantic_in, semantic_out,
         technical_in, technical_out}.
    """
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    stats = {
        "sections_in": 0, "sections_out": 0,
        "semantic_in": 0, "semantic_out": 0,
        "technical_in": 0, "technical_out": 0,
    }

    # ─────────────────────────────────────────────────────────────────
    # FIX 2: no document-level cleanup.
    # The GlobalMetadata schema produced by metadata_processor.py
    # currently only contains str/int fields (regulator, document_type,
    # reference_year, global_summary), no list of tags. The previous
    # block that cleaned `core_topics` was looking for a field that
    # doesn't exist -- it was dead code that misled the reader. If a
    # list-typed field is added to the global schema someday (e.g. a
    # `core_topics: List[str]`), add the corresponding branch here.
    # ─────────────────────────────────────────────────────────────────

    # Section cleanup
    if "sections" in data:
        valid_sections = []
        for section in data["sections"]:
            if not section or "section_title" not in section:
                continue
            stats["sections_in"] += 1

            # Semantic tag cleanup
            raw_semantic = section.get("semantic_tags", [])
            stats["semantic_in"] += len(raw_semantic)
            cleaned_semantic = []
            for tag in raw_semantic:
                clean_t = clean_tag(tag)
                if is_valid_tag(clean_t, stopwords):
                    cleaned_semantic.append(clean_t)
            section["semantic_tags"] = list(set(cleaned_semantic))
            stats["semantic_out"] += len(section["semantic_tags"])

            # Technical keyword cleanup
            raw_technical = section.get("technical_keywords", [])
            stats["technical_in"] += len(raw_technical)
            cleaned_technical = []
            for kw in raw_technical:
                clean_kw = clean_tag(kw)
                if is_valid_tag(clean_kw, stopwords):
                    cleaned_technical.append(clean_kw)
            section["technical_keywords"] = list(set(cleaned_technical))
            stats["technical_out"] += len(section["technical_keywords"])

            # NB: all other section fields (section_title,
            # section_summary, and now section_body thanks to FIX 1)
            # are preserved as-is via in-place dict mutation.
            valid_sections.append(section)
            stats["sections_out"] += 1

        data["sections"] = valid_sections

    # Save
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return stats


def run_inspection():
    """
    Main function: cleans ALL `*_metadata.json` files in the configured
    folder, producing the corresponding `*_clean.json` files (the "Golden
    Data" consumed by step 3, chunking).

    Prints, for each file and as an overall summary, the detail of tags
    removed (how many came in, how many came out) -- useful to adjust the
    stopword list if it turns out to be too strict or not strict enough.
    """
    Config.create_directories()

    input_dir = Config.ANALYZED_METADATA_DIR
    output_dir = Config.GOLDEN_DATA_DIR

    logging.info("+- Step 2 bis: Tag & keyword cleanup ---------------------")
    logging.info(f"| Input folder  : {input_dir}")
    logging.info(f"| Output folder : {output_dir}")
    logging.info(f"| Stopwords file: {Config.STOPWORDS_FILE}")

    # LOAD THE EXTERNAL BLOCKLIST
    stopwords = load_custom_stopwords(Config.STOPWORDS_FILE)

    json_files = list(input_dir.glob("*_metadata.json"))

    if not json_files:
        logging.warning(f"| WARNING: no *_metadata.json file found in: {input_dir}")
        logging.info("+----------------------------------------------------")
        return

    logging.info(f"| {len(json_files)} *_metadata.json file(s) to clean.")

    tot = {"sections_in": 0, "sections_out": 0,
           "semantic_in": 0, "semantic_out": 0,
           "technical_in": 0, "technical_out": 0}
    n_ok, n_ko = 0, 0

    for idx, json_file in enumerate(json_files, 1):
        clean_filename = json_file.name.replace("_metadata.json", "_clean.json")
        out_file = output_dir / clean_filename

        logging.info(f"| [{idx}/{len(json_files)}] Inspecting: {json_file.name}")
        try:
            # Pass the blocklist to the processing function
            stats = process_quality_pass(json_file, out_file, stopwords)
            for k in tot:
                tot[k] += stats[k]

            sem_drop = stats["semantic_in"] - stats["semantic_out"]
            tech_drop = stats["technical_in"] - stats["technical_out"]
            logging.info(
                f"|     {stats['sections_out']}/{stats['sections_in']} sections kept, "
                f"semantic tags {stats['semantic_in']} -> {stats['semantic_out']} (-{sem_drop}), "
                f"technical keywords {stats['technical_in']} -> {stats['technical_out']} (-{tech_drop})."
            )
            logging.info(f"|     Written: {out_file.name}")
            n_ok += 1
        except Exception as e:
            logging.error(f"|     FAILED on {json_file.name}: {e}")
            n_ko += 1

    sem_drop = tot["semantic_in"] - tot["semantic_out"]
    tech_drop = tot["technical_in"] - tot["technical_out"]
    logging.info(
        f"| Overall summary: {n_ok} files OK, {n_ko} failed. "
        f"Sections {tot['sections_in']} -> {tot['sections_out']}, "
        f"semantic -{sem_drop} ({sem_drop / max(tot['semantic_in'], 1):.0%}), "
        f"technical -{tech_drop} ({tech_drop / max(tot['technical_in'], 1):.0%})."
    )
    logging.info("+----------------------------------------------------")


if __name__ == "__main__":
    run_inspection()
    print("\nSecond pass complete!")
