"""
metadata_processor.py - Pipeline step 2a: local LLM analysis.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
This script reads the `*_docling.json` files produced by step 1 (PDF
extraction), and for each document:
  1. Asks a local LLM (via Ollama) for an overall summary + metadata (who
     is the regulator? what document type? what year?).
  2. Splits the document into sections (by `##` heading), and for each
     one, asks the LLM for conceptual tags and technical keywords.
  3. Computes a TF-IDF score in parallel (a classic statistical measure,
     no AI involved) to find the words most "specific" to each section,
     and slips those words into the prompt sent to the LLM as a hint --
     to help it avoid missing a rare acronym or term.
  4. Saves the enriched result to a new JSON file.

KEY CONCEPT TO UNDERSTAND: `instructor` + Pydantic
------------------------------------------------------
Normally, an LLM answers with free-form text. But here, we need a
response with a PRECISE structure (e.g. "give me exactly a list of 5 to 8
tags"). The `instructor` library lets us tell the LLM "answer according
to THIS exact mold" (the mold being a Pydantic class like
`GlobalMetadata` or `SectionAnalysis` below), and if the response doesn't
match the mold, `instructor` automatically retries the request with an
error message -- without us having to write that validation/retry logic
ourselves.

For a beginner: think of Pydantic as a "form to fill out" -- we define
the expected fields (`regulator: str`, `reference_year: int`...), and if
the LLM doesn't fill out the form correctly, `instructor` makes it try
again.

HOW TO RUN THIS SCRIPT:
-----------------------------
    python src/2_analyzers/metadata_processor.py

Prerequisite: Ollama must be running in the background (`ollama serve`),
with the "Phi4" model (or whichever one is chosen in `main()`) already
downloaded (`ollama pull phi4`).
"""
import json
import logging
import os
import sys

# WARNING: configure logging BEFORE any heavy import (openai, instructor,
# sklearn): their handlers would otherwise attach to the root logger and
# hide our format. `force=True` guarantees that OUR format wins (no date/time).
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s',
    force=True,
)

import re
import time
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional, Type
import instructor
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer

# Import de la configuration
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import Config



# ==========================================
# 1. PYDANTIC SCHEMAS (the LLM's response "mold")
# ==========================================
# These two classes define the exact "mold" the LLM must fill in.
# `instructor` (see the import at the top of the file) forces the local
# LLM to answer in this precise format, and automatically retries the
# request if the response doesn't match (missing field, wrong type...).
# Each `Field(description=...)` is itself sent to the LLM as an
# instruction about what to put in that field -- a way to document AND
# "prompt" at the same time.

class GlobalMetadata(BaseModel):
    """
    Document-level metadata (computed ONCE per document, from the first
    5000 characters -- see `process_single_document`).
    """
    regulator: str = Field(description="The regulatory body (e.g., 'ECB', 'EBA').")
    document_type: str = Field(description="Type: 'Manual', 'Guideline', 'Q&A', 'Regulation'.")
    reference_year: Optional[int] = Field(description="Year of publication.")
    global_summary: str = Field(description="A 2-sentence summary of the whole document.")


class SectionAnalysis(BaseModel):
    """
    Local analysis of ONE section (computed once per document section, so
    potentially called dozens of times for a long document).
    """
    section_title: str = Field(description="The explicit title of this section.")
    section_summary: str = Field(description="A 1-sentence summary of the text.")
    semantic_tags: List[str] = Field(
        description="5 to 8 conceptual tags representing the underlying themes of the text."
    )
    technical_keywords: List[str] = Field(
        description="10 to 15 highly specific technical terms, acronyms, or proper nouns found explicitly in the text."
    )


# ==========================================
# 2. MAIN ANALYSIS CLASS
# ==========================================
class DocumentAnalyzer:
    """
    Orchestrates the full analysis of a document: LLM calls (via Ollama) +
    TF-IDF computation, with error handling and retries.
    """

    def __init__(self, model_name: str = "qwen2.5:14b", gpu_pause_seconds: int = 2,
                 max_retries: int = 3):
        """
        Parameters:
            model_name        : name of the Ollama model to use (must
                                 already be downloaded via
                                 `ollama pull <model_name>`).
            gpu_pause_seconds : pause (in seconds) marked BEFORE every LLM
                                 call, to avoid keeping the GPU continuously
                                 hot on a personal machine (no dedicated
                                 server with industrial cooling).
            max_retries        : number of attempts before giving up on an
                                 LLM call that keeps failing.
        """
        self.model_name = model_name
        self.gpu_pause_seconds = gpu_pause_seconds
        self.max_retries = max_retries

        # Initialize the local Ollama client.
        # `OpenAI(base_url=OLLAMA_BASE_URL, ...)`: we use the openai Python
        # CLIENT, but point it at Ollama (which runs locally and mimics the
        # OpenAI API) instead of the real OpenAI server. No data ever
        # leaves the machine.
        # `instructor.from_openai(...)` enriches this client so it can
        # accept a `response_model=` (a Pydantic schema) and automatically
        # validate/retry the LLM's response.
        ollama_base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/api")
        self.client = instructor.from_openai(
            OpenAI(base_url=f"{ollama_base_url.rstrip('/').removesuffix('/api')}/v1", api_key="ollama"),
            mode=instructor.Mode.JSON,
        )

    def _call_llm(self, text_chunk: str, schema_class: Type[BaseModel], system_prompt: str) -> BaseModel:
        """
        Calls the local LLM (Ollama) and forces its response to match the
        Pydantic schema `schema_class` (thanks to `instructor`, see
        `__init__`).

        For a beginner -- why an "exponential backoff retry" system?
        A local LLM can fail for several reasons: network timeout, a
        malformed response that even `instructor` can't fix, a temporarily
        overloaded GPU... Rather than giving up at the first error, we
        retry several times (`max_retries`), waiting progressively longer
        between attempts:
            attempt 1: waits `gpu_pause_seconds * 2^0` = 2s
            attempt 2: waits `gpu_pause_seconds * 2^1` = 4s
            attempt 3: waits `gpu_pause_seconds * 2^2` = 8s
        This is called "exponential backoff" -- a classic pattern for
        handling transient errors (which often resolve on their own after
        a short wait) without hammering the server with new requests.

        If every attempt fails, a `RuntimeError` is raised -- this is
        intentional: we want the caller (`process_single_document`) to
        explicitly know that this section couldn't be analyzed, rather
        than silently continuing with empty data.
        """
        last_exc = None
        for attempt in range(self.max_retries):
            wait = self.gpu_pause_seconds * (2 ** attempt)
            if attempt > 0:
                logging.warning(
                    f"LLM retry attempt {attempt + 1}/{self.max_retries} "
                    f"(pausing {wait}s) after: {last_exc}"
                )
            time.sleep(wait)
            try:
                return self.client.chat.completions.create(
                    model=self.model_name,
                    response_model=schema_class,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Text:\n\n{text_chunk}"}
                    ],
                    temperature=0.1,
                )
            except Exception as exc:
                last_exc = exc
                logging.warning(f"LLM call failed (attempt {attempt + 1}): {exc}")
        raise RuntimeError(
            f"LLM call permanently failed after {self.max_retries} attempts: {last_exc}"
        )

    def _split_markdown(self, markdown_text: str) -> List[str]:
        """
        Splits the Markdown document into sections, based on the level-2
        headings (`## `) produced by Docling in step 1.

        `re.split(r'(?=\\n## )', markdown_text)` is a "lookahead split": it
        cuts right BEFORE each "\\n## " without consuming that pattern (so
        every section keeps its own heading at the start).

        Sections shorter than 100 characters are ignored (likely orphaned
        headings with no real content, like an "Annex" mention immediately
        followed by another heading).
        """
        sections = re.split(r'(?=\n## )', markdown_text)
        return [sec.strip() for sec in sections if len(sec.strip()) > 100]

    def _calculate_tfidf(self, sections_text: List[str]):
        """
        Computes the TF-IDF (Term Frequency - Inverse Document Frequency)
        matrix over all sections of the document.

        For a beginner -- what is TF-IDF?
        It's a statistical measure (no AI, just counting) that answers the
        question: "which words are frequent IN this section, but RARE in
        the document's other sections?" A word that appears everywhere
        (like "regulation" in a regulatory document) gets a low score --
        it's not distinctive. A rare word specific to a single section (a
        precise technical acronym) gets a high score.

        This measure is then used to slip a "hint" into the prompt sent to
        the LLM (see `_get_top_keywords_for_section`), to help it avoid
        missing an important technical term.

        `TfidfVectorizer(stop_words='english', max_df=0.85)`:
          - `stop_words='english'` removes common English stop words
            ("the", "is", "and"...) that are never informative;
          - `max_df=0.85` ignores words present in more than 85% of
            sections -- too frequent to be discriminative.

        Returns `(None, None)` if the computation fails (e.g. a document
        with a single section, or an empty vocabulary after filtering) --
        this case is handled gracefully by the calling code.
        """
        try:
            vectorizer = TfidfVectorizer(stop_words='english', max_df=0.85)
            matrix = vectorizer.fit_transform(sections_text)
            return vectorizer, matrix
        except ValueError:
            return None, None

    def _get_top_keywords_for_section(self, tfidf_matrix, vectorizer, section_index: int, top_n: int = 20) -> List[str]:
        """
        Extracts the `top_n` words with the highest TF-IDF score for ONE
        given section (identified by its index in the section list).

        `row.argsort()[-top_n:][::-1]`: `argsort()` sorts indices from
        lowest to highest score; `[-top_n:]` takes the last `top_n` (i.e.
        the highest scores); `[::-1]` reverses the order to put the
        highest score first.
        """
        if tfidf_matrix is None:
            return []
        row = tfidf_matrix.getrow(section_index).toarray()[0]
        feature_names = vectorizer.get_feature_names_out()
        top_indices = row.argsort()[-top_n:][::-1]
        return [feature_names[idx] for idx in top_indices if row[idx] > 0]

    def process_single_document(self, input_json_path: Path, output_json_path: Path):
        """
        Orchestrates the full analysis of ONE document: global metadata,
        section splitting, TF-IDF computation, then section-by-section LLM
        analysis. Writes the enriched result to `output_json_path`.

        Walkthrough (for a beginner):
          1. Reads the `text_markdown` produced by step 1 (Docling).
          2. Sends the first 5000 characters to the LLM to infer the global
             metadata (regulator, type, year, summary) -- limited to the
             first 5000 characters because the introduction/table of
             contents of a regulatory document generally already contains
             all the needed info, and this avoids an expensive LLM call on
             an entire 200-page document.
          3. Splits the document into sections (`_split_markdown`) and
             computes TF-IDF (`_calculate_tfidf`) over all those sections.
          4. For each section: builds a custom prompt including that
             section's TF-IDF keywords as a hint, then calls the LLM to
             get tags + keywords + section summary.
          5. Saves everything into a single JSON file.

        Parameters:
            input_json_path  : path to the `*_docling.json` file (step 1
                                output) to analyze.
            output_json_path : path where the resulting `*_metadata.json`
                                file is written (input to step 2b, cleaning).
        """
        with open(input_json_path, "r", encoding="utf-8") as f:
            doc_data = json.load(f)

        full_markdown = doc_data.get("text_markdown", "")
        if not full_markdown:
            raise ValueError("Missing Markdown text in the JSON.")
        logging.info(f"|   Markdown text loaded: {len(full_markdown):,} characters "
                     f"(LLM model: {self.model_name}).")

        # 1. Global analysis (introduction)
        logging.info(f"|   -> Step 2a/3: extracting global metadata "
                     f"(first {min(5000, len(full_markdown))} characters sent to the LLM)...")
        t0 = time.time()
        global_meta = self._call_llm(
            text_chunk=full_markdown[:5000],
            schema_class=GlobalMetadata,
            system_prompt="Extract the overarching global metadata of this regulatory document."
        )
        logging.info(f"|     Global metadata OK in {time.time() - t0:.1f}s -- "
                     f"regulator={global_meta.regulator!r}, "
                     f"type={global_meta.document_type!r}, "
                     f"year={global_meta.reference_year}")

        # 2. Preparing the section split and TF-IDF
        logging.info("|   -> Step 2b/3: Markdown splitting + TF-IDF computation...")
        sections_text = self._split_markdown(full_markdown)
        vectorizer, tfidf_matrix = self._calculate_tfidf(sections_text)
        vocab_size = len(vectorizer.get_feature_names_out()) if vectorizer is not None else 0
        logging.info(f"|     {len(sections_text)} Markdown section(s) detected "
                     f"(TF-IDF vocabulary: {vocab_size} terms).")

        analyzed_sections = []

        # 3. Local analysis (section by section)
        logging.info(f"|   -> Step 2c/3: section-by-section LLM analysis "
                     f"({len(sections_text)} call(s) planned)...")
        n_ok, n_ko = 0, 0
        for i, section_body in enumerate(sections_text):
            preview = section_body.splitlines()[0][:80] if section_body else ""
            logging.info(f"|     [{i + 1}/{len(sections_text)}] "
                         f"{len(section_body):,} chars -- \"{preview}...\"")

            # Inject the TF-IDF hint into the prompt
            stat_keywords = self._get_top_keywords_for_section(tfidf_matrix, vectorizer, i)
            prompt = (
                "You are a regulatory data tagger. Extract conceptual tags and highly specific technical keywords.\n"
                f"HINT: Statistical analysis identified these terms as unique to this section: {', '.join(stat_keywords)}.\n"
                "Include these statistical terms in 'technical_keywords' if they are relevant, and add any missing ones."
            )

            try:
                t_sec = time.time()
                # Analyze the first 3000 characters of the section
                section_meta = self._call_llm(section_body[:3000], SectionAnalysis, prompt)
                section_dict = section_meta.model_dump()
                # ─────────────────────────────────────────────────────────────
                # FIX 1: we keep the full raw text of the section so the
                # chunker has real content to store in the PDR parents.
                # Without this, the `or section_summary` fallback produces
                # ONE-SENTENCE parents and caps the whole RAG's quality.
                # ─────────────────────────────────────────────────────────────
                section_dict["section_body"] = section_body
                analyzed_sections.append(section_dict)
                logging.info(f"|         OK in {time.time() - t_sec:.1f}s -- "
                             f"{len(section_dict.get('semantic_tags', []))} semantic tags, "
                             f"{len(section_dict.get('technical_keywords', []))} technical keywords.")
                n_ok += 1
            except Exception as e:
                logging.warning(f"|         WARNING: LLM failure on section {i + 1}: {e}")
                n_ko += 1

        logging.info(f"|     Sections analyzed: {n_ok} OK / {n_ko} failed "
                     f"(total {len(sections_text)}).")

        # 4. Final save
        final_result = {
            "source_file": doc_data.get("filename", input_json_path.name),
            "global_metadata": global_meta.model_dump(),
            "sections": analyzed_sections
        }

        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(final_result, f, ensure_ascii=False, indent=2)
        out_ko = output_json_path.stat().st_size / 1024
        logging.info(f"|   -> Step 2d/3: enriched JSON written ({output_json_path.name}, {out_ko:.1f} KB).")


# ==========================================
# SCRIPT ENTRY POINT
# ==========================================
def main():
    """
    Main function: analyzes ALL `*_docling.json` files not yet processed,
    with automatic resume on re-run.

    For a beginner -- why check the size of existing files?
    If this script has already run once on a file, we don't want to
    re-trigger expensive LLM calls (in time and GPU energy) for nothing.
    So we check whether a `_metadata.json` file already exists:
      - if it exists and is large enough (>= 1500 bytes), we consider it
        valid and move on to the next document (`continue`);
      - if it exists but is abnormally small (< 1500 bytes), it's
        probably the result of a previous crash that left an incomplete
        file -- we delete it and re-run the analysis for this document.

    This is a simple resume mechanism (not a real "checkpoint" like in
    step 3, but the principle is similar): this script can be interrupted
    and restarted at any time without losing already-completed work.
    """
    Config.create_directories()

    analyzer = DocumentAnalyzer(model_name="Phi4", gpu_pause_seconds=2)
    json_files = list(Config.PROCESSED_JSON_DIR.glob("*_docling.json"))

    logging.info("+- Step 2: Hybrid LLM + TF-IDF analysis -----------------")
    logging.info(f"| Input folder  : {Config.PROCESSED_JSON_DIR}")
    logging.info(f"| Output folder : {Config.ANALYZED_METADATA_DIR}")
    logging.info(f"| LLM model     : {analyzer.model_name} "
                 f"(GPU pause {analyzer.gpu_pause_seconds}s, retries {analyzer.max_retries})")

    if not json_files:
        logging.info("| No *_docling.json file to process.")
        logging.info("+----------------------------------------------------")
        return

    logging.info(f"| {len(json_files)} Docling file(s) detected.")

    n_ok, n_skip, n_ko = 0, 0, 0
    t_start = time.time()
    for idx, json_file in enumerate(json_files, 1):
        base_name = json_file.name.replace("_docling.json", "")
        output_file = Config.ANALYZED_METADATA_DIR / f"{base_name}_metadata.json"
        logging.info(f"| [{idx}/{len(json_files)}] -----------------------------")

        # Cleanup: if the file exists but is smaller than 1500 bytes
        # (an empty/truncated file from a previous crash), overwrite it.
        if output_file.exists():
            size = output_file.stat().st_size
            if size < 1500:
                logging.info(f"|   Corrupted file detected ({size} bytes < 1500), "
                             f"deleting {output_file.name}...")
                output_file.unlink()
            else:
                logging.info(f"|   Skipped (already processed, {size / 1024:.1f} KB): {base_name}")
                n_skip += 1
                continue

        try:
            t0 = time.time()
            logging.info(f"|   Starting hybrid processing for: {base_name}")
            analyzer.process_single_document(json_file, output_file)
            logging.info(f"|   Success for {base_name} "
                         f"(duration {time.time() - t0:.0f}s)")
            n_ok += 1
        except Exception as e:
            logging.error(f"|   FAILED on {base_name}: {str(e)}")
            n_ko += 1

    elapsed = time.time() - t_start
    logging.info(f"| Summary: {n_ok} processed, {n_skip} skipped, {n_ko} failed "
                 f"-- total duration {elapsed:.0f}s")
    logging.info("+----------------------------------------------------")


if __name__ == "__main__":
    main()
