"""
pdf_extractor.py - Pipeline step 1: PDF extraction.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
This script reads every PDF in `data/raw/`, and for each one:
  1. Uses Docling (an AI library) to "read" the PDF the way a human would:
     recognizing headings, paragraphs, tables -- not just dumping raw text.
  2. Converts the result into clean Markdown (the same format used on
     GitHub: "## Title", "**bold**", etc.).
  3. Saves everything to a JSON file, ready to be read by pipeline step 2
     (LLM analysis).

WHY DOCLING AND NOT A SIMPLE TEXT-EXTRACTION LIBRARY?
------------------------------------------------------------------------
A "dumb" text extraction (like `pdfplumber` or `PyPDF2`) returns all the
text on a page without knowing what's a heading, a table, or a footnote.
Docling uses a deep learning model trained to *understand visual page
layout*, which produces Markdown far more faithful to the document's real
structure -- essential for the LLM in the next step to correctly
understand where each section starts and ends.

HOW TO RUN THIS SCRIPT:
-----------------------------
    python src/1_extractors/pdf_extractor.py

It automatically reads every `*.pdf` in `Config.RAW_DATA_DIR` and writes
two files per PDF to the configured output folders (see `config.py`):
  - a `.json` file (consumed by pipeline step 2);
  - a `.md` file (purely so a human can visually review the result and
    check that the extraction didn't miss anything).
"""
import logging
import json
import time
from pathlib import Path
import sys

# WARNING: configure logging BEFORE any heavy import (docling):
# Docling and its dependencies install their own handler on the root
# logger as soon as they're imported. Without `force=True`, our
# basicConfig call would be a no-op and Docling's date/time format would
# override every console message.
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s',
    force=True,
)

# Import config
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config import Config

from docling.document_converter import DocumentConverter


class DoclingExtractor:
    """
    Wraps the Docling converter.

    WHY A CLASS RATHER THAN STANDALONE FUNCTIONS?
    Loading the Docling model (`DocumentConverter()`) is a relatively
    expensive operation (a few seconds). If this were done for every PDF
    processed, that time would be wasted needlessly. By putting this
    initialization in `__init__`, it happens ONLY ONCE (when the
    `DoclingExtractor()` object is created), then reused for every PDF
    processed afterwards via `process_pdf(...)`.
    """

    def __init__(self):
        """
        Loads Docling's layout model into memory.

        This step can take several seconds the first time (the model has
        to be loaded from disk). This is normal and expected.
        """
        logging.info("+- Step 1: Docling extraction --------------------------")
        logging.info("| Initializing the Docling converter (local layout model)...")
        t0 = time.time()
        # Initialize the converter (runs locally)
        self.converter = DocumentConverter()
        logging.info(f"| Converter ready in {time.time() - t0:.1f}s.")

    def process_pdf(self, pdf_path: Path) -> dict:
        """
        Converts ONE PDF into a Python dict ready to be saved as JSON.

        Parameters:
            pdf_path: path to the PDF file to process (a `Path` object,
                      the modern and more convenient equivalent of a plain
                      string for handling paths).

        Returns:
            A dict with the keys:
              - "filename"          : original file name.
              - "text_markdown"     : the full text, already formatted as
                                      Markdown (## headings, paragraphs...).
              - "docling_raw_json"  : Docling's full structural tree, kept
                                      "just in case" for future more
                                      advanced use (not currently reused by
                                      later steps).
              - "metadata"          : basic information (page count).
        """
        size_mo = pdf_path.stat().st_size / (1024 * 1024)
        logging.info(f"| > Visual analysis of: {pdf_path.name} ({size_mo:.2f} MB)")

        # 1. The conversion itself (does both textual and structural extraction)
        #    `self.converter.convert(...)` is Docling's main call: it reads
        #    the PDF, identifies its layout (headings, paragraphs, tables),
        #    and returns a `result.document` object holding that analysis.
        t0 = time.time()
        result = self.converter.convert(pdf_path)
        doc = result.document
        logging.info(f"|   Docling conversion done in {time.time() - t0:.1f}s "
                     f"({len(doc.pages)} page(s) detected).")

        # 2. Direct export to clean Markdown (without useless headers/footers)
        #    `export_to_markdown()` turns Docling's structural analysis
        #    into readable Markdown text -- this is the text that will be
        #    read by the LLM in pipeline step 2.
        markdown_text = doc.export_to_markdown()
        n_chars = len(markdown_text)
        n_h2 = markdown_text.count("\n## ")
        logging.info(f"|   Markdown export: {n_chars:,} characters, "
                     f"{n_h2} level-## heading(s) detected.")

        # 3. Retrieving the native structure
        # Docling already knows what's a heading (H1, H2) vs. a paragraph

        # Build our standardized output JSON for the rest of the RAG pipeline
        document_data = {
            "filename": pdf_path.name,
            "document_type": "PDF",
            "text_markdown": markdown_text,  # The final, well-formatted text
            "docling_raw_json": doc.export_to_dict(),  # Full structural tree kept just in case
            "metadata": {
                "page_count": len(doc.pages),
            }
        }

        return document_data


def process_all_raw_pdfs():
    """
    Main function: processes ALL PDFs in the `raw/` folder in a single run.

    For a beginner -- step-by-step walkthrough:
      1. Makes sure all output directories exist (`Config.create_directories()`).
      2. Looks for every `*.pdf` file in `Config.RAW_DATA_DIR`.
      3. Creates ONE `DoclingExtractor` instance (reused for all PDFs, see
         the comment in the class for why).
      4. For each PDF: extracts its content, writes a `.json` (for pipeline
         step 2) and a `.md` (for human review), then logs the result.
      5. If a PDF fails (corrupted PDF, out-of-memory, ...), the error is
         caught (`try/except`) and logged, but the script keeps going with
         the next PDF instead of stopping entirely -- one problematic PDF
         should never block processing of the others.
    """
    Config.create_directories()
    input_dir = Config.RAW_DATA_DIR
    output_dir = Config.PROCESSED_DATA_DIR / "json"
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = list(input_dir.glob("*.pdf"))
    if not pdf_files:
        logging.info(f"| No PDF found in: {input_dir}")
        logging.info("+--------------------------------------------------------")
        return

    total_mo = sum(p.stat().st_size for p in pdf_files) / (1024 * 1024)
    logging.info(f"| {len(pdf_files)} PDF(s) found in {input_dir} "
                 f"(total volume: {total_mo:.1f} MB)")
    logging.info(f"| JSON output folder   : {output_dir}")
    logging.info(f"| Audit output folder  : {Config.ANALYZED_DATA_DIR}")

    extractor = DoclingExtractor()

    n_ok, n_ko = 0, 0
    t_start = time.time()
    for idx, pdf_file in enumerate(pdf_files, 1):
        logging.info(f"| [{idx}/{len(pdf_files)}] -----------------------------")
        try:
            # Extraction
            t0 = time.time()
            data = extractor.process_pdf(pdf_file)

            # Save the JSON for the next step (Chunking)
            output_file = output_dir / f"{pdf_file.stem}_docling.json"
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            json_ko = output_file.stat().st_size / 1024
            logging.info(f"|   JSON written  : {output_file.name} ({json_ko:.1f} KB)")

            # Save an MD file for direct human visual review
            md_file = Config.ANALYZED_DATA_DIR / f"{pdf_file.stem}_audit.md"
            with open(md_file, "w", encoding="utf-8") as f:
                f.write(data["text_markdown"])
            logging.info(f"|   Audit MD written: {md_file.name}")

            logging.info(f"|   OK Success for {pdf_file.name} "
                         f"(total processing time: {time.time() - t0:.1f}s)")
            n_ok += 1

        except Exception as e:
            # Any exception is caught here on purpose: a corrupted or
            # overly complex PDF must not interrupt processing of the
            # remaining PDFs in the list.
            logging.error(f"|   FAILED on {pdf_file.name}: {str(e)}")
            n_ko += 1

    elapsed = time.time() - t_start
    logging.info(f"| Summary: {n_ok} succeeded, {n_ko} failed -- total duration {elapsed:.0f}s "
                 f"(avg. {elapsed / max(len(pdf_files), 1):.1f}s/PDF)")
    logging.info("+--------------------------------------------------------")


if __name__ == "__main__":
    # This block only runs if this file is executed directly
    # (`python pdf_extractor.py`), not when it's imported from another
    # script (`from pdf_extractor import DoclingExtractor`). This is a
    # standard Python convention to make a file both runnable and
    # importable.
    process_all_raw_pdfs()
