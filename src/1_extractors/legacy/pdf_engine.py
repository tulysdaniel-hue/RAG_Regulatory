# src/1_extractors/legacy/pdf_engine.py
#
# LEGACY / NOT USED IN THE ACTIVE PIPELINE
# -----------------------------------------
# This module was an earlier, lighter-weight PDF extraction approach
# (PyMuPDF text extraction + Tesseract OCR fallback) that predates the
# switch to Docling in pdf_extractor.py. Docling understands page layout
# (titles, tables, paragraphs) and produces much cleaner Markdown, so it
# became the primary extractor. This file is kept as a potential fallback
# for very large scanned PDFs where Docling's layout model would be slower
# than a direct OCR pass, but nothing in the active pipeline imports it.
import logging
from pathlib import Path
from .text_cleaners import clean_extracted_text

logger = logging.getLogger(__name__)

OCR_DPI = 150
OCR_FALLBACK_THRESHOLD = 50

LANG_MAP = {
    "fr": ("fra", "french"), "en": ("eng", "english"),
    "de": ("deu", "german"), "es": ("spa", "spanish"),
    "it": ("ita", "italian"),
}


def detect_language(text: str) -> str:
    try:
        from langdetect import detect
        lang = detect(text[:2000])
        return lang if lang in LANG_MAP else "en"
    except Exception as exc:
        logger.warning(f"Language detection failed: {exc} — defaulting to 'en'.")
        return "en"


def ocr_image(img, lang: str = "en") -> str:
    try:
        import pytesseract
        tess_lang = LANG_MAP.get(lang, ("eng", "english"))[0]
        return pytesseract.image_to_string(img, lang=tess_lang, config="--psm 3")
    except ImportError:
        logger.error("pytesseract is not installed — OCR is unavailable.")
        return ""
    except Exception as exc:
        logger.warning(f"OCR failed ({lang}): {exc}")
        return ""


def extract_pdf(path: Path, file_hash: str) -> tuple[str, int, str]:
    """Extracts text, places image anchors, and returns (cleaned_text, page_count, detected_lang)."""
    import fitz
    doc = fitz.open(str(path))
    nb_pages = len(doc)
    pages = []
    ocr_count = 0
    ocr_failures = 0
    img_global_count = 0

    # Sample a few pages for language detection
    sample_text = "".join(
        [doc[i].get_text("text") for i in range(min(3, nb_pages)) if len(doc[i].get_text("text").strip()) > 100]
    )
    lang = detect_language(sample_text) if sample_text else "en"

    for page_num, page in enumerate(doc):
        blocks = page.get_text("blocks")
        blocks_sorted = sorted(blocks, key=lambda b: (round(b[1] / 10), b[0]))

        page_text_blocks = []
        for b in blocks_sorted:
            if b[6] == 1:  # Image block
                img_global_count += 1
                page_text_blocks.append(f"[[PENDING_IMAGE_EXTRACTION:{file_hash}_img_{img_global_count}]]")
            elif b[6] == 0:  # Text block
                text_block = b[4].strip()
                if len(text_block) >= 4:
                    page_text_blocks.append(text_block)

        page_text = "\n\n".join(page_text_blocks)

        if len(page_text.strip()) >= OCR_FALLBACK_THRESHOLD:
            pages.append(page_text)
        else:
            # OCR fallback for scanned pages with little/no extractable text
            try:
                from PIL import Image
                import io
                mat = fitz.Matrix(OCR_DPI / 72, OCR_DPI / 72)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = ocr_image(img, lang)
                if ocr_text.strip():
                    pages.append(ocr_text)
                    ocr_count += 1
                else:
                    logger.warning(f"Page {page_num + 1}/{nb_pages}: OCR produced no text.")
                    ocr_failures += 1
                del img
            except ImportError:
                logger.error("PIL is not installed — OCR fallback unavailable for page %d.", page_num + 1)
            except Exception as exc:
                logger.error(f"OCR error on page {page_num + 1}/{nb_pages}: {exc}")
                ocr_failures += 1

    doc.close()

    if ocr_count:
        logger.info(f"OCR: {ocr_count}/{nb_pages} page(s) rasterized.")
    if ocr_failures:
        logger.warning(f"OCR: {ocr_failures} page(s) failed — text may be missing.")

    raw_text = "\n\n".join(pages)
    cleaned_text = clean_extracted_text(raw_text)
    return cleaned_text, nb_pages, lang
