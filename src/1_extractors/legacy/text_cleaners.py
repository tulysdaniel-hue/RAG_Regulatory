# src/1_extractors/legacy/text_cleaners.py
#
# Used only by the legacy pdf_engine.py (see that file's module docstring).
import re

PDF_MIN_BLOCK_LENGTH = 4


def xml_safe_text(text: str) -> str:
    """Strips characters that are incompatible with XML/DOCX."""
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    text = re.sub(r'[\ue000-\uf8ff]', ' ', text)
    return text


def clean_pdf_linebreaks(text: str) -> str:
    """Merges spurious line breaks introduced by PDF text extraction."""
    lines = text.split('\n')
    result = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        while (
                i + 1 < len(lines)
                and stripped
                and len(stripped) > PDF_MIN_BLOCK_LENGTH
                and not re.search(r'[.!?:»\]\)]\s*$', stripped)
                and not stripped.endswith('-')
                and lines[i + 1].strip()
        ):
            next_s = lines[i + 1].strip()
            if next_s and (
                    next_s[0].islower()
                    or re.match(
                r'^(and|or|but|the|a |an |of |in |to |that|which|who|'
                r'as |at |by |on |for |with|from|this|these|those|their|'
                r'its|is |are |was |were |has |have |had |not |can |will |'
                r'would |could |should )', next_s, re.I)
            ):
                stripped = stripped.rstrip() + ' ' + next_s
                i += 1
            else:
                break
        result.append(stripped)
        i += 1

    text = '\n'.join(result)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text


def clean_extracted_text(text: str) -> str:
    """Full normalization pipeline applied after raw physical extraction."""
    text = xml_safe_text(text)
    text = text.replace('\u00ad', '')
    text = re.sub(r'(\w)-\n([a-z])', r'\1\2', text)
    text = clean_pdf_linebreaks(text)

    # Remove stray digit fragments (e.g. footnote markers, page numbers
    # glued to the end of a sentence).
    text = re.sub(r'(?<=[a-z.,;:])\d{1,3}(?=[\s\n])', '', text)
    text = re.sub(r'^\s*\d{1,4}\s*$', '', text, flags=re.MULTILINE)

    # Targeted deduplication: only short, repetitive blocks (headers/footers).
    # Long paragraphs are never deduplicated: regulatory clauses can
    # legitimately repeat verbatim across several sections of the same text.
    paragraphs = re.split(r'\n{2,}', text)
    seen_short = set()
    deduped = []
    for p in paragraphs:
        key = re.sub(r'\s+', ' ', p.strip()).lower()
        # Conservative threshold: only short blocks (< 200 chars) are treated
        # as repetitive headers/footers. Substantial paragraphs are always kept.
        if key and len(key) <= 200 and key in seen_short:
            continue
        if key and len(key) <= 200:
            seen_short.add(key)
        deduped.append(p)
    text = '\n\n'.join(deduped)

    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r' +\n', '\n', text)
    return text.strip()
