#!/usr/bin/env python3
"""
rag_exporters.py - Generates human-readable output files.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
After `rag_query.py` has obtained an answer from the LLM, this file takes
care of formatting it so a human can read it comfortably:
  - `save_html(...)`: builds a standalone web page (`session.html`) with
    the answer, the sources used, and their relevance scores -- can be
    opened directly in a browser, with no server or internet connection
    required (all CSS and JavaScript are embedded in the file).
  - `save_csv(...)`: appends a row to a cumulative `session.csv` file, to
    keep a tabular history of every question asked (viewable in
    Excel/LibreOffice).

This file contains NO search or generation logic -- it only turns
already-computed data into a readable presentation.
"""
import csv
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List

CSV_FIELDS = [
    "run_id", "timestamp", "question_hash", "experiment_name",
    "temperature", "n_results", "min_score", "question", "expansions_used",
    "excerpts_count", "sources_used", "score_vector_avg", "score_bm25_avg",
    "score_crossenc_avg", "approx_tokens", "pdr_active", "hw_profile", "final_answer",
]


def _esc(text: str) -> str:
    """
    Escapes special HTML characters (`&`, `<`, `>`) and converts newlines
    into `<br>` tags.

    For a beginner -- why is this necessary?
    If a regulatory excerpt contains, say, the `<` character (e.g. "the
    ratio must be < 5%"), inserting it directly into HTML without escaping
    it would break the page (the browser would interpret `<5%` as the
    start of an HTML tag). `_esc(...)` neutralizes this risk by replacing
    these characters with their safe equivalent (`&lt;`, `&gt;`, `&amp;`).
    """
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")


def save_csv(results: List[Dict[str, Any]], out_dir: Path) -> Path:
    """
    Appends one or more rows to the cumulative `session.csv` file in
    `out_dir` (creates it with a header if it doesn't exist yet).

    For a beginner -- `csv.DictWriter`:
    Lets you write CSV rows from Python dictionaries, keeping only the
    keys listed in `CSV_FIELDS` (so if `results` contains other keys not
    relevant to the CSV, they're automatically dropped by the filter
    `{k: v for k, v in r.items() if k in CSV_FIELDS}`).

    The `"a"` (append) open mode means we ADD to the end of the existing
    file rather than overwriting it -- every call to this function
    therefore enriches a cumulative history of all past queries.
    """
    csv_path = out_dir / "session.csv"
    file_exists = csv_path.exists()
    csv_rows = [{k: v for k, v in r.items() if k in CSV_FIELDS} for r in results]
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerows(csv_rows)
    return csv_path


def save_html(results: List[Dict[str, Any]], question: str, out_dir: Path, hw_profile: str, gen_model: str) -> Path:
    """
    Builds and saves a standalone HTML page presenting the LLM's answer
    and the details of every source used.

    For a beginner -- how does this function actually work?
    It builds the HTML "by hand" via f-strings (no template engine like
    Jinja2): for each result in `results`, it generates a tab block
    (`tab_buttons`) and its content (`tab_panels`), inserting the scores,
    metadata, and text excerpts. The HTML, CSS, and a small JavaScript
    script (to make the tabs work when comparing several results) are all
    bundled into a single `session.html` file, with no external
    dependency -- it can be emailed or opened on any computer without
    installing anything.

    Parameters:
        results    : list of "result_data" dictionaries as built in
                      `rag_query.py` -- can contain SEVERAL results if you
                      want to compare different settings side by side
                      (each result becomes a clickable tab).
        question   : the question asked, displayed at the top of the page.
        out_dir    : folder where the `session.html` file is written.
        hw_profile, gen_model : informational fields (not currently used
                      in the HTML template, but kept in the signature for
                      future use).

    Returns the path of the created HTML file.
    """
    q_hash = results[0]["question_hash"] if results else "unknown"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    tab_buttons, tab_panels = "", ""
    RUN_COLORS = ["#4f8ef7", "#e67e22", "#27ae60", "#8e44ad"]

    for i, r in enumerate(results):
        active = "active" if i == 0 else ""
        color = RUN_COLORS[i % len(RUN_COLORS)]

        tab_buttons += (
            f'<button class="tab-btn {active}" style="--run-color:{color}" '
            f'onclick="switchTab({i})" id="tab-btn-{i}">'
            f'#{r["run_id"]} {r["experiment_name"]}'
            f'<span class="tab-score">{r["score_crossenc_avg"]:.3f}</span></button>\n'
        )

        sources_html = ""
        for si, chunk in enumerate(r.get("chunks_detail", [])):
            titre = chunk.get("section_title") or chunk.get("source_file", "?")
            regulator = chunk.get("regulator", "")
            doc_type = chunk.get("document_type", "")
            score_ce = chunk.get("score_ce", 0)
            score_vec = chunk.get("score_vec", 0)
            score_bm25 = chunk.get("score_bm25", 0)
            score_pct = max(0, min(100, int(score_ce * 100)))
            pdr_badge = '<span class="badge badge-pdr">PDR</span>' if chunk.get("pdr_active") else ""

            # Translation badge if the query was translated
            lang_badge = ""
            if chunk.get("query_translated"):
                lang = (chunk.get("query_lang") or "?").upper()
                lang_badge = f'<span class="badge badge-lang">{lang}→EN</span>'

            meta_items = []
            for lbl, key in [("Regulator", "regulator"), ("Type", "document_type"), ("Year", "reference_year"),
                             ("Tags", "semantic_tags"), ("Keywords", "technical_keywords")]:
                val = chunk.get(key, "")
                if val:
                    meta_items.append(f'<span class="meta-pill"><b>{lbl}</b> {_esc(str(val))}</span>')

            meta_pills = "\n".join(meta_items)
            excerpt_text = _esc(chunk.get("text", ""))

            sources_html += f"""
            <details class="source-card" {'open' if si == 0 else ''}>
              <summary class="source-summary">
                <span class="source-rank">#{si + 1}</span>
                <span class="source-title">{_esc(titre)}</span>
                <span class="source-meta-inline">{_esc(doc_type)} · {_esc(regulator)}</span>
                <span class="score-bar-wrap">
                  <span class="score-bar" style="width:{score_pct}%"></span>
                  <span class="score-val">CE {score_ce:.3f}</span>
                </span>
                <span class="score-detail">Vec {score_vec:.4f} · BM25 {score_bm25:.4f}</span>
                {pdr_badge}{lang_badge}
              </summary>
              <div class="source-body">
                <div class="meta-pills">{meta_pills}</div>
                <div class="source-excerpt">{excerpt_text}</div>
              </div>
            </details>"""

        # Average vector and BM25 scores for the metrics bar
        chunks_detail = r.get("chunks_detail", [])
        avg_vec = (sum(c.get("score_vec", 0) for c in chunks_detail) / len(chunks_detail)) if chunks_detail else 0
        avg_bm25 = (sum(c.get("score_bm25", 0) for c in chunks_detail) / len(chunks_detail)) if chunks_detail else 0
        first_chunk = chunks_detail[0] if chunks_detail else {}
        lang_info = ""
        if first_chunk.get("query_translated"):
            lang_info = f'<span class="metric"><b>Language</b> {(first_chunk.get("query_lang") or "?").upper()}→EN</span>'

        metrics_html = f"""
        <div class="metrics-bar">
          <span class="metric"><b>Sources</b> {r['excerpts_count']}</span>
          <span class="metric"><b>Avg CE</b> {r['score_crossenc_avg']:.3f}</span>
          <span class="metric"><b>Avg Vec</b> {avg_vec:.4f}</span>
          <span class="metric"><b>Avg BM25</b> {avg_bm25:.4f}</span>
          <span class="metric"><b>PDR</b> {r['pdr_active']}</span>
          {lang_info}
        </div>"""

        answer_html = r["final_answer"]
        for level, color_cls in [("HIGH", "high"), ("MEDIUM", "medium"), ("LOW", "low")]:
            answer_html = answer_html.replace(f"[{level}]", f'<span class="conf {color_cls}">[{level}]</span>')

        tab_panels += f"""
        <div class="tab-panel {active}" id="tab-panel-{i}" style="--run-color:{color}">
          {metrics_html}
          <div class="answer-block"><div class="answer-text">{answer_html}</div></div>
          <div class="sources-section">{sources_html}</div>
        </div>"""

    # Full HTML template with embedded CSS
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><style>
    body {{ font-family: sans-serif; background: #f7f6f3; padding: 20px; margin: 0; }}
    h2 {{ font-size: 1.2em; margin-bottom: 8px; }}
    .tab-btn {{
      display: inline-block; padding: 6px 14px; margin-right: 6px; margin-bottom: 10px;
      border: 2px solid var(--run-color); border-radius: 5px; background: white;
      color: var(--run-color); font-size: 0.85em; font-weight: 600; cursor: pointer;
      transition: background 0.15s, color 0.15s;
    }}
    .tab-btn.active {{ background: var(--run-color); color: white; }}
    .tab-btn .tab-score {{ margin-left: 8px; opacity: 0.8; font-weight: 400; }}
    .tab-panel {{ display: none; }} .tab-panel.active {{ display: block; }}
    .metrics-bar {{
      display: flex; flex-wrap: wrap; gap: 10px; background: white;
      border-radius: 5px; padding: 10px 14px; margin-bottom: 16px;
      border-left: 4px solid var(--run-color);
    }}
    .metric {{ font-size: 0.82em; color: #444; }}
    .metric b {{ color: #222; }}
    .source-card {{ background: white; margin-bottom: 10px; border-radius: 5px; padding: 10px; border: 1px solid #e0ddd8; }}
    .source-summary {{ cursor: pointer; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .source-rank {{ font-weight: 700; color: #888; min-width: 26px; }}
    .source-title {{ font-weight: 600; flex: 1; }}
    .source-meta-inline {{ font-size: 0.8em; color: #888; }}
    .score-bar-wrap {{ display: inline-flex; align-items: center; gap: 5px; }}
    .score-bar {{ display: inline-block; height: 6px; border-radius: 3px; background: var(--run-color, #4f8ef7); min-width: 2px; max-width: 80px; }}
    .score-val {{ font-size: 0.78em; font-weight: 600; color: #555; }}
    .score-detail {{ font-size: 0.75em; color: #aaa; }}
    .badge {{ font-size: 0.72em; padding: 2px 6px; border-radius: 3px; font-weight: 600; }}
    .badge-pdr {{ background: #e8f4fd; color: #1a6fa8; }}
    .badge-lang {{ background: #fff3e0; color: #b35c00; }}
    .source-body {{ margin-top: 10px; }}
    .meta-pills {{ margin-bottom: 8px; }}
    .conf {{ font-weight: bold; padding: 2px 5px; border-radius: 3px; font-size: 0.8em; }}
    .conf.high {{ background: #d4edda; color: #155724; }}
    .conf.medium {{ background: #fff3cd; color: #856404; }}
    .conf.low {{ background: #f8d7da; color: #721c24; }}
    .meta-pill {{ background: #eee; padding: 3px 6px; font-size: 0.8em; margin-right: 5px; border-radius: 3px; }}
    .answer-block {{ background: white; padding: 20px; border-radius: 5px; border-left: 4px solid var(--run-color); margin-bottom: 20px; }}
    .source-excerpt {{ background: #fafaf8; padding: 10px; font-family: monospace; white-space: pre-wrap; font-size: 0.85em; border-radius: 3px; margin-top: 6px; }}
    </style></head><body>
    <h2>RAG Réglementaire — {timestamp}</h2>
    <p><b>Question:</b> {question}</p>
    <div style="margin-bottom: 20px;">{tab_buttons}</div>
    {tab_panels}
    <script>
    function switchTab(idx) {{
      document.querySelectorAll('.tab-btn').forEach((b,i) => b.classList.toggle('active', i === idx));
      document.querySelectorAll('.tab-panel').forEach((p,i) => p.classList.toggle('active', i === idx));
    }}
    </script>
    </body></html>"""

    html_path = out_dir / "session.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path
