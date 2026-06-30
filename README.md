# Regulatory RAG — A Fully Local RAG Pipeline for Regulatory Documents

A 5-step Retrieval-Augmented Generation pipeline that turns a folder of
regulatory PDFs (central bank guidelines, EBA/ECB/ACPR publications,
financial regulation manuals…) into a question-answering system — with
hybrid search, Parent-Document Retrieval, and cross-encoder reranking,
running **100% on your own machine** via [Ollama](https://ollama.com) and
[ChromaDB](https://www.trychroma.com/). No PDF, no chunk, no question ever
leaves the machine.

```
PDF  -->  Docling extraction  -->  LLM tagging  -->  cleanup  -->  chunk + embed  -->  hybrid search  -->  answer
```

## Why this project

Most RAG tutorials stop at "embed your docs, query a vector store." This
one is closer to what a real deployment on sensitive documents actually
needs:

- **Hybrid retrieval**: BM25 (exact keywords, article numbers, acronyms)
  fused with vector search (semantic meaning) via Reciprocal Rank Fusion,
  then refined with a cross-encoder reranker.
- **Parent-Document Retrieval**: search with small, precise chunks;
  answer with the full section they came from, so the LLM never loses
  context.
- **Structured LLM extraction**: `instructor` + Pydantic force the local
  LLM to return validated, typed metadata (regulator, document type,
  year, tags) instead of fragile free-text parsing.
- **Bilingual-aware search**: French/English-aware BM25 tokenization
  (accent stripping, stopwords) and automatic query translation, since
  the embedding model is mostly English-trained but the source documents
  are French.
- **Built-in diagnostics**: a dedicated tool traces any keyword through
  every pipeline stage to pinpoint exactly where a retrieval miss
  happens, instead of guessing from the final answer alone.
- **Confidence-aware answers**: every claim in the generated answer is
  tagged `[HIGH]`/`[MEDIUM]`/`[LOW]` and cites its exact source chunk.

## Quick start

```bash
pip install -e .
export RAG_DATA_DIR=/path/to/storage   # optional, defaults to ./data
ollama pull nomic-embed-text && ollama pull phi4 && ollama pull qwen2.5:14b

# Drop PDFs into $RAG_DATA_DIR/data/raw/, then:
python src/1_extractors/pdf_extractor.py
python src/2_analyzers/metadata_processor.py
python src/2_analyzers/quality_analyzer.py
python src/3_chunkers/chunker.py
python src/5_query/rag_query.py "What are the AnaCredit reporting obligations?"
```

See [`INSTALL.md`](INSTALL.md) for full setup details and
[`DOCUMENTATION.md`](DOCUMENTATION.md) for the complete architecture
walkthrough, design rationale, and glossary.

## Pipeline overview

| Step | Script | What it does |
| --- | --- | --- |
| 1   | `pdf_extractor.py` | Docling converts PDFs into structured Markdown (headings, tables preserved) |
| 2a  | `metadata_processor.py` | Local LLM extracts regulator/type/year + per-section tags & keywords, with TF-IDF hints |
| 2b  | `quality_analyzer.py` | Deterministic cleanup of LLM-generated tags (stopwords, noise filtering) |
| 3   | `chunker.py` | Splits into parent/child chunks, embeds children via Ollama, indexes into ChromaDB |
| 5   | `rag_query.py` | Hybrid search (BM25 + vector + RRF + cross-encoder) → LLM answer with citations |

Auxiliary tools: `quality_chunker.py` (ChromaDB audit), `rag_diagnostic.py`
(keyword tracer), `reset_pipeline.py` (selective data reset).

## Tech stack

Docling · Ollama · ChromaDB · LangChain text splitters · `instructor` +
Pydantic · scikit-learn (TF-IDF) · rank-bm25 · sentence-transformers
(cross-encoder) · PyTorch

## Suggested GitHub topics

`rag` · `retrieval-augmented-generation` · `ollama` · `chromadb` ·
`local-llm` · `regtech` · `docling` · `hybrid-search` · `bm25` ·
`vector-search` · `cross-encoder` · `parent-document-retrieval` ·
`python` · `qwen` · `phi` · `nomic-embed-text` · `ms-marco-minilm`

## License

Add your license of choice here (e.g. MIT, Apache 2.0) before publishing.

## Disclaimer

This is a personal/research project for querying regulatory documentation
and is **not** a substitute for legal or compliance advice. Always verify
generated answers against the original source documents.
