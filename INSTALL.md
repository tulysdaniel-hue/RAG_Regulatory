# Installation

## 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) running locally (`ollama serve`), with these models pulled:
  ```bash
  ollama pull nomic-embed-text   # embeddings (step 3 + step 5)
  ollama pull phi4               # LLM analysis (step 2) — or any model you prefer
  ollama pull qwen2.5:14b        # generation model (step 5, "high" hardware profile)
  ```
- (Optional, for OCR fallback on scanned PDFs via the legacy extractor) [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system.

## 2. Install the package

```bash
# From the project root (where pyproject.toml lives)
pip install -e .
```

Once installed, every script can import `config` directly:

```python
from config import Config   # works anywhere under src/
```

## 3. Configure storage paths (optional)

By default, all data (raw PDFs, intermediate JSON, ChromaDB store) is
created under `<project_root>/data/`. To use a different disk (recommended
for real document collections), set:

```bash
export RAG_DATA_DIR=/path/to/your/storage
```

Run `python config.py` to verify the resolved paths and create the
directory tree.

## 4. Configure Ollama / model paths (optional)

These all have sensible local defaults and rarely need changing:

```bash
export OLLAMA_BASE_URL=http://localhost:11434/api   # point at a remote Ollama instance if needed
export RAG_CROSS_ENCODER_PATH=cross-encoder/ms-marco-MiniLM-L-6-v2  # local path or HF Hub id
```

## 5. Run the pipeline

```bash
# Drop your PDFs into $RAG_DATA_DIR/data/raw/, then:
python src/1_extractors/pdf_extractor.py
python src/2_analyzers/metadata_processor.py
python src/2_analyzers/quality_analyzer.py
python src/3_chunkers/chunker.py
python src/5_query/rag_query.py "What are the AnaCredit reporting obligations?"
```

See `DOCUMENTATION.md` for full pipeline details, architecture, and design rationale.
