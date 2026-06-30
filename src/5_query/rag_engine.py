#!/usr/bin/env python3
"""
rag_engine.py - Search and generation engine for pipeline step 5.

WHAT THIS FILE DOES (for a beginner):
--------------------------------------
This file contains all the search and generation LOGIC, but NO `main()`
function and no command-line argument handling -- it's `rag_query.py`
that orchestrates all of that and calls the functions defined here. This
separation (the "engine" on one side, the "entry point" on the other)
makes it possible to reuse this engine elsewhere (e.g. a future web
interface) without duplicating code.

KEY CONCEPT: HYBRID SEARCH
----------------------------------------
The most important function in this file is `RAGEngine.retrieve(...)`. It
combines TWO different ways of searching through the documents:

  1. VECTOR (semantic) search: turns the question into a numerical vector
     (embedding) and finds the fragments whose vector is "closest" -- i.e.
     whose MEANING is close, even if the exact wording differs (e.g.
     "reporting obligations" finds a text talking about "periodic
     disclosure requirements").

  2. BM25 (keyword) search: a classic, pre-AI statistical algorithm that
     finds fragments containing the SAME WORDS as the question -- excellent
     for very precise terms (an article number, an acronym) that an
     embedding might not distinguish finely.

These two result sets are then combined (RRF fusion) and refined by a
"cross-encoder" (a model that reads the question AND the text together to
give a more accurate relevance score than vector similarity alone).

This "hybrid search + reranking" approach is widely considered a current
best practice for building a reliable RAG system.
"""
import hashlib
import logging
import os
import pickle
import re
import unicodedata
import requests
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from rank_bm25 import BM25Okapi
import torch

# Base URL of the local Ollama server. Override with OLLAMA_BASE_URL if
# Ollama runs on a different host/port (e.g. a separate GPU machine).
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/api")
logger = logging.getLogger(__name__)

# Languages for which translation into English is applied before any
# search (nomic-embed-text is mainly English-centric).
_TRANSLATE_FROM = {"fr", "de", "es", "it", "nl", "pt"}


# ═══════════════════════════════════════════════════════════════════════
# FIX 5 — BM25 tokenization adapted for French
# ═══════════════════════════════════════════════════════════════════════
# The previous tokenization (`text.lower().split()`) treated "default" and
# "defaults" as different tokens, kept accents (so a query typed without
# accents wouldn't match), and polluted the index with the most frequent
# French stopwords. This new tokenization:
#   1. normalizes accents (NFKD + removal of combining marks),
#   2. lowercases the text,
#   3. splits on Unicode alphanumeric characters (\w+),
#   4. filters common FR/EN stopwords and single-character tokens.
# It MUST be used identically at indexing time and at query time.
# ═══════════════════════════════════════════════════════════════════════

# Tokenizer version identifier -- used as a signature in the BM25 cache to
# automatically invalidate caches built with an older tokenization (see
# FIX 4). Bump this whenever the `tokenize_bm25` function changes.
BM25_TOKENIZER_VERSION = "v2-fr"

_STOPWORDS_BM25 = {
    # French
    "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou", "mais",
    "ne", "pas", "que", "qui", "quoi", "dont", "ce", "ces", "cet", "cette",
    "il", "elle", "ils", "elles", "on", "nous", "vous",
    "son", "sa", "ses", "leur", "leurs", "mon", "ma", "mes", "notre", "votre",
    "au", "aux", "en", "dans", "sur", "sous", "par", "pour", "avec", "sans",
    "est", "sont", "etait", "ete", "etre", "ont", "avait", "avoir",
    # English
    "the", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been",
    "of", "in", "on", "at", "by", "for", "with", "from", "as", "to",
    "this", "that", "these", "those", "it", "its", "they", "them",
}


def tokenize_bm25(text: str) -> List[str]:
    """
    FR/EN tokenization for BM25.

    Strips accents, lowercases, splits on Unicode alphanumeric characters,
    and filters out common stopwords and single-character tokens.

    MUST be applied identically at indexing time and at query time -- the
    slightest mismatch between the two breaks BM25 matching.
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    tokens = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS_BM25]


def _detect_lang(text: str) -> str:
    """
    Detects the language of a short text (the first 500 characters are
    usually enough) via the `langdetect` library.

    Returns the ISO 639-1 code of the detected language (e.g. "fr" for
    French, "en" for English), or "en" by default if detection fails (text
    too short, mixed languages...).
    """
    try:
        from langdetect import detect
        return detect(text[:500])
    except Exception:
        return "en"


@dataclass
class HardwareProfile:
    """
    Describes the detected hardware profile (GPU or CPU) and the
    models/parameters suited to that profile.

    For a beginner -- `@dataclass` is a Python shortcut that automatically
    generates the constructor (`__init__`) from the fields declared below,
    avoiding having to write `def __init__(self, device, profile_name,
    ...): self.device = device; ...` by hand -- a lot less boilerplate for
    a simple "info card".
    """
    device: str               # "cuda" (NVIDIA GPU) or "cpu"
    profile_name: str         # "high" or "mid" -- used only for display/logs
    generation_model: str     # Ollama model used to generate answers
    embed_model: str          # Ollama model used for embeddings
    n_expansions: int         # reserved for future query expansion (not currently used)
    vector_candidates: int    # number of candidates retrieved by vector search/BM25


def detect_hardware(force_profile: str = "") -> HardwareProfile:
    """
    Automatically detects whether an NVIDIA GPU is available and chooses a
    suitable hardware profile ("high" if plenty of free VRAM, "mid"
    otherwise).

    For a beginner:
      - `torch.cuda.is_available()` simply answers "is there an NVIDIA GPU
        usable by PyTorch on this machine?".
      - `nvidia-smi` is a command-line tool provided by NVIDIA to query GPU
        status (free memory, temperature...). It's called here via
        `subprocess.run(...)` to get the free VRAM in megabytes.
      - If free VRAM is >= 10,000 MB (10 GB), the "high" profile is chosen
        (a larger generation model, so more accurate but heavier);
        otherwise the "mid" profile (a lighter model).

    Parameter:
        force_profile: if non-empty and matching an existing key ("high"
                         or "mid"), forces that profile without running
                         hardware detection -- useful for testing or to
                         impose specific behavior regardless of the
                         actually available hardware.
    """
    vram_free = 0
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
        try:
            res = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True)
            vram_free = int(res.stdout.strip())
        except Exception:
            pass

    PROFILES = {
        "high": HardwareProfile("cuda", "high", "qwen2.5-coder:14b", "nomic-embed-text:latest", 4, 60),
        "mid": HardwareProfile("cuda", "mid", "qwen2.5:3b", "nomic-embed-text:latest", 3, 50),
    }
    return PROFILES.get(force_profile, PROFILES["high"] if vram_free >= 10_000 else PROFILES["mid"])


class RAGEngine:
    """
    Groups together every search and generation operation that needs
    shared state (the cross-encoder loaded in memory, the hardware
    profile) -- hence the choice of a class rather than standalone
    functions, similar to `DoclingExtractor` in step 1.
    """

    def __init__(self, hw: HardwareProfile, cross_encoder_path: str):
        """
        Loads the reranking model (cross-encoder) into memory -- an
        operation that takes a few seconds, so it's done once here rather
        than on every search.

        Parameters:
            hw                  : hardware profile detected by
                                    `detect_hardware()`.
            cross_encoder_path  : local path (or Hugging Face Hub model
                                    id) to the reranking model (e.g.
                                    "ms-marco-MiniLM-L-6-v2") -- a model
                                    specialized in scoring the relevance of
                                    a (question, excerpt) pair.
        """
        self.hw = hw
        from sentence_transformers import CrossEncoder
        self.cross_encoder = CrossEncoder(cross_encoder_path, device=hw.device)

    # ------------------------------------------------------------------
    # Language handling
    # ------------------------------------------------------------------

    def translate_to_english(self, question: str) -> Tuple[str, str]:
        """
        Translates the question into English if needed, to align with the
        vector space of nomic-embed-text (mostly English-trained).

        For a beginner -- why translate BEFORE searching?
        The embedding model used (`nomic-embed-text`) was trained mostly
        on English text. A French question would produce a lower-quality
        vector, which would degrade vector search (but NOT BM25 search,
        which remains purely lexical and doesn't have this problem). We
        therefore translate the question (not the documents, which stay
        in their original language) so the vector comparison is as
        reliable as possible.

        Returns a tuple `(text_to_search_with, detected_language)`:
          - if the detected language doesn't need translation (already
            English, or an unhandled language), returns the original
            question;
          - otherwise, attempts a translation via the local LLM and
            returns the result (or the original question if translation
            fails -- better to search with the untranslated question than
            to crash entirely).
        """
        detected_lang = _detect_lang(question)

        if detected_lang not in _TRANSLATE_FROM:
            logger.debug(f"Detected language: {detected_lang!r} -- no translation needed.")
            return question, detected_lang

        logger.info(f"Detected language: {detected_lang!r} -- translating to English...")
        prompt = (
            "You are a precise translation engine. "
            "Translate the following regulatory/financial question into English. "
            "Output ONLY the English translation, nothing else.\n\n"
            f"Question: {question}"
        )
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/chat",
                json={
                    "model": self.hw.generation_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=60,
            )
            if resp.status_code == 200:
                translated = resp.json()["message"]["content"].strip()
                logger.info(f"Translated question: {translated!r}")
                return translated, detected_lang
            logger.warning(
                f"Ollama HTTP {resp.status_code} during translation -- keeping original question."
            )
        except requests.exceptions.Timeout:
            logger.warning("Ollama timeout (translation) -- keeping original question.")
        except Exception as exc:
            logger.warning(f"Translation error: {exc} -- keeping original question.")

        return question, detected_lang

    def translate_query(self, question: str) -> str:
        """Backward-compatible alias -- returns only the translated question."""
        translated, _ = self.translate_to_english(question)
        return translated

    # ------------------------------------------------------------------
    # Ollama calls
    # ------------------------------------------------------------------

    def embed(self, text: str) -> List[float]:
        """
        Asks Ollama to compute the embedding (numerical vector) of a query
        text.

        Returns an empty list `[]` on failure (timeout, HTTP error) -- the
        calling code (`retrieve`) handles this case by simply disabling
        vector search for this query and relying on BM25 only, instead of
        crashing entirely.
        """
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/embed",
                json={"model": self.hw.embed_model, "input": text},
                timeout=120,
            )
            if resp.status_code == 200:
                return resp.json().get("embeddings", [[]])[0]
            logger.error(f"Ollama embed HTTP {resp.status_code}")
        except requests.exceptions.Timeout:
            logger.error("Timeout during Ollama embedding.")
        except Exception as exc:
            logger.error(f"Embedding error: {exc}")
        return []

    def chat(self, prompt: str, temperature: float = 0.1) -> str:
        """
        Sends a complete prompt to the generation LLM (via Ollama) and
        returns its text response.

        `temperature` parameter: controls how "creative" vs.
        "deterministic" the response is. A low value (0.1, the default
        used in this project) makes the LLM more factual and less likely
        to improvise -- important in a regulatory context where we want an
        answer faithful to the provided excerpts, not a "creative" one.

        On failure (timeout after 300s, HTTP error), returns an explicit
        error message instead of raising an exception -- so
        `rag_query.py` can always save a session with this error message
        visible, instead of crashing entirely.
        """
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/chat",
                json={
                    "model": self.hw.generation_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": temperature},
                },
                timeout=300,
            )
            if resp.status_code == 200:
                return resp.json()["message"]["content"]
            logger.error(f"Ollama chat HTTP {resp.status_code}")
        except requests.exceptions.Timeout:
            logger.error("Timeout during LLM generation.")
        except Exception as exc:
            logger.error(f"Generation error: {exc}")
        return "API error -- unable to generate a response."

    # ------------------------------------------------------------------
    # BM25 + ChromaDB
    # ------------------------------------------------------------------

    def build_bm25(self, collection, cache_path) -> Tuple[BM25Okapi, List[str], List[str]]:
        """
        Builds (or reloads from a disk cache) the BM25 index over the
        entire corpus of children stored in ChromaDB.

        For a beginner -- why a cache?
        Building the BM25 index requires fetching ALL documents from
        ChromaDB and tokenizing them one by one -- expensive if redone for
        every question asked. It's therefore built once and saved to disk
        (`pickle.dump`), to be reloaded almost instantly on subsequent
        queries (`pickle.load`).

        The cache is automatically considered STALE (and rebuilt) if
        either of these two things has changed since it was created:
          - the number of documents in the collection (`count`) -- if
            documents have been added or removed since, the old cache no
            longer reflects the actual state of the corpus;
          - the tokenizer function's version (`BM25_TOKENIZER_VERSION`) --
            if `tokenize_bm25` is ever improved, the old cache would have
            been built with a different tokenization, which would make
            comparisons between indexing and querying inconsistent.

        Returns a tuple `(bm25_index, list_of_ids, list_of_texts)`.
        """
        count = collection.count()

        # ─────────────────────────────────────────────────────────────
        # FIX 4: cache invalidation when the corpus or the tokenizer have
        # changed. Before this fix, the cache was blindly reloaded even
        # after documents were added/removed -> BM25 would run on a stale
        # corpus with no warning whatsoever.
        # ─────────────────────────────────────────────────────────────
        if cache_path.exists():
            try:
                with cache_path.open("rb") as f:
                    cached = pickle.load(f)
                if (cached.get("count") == count
                        and cached.get("tokenizer_version") == BM25_TOKENIZER_VERSION):
                    logger.info(f"Valid BM25 cache ({count} documents, tokenizer {BM25_TOKENIZER_VERSION}).")
                    return cached["bm25"], cached["ids"], cached["docs"]
                logger.warning(
                    f"Stale BM25 cache "
                    f"(count: {cached.get('count')} -> {count}, "
                    f"tokenizer: {cached.get('tokenizer_version')} -> {BM25_TOKENIZER_VERSION}). "
                    f"Rebuilding..."
                )
            except Exception as exc:
                logger.warning(f"Corrupted BM25 cache ({exc}), rebuilding...")

        all_ids, all_docs = [], []
        offset = 0
        while offset < count:
            batch = collection.get(include=["documents"], limit=5000, offset=offset)
            all_ids.extend(batch["ids"])
            all_docs.extend(batch["documents"])
            offset += 5000

        # FIX 5: use the FR/EN-aware tokenization
        bm25 = BM25Okapi([tokenize_bm25(doc) for doc in all_docs])

        try:
            with cache_path.open("wb") as f:
                pickle.dump(
                    {
                        "bm25": bm25,
                        "ids": all_ids,
                        "docs": all_docs,
                        # FIX 4: cache validity signatures
                        "count": len(all_ids),
                        "tokenizer_version": BM25_TOKENIZER_VERSION,
                    },
                    f,
                )
        except Exception as exc:
            logger.warning(f"Could not write the BM25 cache: {exc}")
        return bm25, all_ids, all_docs

    def fetch_parents(self, parent_col, selected: list) -> Tuple[list, bool]:
        """
        Implements the "matched child -> returned parent" substitution
        that is the core of Parent-Document Retrieval (PDR); see the
        `chunker.py` module docstring for the concept in detail.

        For each result selected by `retrieve(...)`, replaces the child's
        text (`b["doc"]`) with the full text of the associated parent, IF
        that parent exists in the `parent_col` collection.

        Returns a tuple `(modified_results, pdr_active)` where `pdr_active`
        indicates whether the substitution actually took place (False if
        `parent_col` is `None`, or if none of the results had a
        `parent_id` in their metadata -- e.g. if `rag_query.py` was run
        with the `--no-pdr` option).
        """
        parent_ids = list({b["meta"].get("parent_id") for b in selected if b["meta"].get("parent_id")})
        if not parent_ids or not parent_col:
            return selected, False
        result = parent_col.get(ids=parent_ids, include=["documents"])
        parent_map = dict(zip(result["ids"], result["documents"]))
        for b in selected:
            pid = b["meta"].get("parent_id")
            if pid in parent_map:
                b["doc"] = parent_map[pid]
        return selected, True

    # ------------------------------------------------------------------
    # Hybrid retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self, question: str, collection, bm25, all_ids, all_docs,
        n_results: int, min_score: float, where
    ) -> List[Dict]:
        """
        THE CENTRAL FUNCTION of the RAG engine: finds the most relevant
        fragments (children) to answer a question, combining several
        search techniques.

        Full walkthrough (for a beginner), in the order the code executes:

          (1) TRANSLATION -- if the question isn't in English, translates
              it (see `translate_to_english`), because the embedding model
              understands English better.

          (2) VECTOR SEARCH -- computes the question's embedding, then
              asks ChromaDB for the `vector_candidates` fragments whose
              vector is closest (semantic similarity).

          (3) BM25 SEARCH -- computes a "keyword" relevance score for
              EVERY fragment in the corpus relative to the question, and
              keeps the top `vector_candidates`. The `where` filter (e.g.
              "only ECB documents") is applied HERE TOO, not just to
              vector search -- otherwise BM25 could surface a document
              outside the requested scope.

          (4) RRF FUSION (Reciprocal Rank Fusion) -- combines the two
              rankings into a single score, using only the RANK of each
              fragment in each list (1st, 2nd, 3rd...), not its raw score.
              Why? Because a cosine similarity score (between -1 and 1)
              and a BM25 score (which can exceed 10) are NOT on the same
              scale -- comparing them directly wouldn't make sense. The
              formula used is `score = 1 / (60 + rank)`: the smaller the
              rank (better position), the higher the RRF score.

          (5) CROSS-ENCODER RERANKING -- over the set of candidates
              retained by both methods (union, deduplicated), a dedicated
              reranking model (`self.cross_encoder`) computes a much more
              accurate relevance score, by "reading" the question AND the
              fragment's text together (unlike embeddings, which encode
              each separately). This is slower, so it's only applied to
              this small, already-filtered candidate set, not the whole
              corpus.

          (6) THRESHOLD FILTERING + TRUNCATION -- removes results whose
              cross-encoder score falls below `min_score` (unless that
              would eliminate absolutely everything -- see the BUGFIX
              comment below), then keeps only the top `n_results`.

        Parameters:
            question        : the user's question (any language, will be
                               translated if needed).
            collection       : the "child" ChromaDB collection to query.
            bm25, all_ids,
            all_docs         : the BM25 index and associated lists, built
                               by `build_bm25(...)`.
            n_results        : maximum number of results to return.
            min_score        : minimum cross-encoder score for a result to
                               be kept (see BUGFIX below).
            where            : optional ChromaDB filter (e.g. filter by
                               regulator/document type/year).

        Returns:
            A list of dictionaries sorted from most to least relevant,
            each with the keys: `id`, `doc` (the text), `meta`
            (metadata), `score_ce`/`score_vec`/`score_bm25` (the 3 scores
            from each method, useful for debugging and display in the
            HTML session), and translation info.
        """
        q_en, source_lang = self.translate_to_english(question)
        translated = (source_lang in _TRANSLATE_FROM)

        if translated:
            print(f"Detected language: {source_lang.upper()} -- Search (translated to EN): '{q_en}'")
        else:
            print(f"Search (EN): '{q_en}'")

        vec_rrf, bm25_rrf = {}, {}
        id_to_meta, id_to_doc = {}, dict(zip(all_ids, all_docs))

        # --- Vector search ---
        emb = self.embed(q_en)
        if emb:
            res = collection.query(
                query_embeddings=[emb],
                n_results=self.hw.vector_candidates,
                where=where,
                include=["metadatas", "documents"],
            )
            for r, cid in enumerate(res["ids"][0], 1):
                vec_rrf[cid] = 1.0 / (60 + r)
                id_to_meta[cid] = res["metadatas"][0][r - 1]
                id_to_doc[cid] = res["documents"][0][r - 1]
        else:
            logger.warning("Empty embedding -- vector search is skipped.")

        # ─────────────────────────────────────────────────────────────
        # FIX 3: the `where` filter is now also applied to BM25.
        # Before this fix, the filter was only passed to the vector
        # search path. The BM25 path scored the whole corpus, which
        # allowed out-of-filter documents to enter RRF fusion and
        # surface all the way up to the LLM.
        # ─────────────────────────────────────────────────────────────
        if where:
            try:
                allowed = collection.get(where=where, include=[])
                allowed_ids = set(allowed["ids"])
                logger.info(f"`where` filter applied to BM25: {len(allowed_ids)} allowed candidates.")
            except Exception as exc:
                logger.warning(f"Could not apply the filter to BM25 ({exc}), BM25 left unfiltered.")
                allowed_ids = None
        else:
            allowed_ids = None

        # --- BM25 search ---
        # FIX 5: tokenization consistent with indexing
        bm25_scores = bm25.get_scores(tokenize_bm25(q_en))

        if allowed_ids is not None:
            bm25_pairs = [(cid, s) for cid, s in zip(all_ids, bm25_scores) if cid in allowed_ids]
        else:
            bm25_pairs = list(zip(all_ids, bm25_scores))

        for r, (cid, _) in enumerate(
            sorted(bm25_pairs, key=lambda x: x[1], reverse=True)[: self.hw.vector_candidates],
            1,
        ):
            bm25_rrf[cid] = 1.0 / (60 + r)

        if not vec_rrf and not bm25_rrf:
            logger.warning("No candidates found (both vector and BM25 are empty).")
            return []

        # --- Load metadata for BM25-only candidates ---
        bm25_only_ids = [c for c in bm25_rrf if c not in id_to_meta]
        if bm25_only_ids:
            try:
                batch = collection.get(ids=bm25_only_ids, include=["metadatas", "documents"])
                for cid, meta, doc in zip(batch["ids"], batch["metadatas"], batch["documents"]):
                    id_to_meta[cid] = meta
                    id_to_doc[cid] = doc
            except Exception as exc:
                logger.warning(f"Could not load metadata for BM25-only candidates: {exc}")

        # --- Cross-encoder reranking ---
        candidates = list(set(vec_rrf.keys()) | set(bm25_rrf.keys()))
        pairs = [(q_en, id_to_doc[c]) for c in candidates]
        ce_scores = self.cross_encoder.predict(pairs)

        ranked = sorted(
            [
                {
                    "id": c,
                    "doc": id_to_doc[c],
                    "meta": id_to_meta.get(c, {}),
                    "score_ce": float(s),
                    "score_vec": round(vec_rrf.get(c, 0.0), 6),
                    "score_bm25": round(bm25_rrf.get(c, 0.0), 6),
                    "query_lang": source_lang,
                    "query_translated": translated,
                    "query_en": q_en,
                }
                for c, s in zip(candidates, ce_scores)
            ],
            key=lambda x: x["score_ce"],
            reverse=True,
        )

        # ─────────────────────────────────────────────────────────────
        # BUGFIX: `min_score` was accepted as a parameter but never
        # used -- no result was ever filtered out, regardless of its
        # cross-encoder score. rag_query.py called retrieve(min_score=0.15)
        # believing it excluded weak matches: it had no effect at all.
        # The threshold is now actually applied.
        # ─────────────────────────────────────────────────────────────
        filtered = [r for r in ranked if r["score_ce"] >= min_score]
        if not filtered and ranked:
            logger.warning(
                f"No result above the threshold min_score={min_score} "
                f"(best score obtained: {ranked[0]['score_ce']:.3f}). "
                f"Returning unfiltered results to avoid an empty answer."
            )
            filtered = ranked

        return filtered[:n_results]
