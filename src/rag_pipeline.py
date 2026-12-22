"""Retrieval-Augmented Generation (RAG) pipeline using LangChain, Sentence Transformers, and FAISS.

Supports single-text indexing (backwards-compatible) as well as multi-document
indexing with preserved ``document_name``, ``page_number``, and ``source_type``
metadata. Uses L2-normalized dense embeddings with FAISS ``IndexFlatIP`` for
exact cosine similarity search.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.document_loader import LoadedDocument, document_from_text

logger = logging.getLogger(__name__)

# Devanagari-aware separator hierarchy (double danda, single danda, paragraphs, lines, spaces).
DEVANAGARI_SEPARATORS = ["\n\n", "॥", "।", "\n", ". ", " ", ""]


@dataclass
class RetrievedChunk:
    """A manuscript passage returned from similarity or term search."""

    chunk_id: int
    text: str
    score: float
    char_start: int = 0
    document_name: str = "Manuscript"
    page_number: int = 1
    source_type: str = "text"


def split_manuscript_text(
    text: str,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> List[str]:
    """Split extracted manuscript text into overlapping chunks via LangChain."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    effective_size = max(100, int(chunk_size))
    effective_overlap = max(0, min(int(chunk_overlap), effective_size - 20))

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=effective_size,
            chunk_overlap=effective_overlap,
            separators=DEVANAGARI_SEPARATORS,
            length_function=len,
            is_separator_regex=False,
        )
        return [c.strip() for c in splitter.split_text(cleaned) if c.strip()]
    except ImportError:
        logger.warning("langchain_text_splitters not found; falling back to basic splitter.")
        step = max(1, effective_size - effective_overlap)
        return [
            cleaned[i : i + effective_size].strip()
            for i in range(0, len(cleaned), step)
            if cleaned[i : i + effective_size].strip()
        ]


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize float32 embedding matrix so inner product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper around ``sentence_transformers.SentenceTransformer``."""

    def __init__(self, model_name: str, device: Optional[str] = None) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run `pip install sentence-transformers`."
            ) from exc

        logger.info("Loading SentenceTransformer model: %s (device=%s)", self.model_name, self.device)
        if self.device:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        else:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        embeddings = model.encode(
            list(texts),
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)


class ManuscriptRAGPipeline:
    """In-memory FAISS vector store and retriever supporting document/page metadata."""

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        chunk_size: int = 450,
        chunk_overlap: int = 80,
        use_gpu: bool = False,
        embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
        embedder: Optional[SentenceTransformerEmbedder] = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.device = "cuda" if use_gpu else "cpu"
        self._embed_fn = embed_fn
        if embed_fn is not None:
            self._embedder = None
        elif embedder is not None:
            self._embedder = embedder
        else:
            self._embedder = SentenceTransformerEmbedder(model_name=embedding_model, device=self.device)

        self.chunks: List[str] = []
        self.chunk_offsets: List[int] = []
        self.chunk_metadata: List[Dict[str, object]] = []
        self.index = None
        self.dimension: int = 0
        self.source_text_hash: Optional[int] = None

    @property
    def is_indexed(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        if self._embed_fn is not None:
            raw = self._embed_fn(texts)
        else:
            assert self._embedder is not None
            raw = self._embedder.encode(texts)
        return _normalize_vectors(raw)

    def build_index(
        self,
        text: str,
        document_name: str = "Manuscript",
        page_number: int = 1,
        source_type: str = "text",
    ) -> int:
        """Chunk a single text block and build the FAISS index."""
        doc = document_from_text(
            document_name=document_name,
            text=text,
            source_type=source_type,
            page_number=page_number,
        )
        if not doc.pages:
            raise ValueError("Cannot build RAG index from empty text.")
        return self.build_index_from_documents([doc])

    def build_index_from_documents(self, documents: Sequence[LoadedDocument]) -> int:
        """Chunk multiple documents page-by-page, embed, and build FAISS index."""
        try:
            import faiss  # type: ignore import-not-found
        except ImportError as exc:
            raise RuntimeError("FAISS is not installed. Run `pip install faiss-cpu`.") from exc

        all_chunks: List[str] = []
        all_offsets: List[int] = []
        all_metadata: List[Dict[str, object]] = []

        for doc in documents:
            for page in doc.pages:
                page_text = (page.text or "").strip()
                if not page_text:
                    continue
                page_chunks = split_manuscript_text(
                    page_text,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
                search_cursor = 0
                for chunk in page_chunks:
                    pos = page_text.find(chunk, search_cursor)
                    if pos == -1:
                        pos = page_text.find(chunk)
                    all_chunks.append(chunk)
                    all_offsets.append(max(0, pos))
                    all_metadata.append(
                        {
                            "document_name": page.document_name,
                            "page_number": int(page.page_number),
                            "source_type": page.source_type,
                        }
                    )
                    if pos >= 0:
                        search_cursor = pos + max(1, len(chunk) // 2)

        if not all_chunks:
            raise ValueError("No non-empty text chunks could be created from the selected documents.")

        vectors = self._embed(all_chunks)
        dim = int(vectors.shape[1])

        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        self.chunks = all_chunks
        self.chunk_offsets = all_offsets
        self.chunk_metadata = all_metadata
        self.index = index
        self.dimension = dim
        self.source_text_hash = hash(tuple(all_chunks))

        logger.info("Indexed %d chunks from %d document(s) into FAISS (dim=%d)", len(all_chunks), len(documents), dim)
        return len(all_chunks)

    def _to_retrieved_chunk(self, idx: int, score: float) -> RetrievedChunk:
        meta = self.chunk_metadata[idx] if idx < len(self.chunk_metadata) else {}
        return RetrievedChunk(
            chunk_id=idx + 1,
            text=self.chunks[idx],
            score=round(float(score), 4),
            char_start=self.chunk_offsets[idx] if idx < len(self.chunk_offsets) else 0,
            document_name=str(meta.get("document_name", "Manuscript")),
            page_number=int(meta.get("page_number", 1)),
            source_type=str(meta.get("source_type", "text")),
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
        document_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Retrieve top-k chunks most semantically similar to ``query``."""
        if not self.is_indexed:
            raise RuntimeError("RAG index has not been built yet. Index documents first.")
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []

        search_k = len(self.chunks) if document_filter else max(1, min(int(top_k), len(self.chunks)))
        q_vec = self._embed([cleaned_query])
        scores, indices = self.index.search(q_vec, search_k)

        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            if document_filter:
                meta = self.chunk_metadata[int(idx)] if int(idx) < len(self.chunk_metadata) else {}
                if meta.get("document_name") != document_filter:
                    continue
            if float(score) < float(min_score):
                continue
            results.append(self._to_retrieved_chunk(int(idx), float(score)))
            if len(results) >= int(top_k):
                break
        return results

    def search_terms(
        self,
        term: str,
        max_hits: int = 12,
        document_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Exact substring search for Sanskrit/Devanagari or English terms across chunks."""
        needle = (term or "").strip()
        if not needle or not self.chunks:
            return []
        needle_lower = needle.lower()
        hits: List[RetrievedChunk] = []
        for idx, text in enumerate(self.chunks):
            meta = self.chunk_metadata[idx] if idx < len(self.chunk_metadata) else {}
            if document_filter and meta.get("document_name") != document_filter:
                continue
            if needle_lower in text.lower():
                count = text.lower().count(needle_lower)
                # Score reflects occurrence count capped cleanly for display transparency.
                hits.append(self._to_retrieved_chunk(idx, float(min(count, 99))))
                if len(hits) >= max_hits:
                    break
        hits.sort(key=lambda c: c.score, reverse=True)
        return hits

    def get_all_chunks(self, document_filter: Optional[str] = None) -> List[RetrievedChunk]:
        """Return every indexed chunk (optionally filtered to one document)."""
        items: List[RetrievedChunk] = []
        for i in range(len(self.chunks)):
            meta = self.chunk_metadata[i] if i < len(self.chunk_metadata) else {}
            if document_filter and meta.get("document_name") != document_filter:
                continue
            items.append(self._to_retrieved_chunk(i, 1.0))
        return items

    def get_indexed_documents(self) -> List[Dict[str, object]]:
        """Return real summary statistics for every document in the active FAISS index."""
        stats: Dict[str, Dict[str, object]] = {}
        for meta in self.chunk_metadata:
            name = str(meta.get("document_name", "Manuscript"))
            page = int(meta.get("page_number", 1))
            src_type = str(meta.get("source_type", "text"))
            if name not in stats:
                stats[name] = {
                    "document_name": name,
                    "source_type": src_type,
                    "pages": set(),
                    "chunks": 0,
                }
            stats[name]["pages"].add(page)  # type: ignore[union-attr]
            stats[name]["chunks"] = int(stats[name]["chunks"]) + 1  # type: ignore[arg-type]

        return [
            {
                "document_name": entry["document_name"],
                "source_type": entry["source_type"],
                "page_count": len(entry["pages"]),  # type: ignore[arg-type]
                "chunk_count": entry["chunks"],
            }
            for entry in stats.values()
        ]


def format_context_block(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with exact document & page citations for LLM prompting."""
    if not chunks:
        return ""
    sections = []
    for chunk in chunks:
        sections.append(
            f"[Passage {chunk.chunk_id} | Document: {chunk.document_name} | Page: {chunk.page_number} | score={chunk.score:.3f}]\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(sections)


def check_rag_dependencies() -> Tuple[bool, List[str]]:
    """Return availability status and list of any missing RAG packages."""
    missing: List[str] = []
    for pkg in ("faiss", "sentence_transformers", "langchain_text_splitters"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    return len(missing) == 0, missing


def check_embedding_status() -> Tuple[bool, str]:
    """Return whether Sentence Transformers can be imported in this environment."""
    try:
        import sentence_transformers  # noqa: F401

        return True, f"Available (v{getattr(sentence_transformers, '__version__', 'installed')})"
    except ImportError:
        return False, "Not installed (sentence-transformers missing)"
    except Exception as exc:  # noqa: BLE001
        return False, f"Import error: {exc}"
