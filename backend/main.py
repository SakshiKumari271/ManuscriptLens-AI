"""Production FastAPI backend for ManuscriptLens AI.

Reuses all existing ML/CV/OCR/RAG/LLM/evaluation modules from ``src/`` so zero
business logic is duplicated between the Streamlit app and the React/Next.js
frontend hosted on Vercel.

Run locally:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import base64
import importlib.metadata
import importlib.util
import io
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from src.config import AppConfig, load_config
from src.document_loader import (
    LoadedDocument,
    document_from_text,
    load_pdf_document,
    load_txt_document,
)
from src.evaluation import evaluate_ocr_output
from src.image_processor import (
    DenoiseMethod,
    ProcessingParams,
    ThresholdMethod,
    create_synthetic_demo_image,
    preprocess_manuscript,
)
from src.llm_service import ManuscriptLLMService, ResponseLanguage, check_groq_status
from src.ocr_engine import (
    OCREngine,
    draw_ocr_boxes,
    is_easyocr_available,
)
from src.rag_pipeline import (
    ManuscriptRAGPipeline,
    RetrievedChunk,
    SentenceTransformerEmbedder,
    check_rag_dependencies,
)
from src.sample_texts import SAMPLE_QUESTIONS, load_sample_manuscripts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("manuscriptlens.api")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_SESSIONS = 50
SESSION_TTL_SECONDS = 6 * 3600

# ---------------------------------------------------------------------------
# App Initialization & CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ManuscriptLens AI API",
    description="Computer Vision, EasyOCR (Hindi/Devanagari), Multi-Document FAISS RAG, Groq LLM, and OCR Evaluation API.",
    version="2.0.0",
)


def _allowed_origins() -> List[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if raw:
        return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    return [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


_origins = _allowed_origins()
_allow_wildcard = "*" in _origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _allow_wildcard else _origins,
    allow_origin_regex=None if _allow_wildcard else r"^https://.*\.vercel\.app$",
    allow_credentials=not _allow_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Lazy Model Caches & Per-Session State Store
# ---------------------------------------------------------------------------
_model_lock = threading.Lock()
_ocr_engines: Dict[Tuple[Tuple[str, ...], bool], OCREngine] = {}
_embedders: Dict[Tuple[str, bool], SentenceTransformerEmbedder] = {}


def _get_ocr_engine(languages: Tuple[str, ...], use_gpu: bool) -> OCREngine:
    key = (languages, use_gpu)
    with _model_lock:
        if key not in _ocr_engines:
            _ocr_engines[key] = OCREngine(languages=languages, use_gpu=use_gpu)
        return _ocr_engines[key]


def _get_embedder(model_name: str, use_gpu: bool) -> SentenceTransformerEmbedder:
    key = (model_name, use_gpu)
    with _model_lock:
        if key not in _embedders:
            device = "cuda" if use_gpu else "cpu"
            _embedders[key] = SentenceTransformerEmbedder(model_name=model_name, device=device)
        return _embedders[key]


@dataclass
class SessionState:
    kb_documents: Dict[str, LoadedDocument] = field(default_factory=dict)
    rag_pipeline: Optional[ManuscriptRAGPipeline] = None
    processed_pages_count: int = 0
    processed_page_names: set = field(default_factory=set)
    last_access: float = field(default_factory=time.time)


_sessions_lock = threading.Lock()
_sessions: Dict[str, SessionState] = {}


def _get_session(session_id: Optional[str]) -> Tuple[str, SessionState]:
    sid = (session_id or "default").strip()[:64] or "default"
    now = time.time()
    with _sessions_lock:
        # Evict expired sessions opportunistically.
        expired = [k for k, v in _sessions.items() if now - v.last_access > SESSION_TTL_SECONDS]
        for k in expired:
            _sessions.pop(k, None)
        if sid not in _sessions:
            if len(_sessions) >= MAX_SESSIONS:
                oldest = min(_sessions.items(), key=lambda item: item[1].last_access)[0]
                _sessions.pop(oldest, None)
            _sessions[sid] = SessionState()
        state = _sessions[sid]
        state.last_access = now
        return sid, state


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _array_to_data_url(image_array: np.ndarray) -> str:
    pil_img = (
        Image.fromarray(image_array, mode="L")
        if image_array.ndim == 2
        else Image.fromarray(image_array, mode="RGB")
    )
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


async def _read_image_upload(file: UploadFile) -> Tuple[str, Image.Image]:
    filename = file.filename or "uploaded_image.png"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in {"jpg", "jpeg", "png"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '.{ext}'. Allowed formats: JPG, JPEG, PNG.",
        )
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the 20 MB limit.")
    try:
        pil_img = Image.open(io.BytesIO(data)).convert("RGB")
        return filename, pil_img
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def _serialize_chunk(chunk: RetrievedChunk) -> dict:
    return asdict(chunk)


def _serialize_doc(doc: LoadedDocument) -> dict:
    return {
        "document_name": doc.document_name,
        "source_type": doc.source_type,
        "page_count": doc.page_count,
        "total_chars": doc.total_chars,
        "warning": doc.warning,
    }


def _safe_denoise_method(value: str) -> DenoiseMethod:
    allowed = {"Gaussian", "Bilateral", "Median", "Non-Local Means", "None"}
    if value not in allowed:
        raise HTTPException(status_code=400, detail=f"Invalid denoise_method '{value}'.")
    return value  # type: ignore[return-value]


def _safe_threshold_method(value: str) -> ThresholdMethod:
    allowed = {"Gaussian", "Mean"}
    if value not in allowed:
        raise HTTPException(status_code=400, detail=f"Invalid threshold_method '{value}'.")
    return value  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------
class AddTextDocumentRequest(BaseModel):
    document_name: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1)
    source_type: Literal["ocr", "sample", "manual", "txt"] = "ocr"
    page_number: int = Field(default=1, ge=1)


class BuildIndexRequest(BaseModel):
    chunk_size: int = Field(default=450, ge=100, le=2000)
    chunk_overlap: int = Field(default=80, ge=0, le=500)
    document_names: Optional[List[str]] = None


class AskQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)
    language: ResponseLanguage = "English"
    top_k: int = Field(default=4, ge=1, le=10)
    min_score: float = Field(default=0.25, ge=0.0, le=1.0)
    document_filter: Optional[str] = None
    conversation_history: Optional[List[dict]] = None


class SummarizeRequest(BaseModel):
    language: ResponseLanguage = "English"
    detail_level: Literal["Concise", "Detailed"] = "Concise"
    document_filter: Optional[str] = None


class TermSearchRequest(BaseModel):
    term: str = Field(..., min_length=1)
    language: ResponseLanguage = "English"
    max_hits: int = Field(default=12, ge=1, le=50)
    document_filter: Optional[str] = None


class EvaluationRequest(BaseModel):
    reference_text: str
    hypothesis_text: str
    normalize_unicode: bool = True
    collapse_whitespace: bool = True
    ignore_punctuation: bool = False


# ---------------------------------------------------------------------------
# Health & System Status Routes
# ---------------------------------------------------------------------------
@app.get("/")
def root() -> dict:
    return {
        "service": "manuscriptlens-api",
        "status": "ok",
        "version": "2.0.0",
        "health": "/api/health",
        "docs": "/docs",
    }


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "manuscriptlens-api", "version": "2.0.0"}


def _probe_package_version(import_name: str, dist_name: str) -> Tuple[bool, str]:
    """Fast, non-blocking check for installed Python packages without heavy cold imports."""
    if importlib.util.find_spec(import_name) is None:
        return False, f"Not installed ({dist_name} missing)"
    try:
        return True, f"Installed (v{importlib.metadata.version(dist_name)})"
    except importlib.metadata.PackageNotFoundError:
        return True, "Installed"


@app.get("/api/status")
def system_status(x_session_id: Optional[str] = Header(default=None)) -> dict:
    config: AppConfig = load_config()
    sid, state = _get_session(x_session_id)

    torch_ok, _ = _probe_package_version("torch", "torch")
    ocr_pkg_ok, ocr_pkg_detail = _probe_package_version("easyocr", "easyocr")
    ocr_ok = torch_ok and ocr_pkg_ok
    ocr_detail = (
        ocr_pkg_detail
        if ocr_ok
        else ("Missing package(s): " + ", ".join([p for p, ok in (("torch", torch_ok), ("easyocr", ocr_pkg_ok)) if not ok]))
    )
    embed_ok, embed_detail = _probe_package_version("sentence_transformers", "sentence-transformers")
    missing_rag = [
        pkg
        for pkg in ("faiss", "sentence_transformers", "langchain_text_splitters")
        if importlib.util.find_spec(pkg) is None
    ]
    rag_ok = len(missing_rag) == 0
    groq_ok, groq_detail = check_groq_status(config)

    rag = state.rag_pipeline
    faiss_ready = rag is not None and rag.is_indexed
    indexed_docs = rag.get_indexed_documents() if faiss_ready and rag else []

    return {
        "session_id": sid,
        "ocr": {"available": ocr_ok, "detail": ocr_detail},
        "embeddings": {"available": embed_ok, "detail": embed_detail},
        "rag_dependencies": {"available": rag_ok, "missing": missing_rag},
        "faiss": {
            "built": faiss_ready,
            "chunk_count": len(rag.chunks) if faiss_ready and rag else 0,
            "dimension": rag.dimension if faiss_ready and rag else 0,
            "embedding_model": rag.embedding_model if faiss_ready and rag else config.embedding_model,
        },
        "groq": {"configured": groq_ok, "detail": groq_detail},
        "counts": {
            "indexed_documents": len(indexed_docs),
            "kb_documents": len(state.kb_documents),
            "processed_pages": len(state.processed_page_names),
        },
        "config": {
            "embedding_model": config.embedding_model,
            "groq_model": config.groq_model,
            "use_gpu": config.use_gpu,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "top_k_results": config.top_k_results,
            "min_similarity_score": config.min_similarity_score,
        },
        "indexed_documents": indexed_docs,
    }


@app.get("/api/samples")
def get_samples() -> dict:
    samples = load_sample_manuscripts()
    return {
        "manuscripts": [
            {"name": name, "text": text, "chars": len(text)}
            for name, text in samples.items()
        ],
        "questions": SAMPLE_QUESTIONS,
    }


@app.get("/api/demo-image")
def get_demo_image() -> dict:
    img = create_synthetic_demo_image()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "filename": "synthetic_folio_demo.png",
        "mime_type": "image/png",
        "data_url": f"data:image/png;base64,{b64}",
        "width": img.width,
        "height": img.height,
    }


# ---------------------------------------------------------------------------
# Computer Vision Preprocessing Route
# ---------------------------------------------------------------------------
@app.post("/api/cv/process")
async def process_image(
    file: UploadFile = File(...),
    denoise_method: str = Form("Bilateral"),
    denoise_strength: int = Form(5),
    apply_clahe: bool = Form(True),
    clahe_clip_limit: float = Form(2.0),
    clahe_tile_size: int = Form(8),
    apply_sharpen: bool = Form(False),
    sharpen_amount: float = Form(0.6),
    apply_threshold: bool = Form(True),
    threshold_method: str = Form("Gaussian"),
    threshold_block_size: int = Form(21),
    threshold_c: int = Form(10),
    deskew: bool = Form(False),
    include_stages: bool = Form(True),
    include_comparison: bool = Form(False),
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    filename, pil_img = await _read_image_upload(file)
    _, state = _get_session(x_session_id)

    params = ProcessingParams(
        denoise_method=_safe_denoise_method(denoise_method),
        denoise_strength=max(1, min(15, int(denoise_strength))),
        apply_clahe=bool(apply_clahe),
        clahe_clip_limit=max(0.5, min(5.0, float(clahe_clip_limit))),
        clahe_tile_size=max(2, min(16, int(clahe_tile_size))),
        apply_sharpen=bool(apply_sharpen),
        sharpen_amount=max(0.0, min(2.0, float(sharpen_amount))),
        apply_threshold=bool(apply_threshold),
        threshold_method=_safe_threshold_method(threshold_method),
        threshold_block_size=max(3, min(51, int(threshold_block_size))),
        threshold_c=max(-10, min(30, int(threshold_c))),
        deskew=bool(deskew),
    )

    try:
        result = preprocess_manuscript(pil_img, params)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Preprocessing failed: {exc}") from exc

    state.processed_page_names.add(filename)
    state.processed_pages_count = len(state.processed_page_names)

    payload: dict = {
        "filename": filename,
        "original": _array_to_data_url(result.original_rgb),
        "final_output": _array_to_data_url(result.final_output),
        "deskew_angle": result.deskew_angle,
        "metrics": result.metrics,
        "params": asdict(params),
    }

    if include_stages:
        payload["stages"] = {
            "grayscale": _array_to_data_url(result.grayscale),
            "denoised": _array_to_data_url(result.denoised),
            "enhanced": _array_to_data_url(result.enhanced),
            "thresholded": _array_to_data_url(result.thresholded),
        }

    if include_comparison:
        comparisons = []
        for label, method, thresh in (
            ("Gaussian + Adaptive", "Gaussian", True),
            ("Bilateral + Adaptive", "Bilateral", True),
            ("Bilateral + CLAHE only", "Bilateral", False),
        ):
            cmp_res = preprocess_manuscript(
                pil_img,
                ProcessingParams(
                    denoise_method=method,  # type: ignore[arg-type]
                    denoise_strength=params.denoise_strength,
                    apply_clahe=True,
                    apply_threshold=thresh,
                    deskew=params.deskew,
                ),
            )
            comparisons.append(
                {
                    "label": label,
                    "image": _array_to_data_url(cmp_res.final_output),
                    "metrics": cmp_res.metrics,
                }
            )
        payload["comparisons"] = comparisons

    return payload


# ---------------------------------------------------------------------------
# OCR Route (EasyOCR Hindi / Devanagari)
# ---------------------------------------------------------------------------
@app.post("/api/ocr/extract")
async def extract_ocr(
    file: UploadFile = File(...),
    source_choice: str = Form("processed"),  # "processed" | "enhanced" | "original"
    include_english: bool = Form(False),
    paragraph: bool = Form(False),
    min_confidence: float = Form(0.15),
    denoise_method: str = Form("Bilateral"),
    denoise_strength: int = Form(5),
    apply_clahe: bool = Form(True),
    clahe_clip_limit: float = Form(2.0),
    clahe_tile_size: int = Form(8),
    apply_sharpen: bool = Form(False),
    sharpen_amount: float = Form(0.6),
    apply_threshold: bool = Form(True),
    threshold_method: str = Form("Gaussian"),
    threshold_block_size: int = Form(21),
    threshold_c: int = Form(10),
    deskew: bool = Form(False),
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    filename, pil_img = await _read_image_upload(file)
    config = load_config()
    _, state = _get_session(x_session_id)

    ocr_ok, ocr_err = is_easyocr_available()
    if not ocr_ok:
        return {
            "success": False,
            "filename": filename,
            "text": "",
            "blocks": [],
            "mean_confidence": None,
            "languages": ["hi", "en"] if include_english else ["hi"],
            "error_message": (
                f"EasyOCR is unavailable ({ocr_err}). Install `torch`, `torchvision`, and `easyocr` "
                "on the backend host to enable live Devanagari OCR."
            ),
            "annotated_image": None,
        }

    params = ProcessingParams(
        denoise_method=_safe_denoise_method(denoise_method),
        denoise_strength=max(1, min(15, int(denoise_strength))),
        apply_clahe=bool(apply_clahe),
        clahe_clip_limit=max(0.5, min(5.0, float(clahe_clip_limit))),
        clahe_tile_size=max(2, min(16, int(clahe_tile_size))),
        apply_sharpen=bool(apply_sharpen),
        sharpen_amount=max(0.0, min(2.0, float(sharpen_amount))),
        apply_threshold=bool(apply_threshold),
        threshold_method=_safe_threshold_method(threshold_method),
        threshold_block_size=max(3, min(51, int(threshold_block_size))),
        threshold_c=max(-10, min(30, int(threshold_c))),
        deskew=bool(deskew),
    )

    proc = preprocess_manuscript(pil_img, params)
    state.processed_page_names.add(filename)
    state.processed_pages_count = len(state.processed_page_names)

    if source_choice == "enhanced":
        ocr_input = proc.enhanced
    elif source_choice == "original":
        ocr_input = cv2.cvtColor(proc.original_rgb, cv2.COLOR_RGB2BGR)
    else:
        ocr_input = proc.final_output

    languages: Tuple[str, ...] = ("hi", "en") if include_english else ("hi",)
    engine = _get_ocr_engine(languages=languages, use_gpu=config.use_gpu)
    ocr_res = engine.extract_text(
        ocr_input,
        min_confidence=max(0.0, min(1.0, float(min_confidence))),
        paragraph=bool(paragraph),
    )

    annotated_url = None
    if ocr_res.success and ocr_res.blocks:
        annotated = draw_ocr_boxes(proc.original_rgb, ocr_res.blocks)
        annotated_url = _array_to_data_url(annotated)

    return {
        "success": ocr_res.success,
        "filename": filename,
        "text": ocr_res.text,
        "blocks": [asdict(b) for b in ocr_res.blocks],
        "mean_confidence": ocr_res.mean_confidence,  # None when unavailable (paragraph mode)
        "languages": list(ocr_res.languages),
        "error_message": ocr_res.error_message,
        "annotated_image": annotated_url,
    }


# ---------------------------------------------------------------------------
# Knowledge Base Document Routes
# ---------------------------------------------------------------------------
@app.get("/api/kb/documents")
def list_kb_documents(x_session_id: Optional[str] = Header(default=None)) -> dict:
    _, state = _get_session(x_session_id)
    return {
        "documents": [_serialize_doc(doc) for doc in state.kb_documents.values()],
    }


@app.post("/api/kb/upload")
async def upload_kb_document(
    file: UploadFile = File(...),
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    filename = file.filename or "document.txt"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in {"txt", "pdf"}:
        raise HTTPException(status_code=400, detail="Only TXT and PDF files are supported.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded document exceeds the 20 MB limit.")

    try:
        doc = load_pdf_document(filename, data) if ext == "pdf" else load_txt_document(filename, data)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _, state = _get_session(x_session_id)
    if doc.pages:
        state.kb_documents[doc.document_name] = doc

    return {
        "added": bool(doc.pages),
        "document": _serialize_doc(doc),
        "documents": [_serialize_doc(d) for d in state.kb_documents.values()],
    }


@app.post("/api/kb/add-text")
def add_kb_text(
    req: AddTextDocumentRequest,
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    doc = document_from_text(
        document_name=req.document_name,
        text=req.text,
        source_type=req.source_type,
        page_number=req.page_number,
    )
    if not doc.pages:
        raise HTTPException(status_code=400, detail="Text contains no indexable content after cleaning.")

    _, state = _get_session(x_session_id)
    state.kb_documents[doc.document_name] = doc
    return {
        "added": True,
        "document": _serialize_doc(doc),
        "documents": [_serialize_doc(d) for d in state.kb_documents.values()],
    }


@app.delete("/api/kb/documents/{doc_name:path}")
def delete_kb_document(
    doc_name: str,
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    _, state = _get_session(x_session_id)
    removed = state.kb_documents.pop(doc_name, None) is not None
    return {
        "removed": removed,
        "documents": [_serialize_doc(d) for d in state.kb_documents.values()],
    }


# ---------------------------------------------------------------------------
# RAG Indexing, Retrieval, Q&A, Summarization & Term Search Routes
# ---------------------------------------------------------------------------
@app.post("/api/rag/index")
def build_rag_index(
    req: BuildIndexRequest,
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    config = load_config()
    _, state = _get_session(x_session_id)

    rag_ok, missing = check_rag_dependencies()
    if not rag_ok:
        raise HTTPException(
            status_code=503,
            detail=f"RAG dependencies missing on backend: {', '.join(missing)}.",
        )

    selected_names = req.document_names if req.document_names else list(state.kb_documents.keys())
    docs = [state.kb_documents[n] for n in selected_names if n in state.kb_documents and state.kb_documents[n].pages]
    if not docs:
        raise HTTPException(
            status_code=400,
            detail="No documents with readable text are in the Knowledge Base.",
        )

    embedder = _get_embedder(config.embedding_model, config.use_gpu)
    rag = ManuscriptRAGPipeline(
        embedding_model=config.embedding_model,
        chunk_size=req.chunk_size,
        chunk_overlap=req.chunk_overlap,
        use_gpu=config.use_gpu,
        embedder=embedder,
    )
    try:
        chunk_count = rag.build_index_from_documents(docs)
    except Exception as exc:  # noqa: BLE001
        logger.exception("FAISS indexing failed")
        raise HTTPException(status_code=500, detail=f"Indexing failed ({type(exc).__name__}): {exc}") from exc

    state.rag_pipeline = rag
    inv = rag.get_indexed_documents()
    return {
        "chunk_count": chunk_count,
        "document_count": len(inv),
        "dimension": rag.dimension,
        "embedding_model": rag.embedding_model,
        "documents": inv,
    }


@app.get("/api/rag/chunks")
def get_rag_chunks(
    document_filter: Optional[str] = None,
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    _, state = _get_session(x_session_id)
    rag = state.rag_pipeline
    if rag is None or not rag.is_indexed:
        return {"chunks": []}
    return {
        "chunks": [_serialize_chunk(c) for c in rag.get_all_chunks(document_filter=document_filter)]
    }


@app.post("/api/rag/ask")
def ask_rag(
    req: AskQuestionRequest,
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    config = load_config()
    _, state = _get_session(x_session_id)
    rag = state.rag_pipeline
    if rag is None or not rag.is_indexed:
        raise HTTPException(
            status_code=400,
            detail="FAISS index is not built yet. Add documents and click Build Index first.",
        )

    retrieved = rag.retrieve(
        query=req.question,
        top_k=req.top_k,
        min_score=req.min_score,
        document_filter=req.document_filter or None,
    )
    service = ManuscriptLLMService(config)
    resp = service.answer_question(
        question=req.question,
        retrieved_chunks=retrieved,
        language=req.language,
        conversation_history=req.conversation_history,
    )
    return {
        "content": resp.content,
        "used_llm": resp.used_llm,
        "model": resp.model,
        "fallback_reason": resp.fallback_reason,
        "sources": [_serialize_chunk(c) for c in resp.sources],
    }


@app.post("/api/rag/summarize")
def summarize_rag(
    req: SummarizeRequest,
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    config = load_config()
    _, state = _get_session(x_session_id)
    rag = state.rag_pipeline
    if rag is None or not rag.is_indexed:
        raise HTTPException(status_code=400, detail="FAISS index is not built yet.")

    chunks = rag.get_all_chunks(document_filter=req.document_filter or None)
    service = ManuscriptLLMService(config)
    resp = service.summarize_manuscript(
        chunks=chunks,
        language=req.language,
        detail_level=req.detail_level,
    )
    return {
        "content": resp.content,
        "used_llm": resp.used_llm,
        "model": resp.model,
        "fallback_reason": resp.fallback_reason,
        "sources": [_serialize_chunk(c) for c in resp.sources],
    }


@app.post("/api/rag/term-search")
def search_term_rag(
    req: TermSearchRequest,
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    config = load_config()
    _, state = _get_session(x_session_id)
    rag = state.rag_pipeline
    if rag is None or not rag.is_indexed:
        raise HTTPException(status_code=400, detail="FAISS index is not built yet.")

    hits = rag.search_terms(
        term=req.term,
        max_hits=req.max_hits,
        document_filter=req.document_filter or None,
    )
    service = ManuscriptLLMService(config)
    resp = service.explain_term(
        term=req.term,
        matching_chunks=hits,
        language=req.language,
    )
    return {
        "term": req.term.strip(),
        "content": resp.content,
        "used_llm": resp.used_llm,
        "model": resp.model,
        "fallback_reason": resp.fallback_reason,
        "sources": [_serialize_chunk(c) for c in hits],
    }


# ---------------------------------------------------------------------------
# OCR Evaluation Lab Route (Exact CER / WER / Alignment)
# ---------------------------------------------------------------------------
@app.post("/api/eval/compare")
def compare_ocr(req: EvaluationRequest) -> dict:
    try:
        report = evaluate_ocr_output(
            reference_text=req.reference_text,
            hypothesis_text=req.hypothesis_text,
            normalize_unicode=req.normalize_unicode,
            collapse_whitespace=req.collapse_whitespace,
            ignore_punctuation=req.ignore_punctuation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "cer": report.cer,
        "wer": report.wer,
        "char_distance": report.char_distance,
        "word_distance": report.word_distance,
        "ref_chars": report.ref_chars,
        "hyp_chars": report.hyp_chars,
        "ref_words": report.ref_words,
        "hyp_words": report.hyp_words,
        "exact_match": report.exact_match,
        "substitutions": report.substitutions,
        "insertions": report.insertions,
        "deletions": report.deletions,
        "correct_words": report.correct_words,
        "alignment": [asdict(step) for step in report.alignment],
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port)
