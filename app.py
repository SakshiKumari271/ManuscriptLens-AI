"""ManuscriptLens — Digital Manuscript Intelligence & Research Platform.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import io
import json
from typing import Dict, List, Optional

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from src.config import SUPPORTED_IMAGE_TYPES, AppConfig, load_config
from src.document_loader import (
    LoadedDocument,
    document_from_text,
    load_pdf_document,
    load_txt_document,
)
from src.evaluation import EvaluationReport, evaluate_ocr_output
from src.image_processor import (
    ProcessingParams,
    ProcessingResult,
    create_synthetic_demo_image,
    preprocess_manuscript,
)
from src.llm_service import ManuscriptLLMService, ResponseLanguage, check_groq_status
from src.ocr_engine import (
    OCREngine,
    OCRResult,
    draw_ocr_boxes,
    get_ocr_status,
    is_easyocr_available,
)
from src.rag_pipeline import (
    ManuscriptRAGPipeline,
    RetrievedChunk,
    SentenceTransformerEmbedder,
    check_embedding_status,
    check_rag_dependencies,
)
from src.sample_texts import SAMPLE_QUESTIONS, load_sample_manuscripts
from src.ui_styles import CUSTOM_CSS

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ManuscriptLens — Digital Manuscript Intelligence",
    page_icon="ML",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

NAV_OPTIONS = (
    "Document Workspace",
    "OCR & Extraction",
    "Knowledge Assistant",
    "OCR Evaluation Lab",
    "System Dashboard",
)


# ---------------------------------------------------------------------------
# Cached Heavy ML Models (avoid repeated model loading across reruns)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_ocr_engine(languages: tuple[str, ...], use_gpu: bool) -> OCREngine:
    return OCREngine(languages=languages, use_gpu=use_gpu)


@st.cache_resource(show_spinner=False)
def get_embedder(model_name: str, use_gpu: bool) -> SentenceTransformerEmbedder:
    device = "cuda" if use_gpu else "cpu"
    return SentenceTransformerEmbedder(model_name=model_name, device=device)


# ---------------------------------------------------------------------------
# Session State Management
# ---------------------------------------------------------------------------
def _init_session_state(config: AppConfig) -> None:
    defaults = {
        "nav_page": NAV_OPTIONS[0],
        "pending_nav": None,
        # Multi-page image workspace
        "uploaded_pages": [],          # list[dict]: {name, image, processing_result, ocr_result, text}
        "active_page_idx": 0,
        # Backwards-compatible active image shortcuts
        "uploaded_image": None,
        "uploaded_filename": "",
        "processing_params": ProcessingParams(),
        "processing_result": None,
        "ocr_result": None,
        # Curated text editor
        "manuscript_text": "",
        "manuscript_label": "",
        "editor_version": 0,
        # Multi-document knowledge base (dict[doc_name -> LoadedDocument])
        "kb_documents": {},
        "rag_pipeline": None,
        "indexed_chunk_count": 0,
        "indexed_doc_count": 0,
        "indexed_text_hash": None,
        "indexed_embedding_model": config.embedding_model,
        # Research assistant state
        "chat_history": [],
        "last_summary": None,
        "pending_question": None,
        "active_sources": [],
        "active_source_query": "",
        "last_term_result": None,
        # Evaluation lab state
        "last_eval_report": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if st.session_state["nav_page"] not in NAV_OPTIONS:
        st.session_state["nav_page"] = NAV_OPTIONS[0]


def _sync_active_page_shortcuts() -> None:
    """Keep legacy single-page session keys synchronized with the selected page."""
    pages: List[Dict[str, object]] = st.session_state["uploaded_pages"]
    if not pages:
        st.session_state["uploaded_image"] = None
        st.session_state["uploaded_filename"] = ""
        st.session_state["processing_result"] = None
        st.session_state["ocr_result"] = None
        return

    idx = max(0, min(int(st.session_state["active_page_idx"]), len(pages) - 1))
    st.session_state["active_page_idx"] = idx
    active = pages[idx]
    st.session_state["uploaded_image"] = active["image"]
    st.session_state["uploaded_filename"] = active["name"]
    st.session_state["processing_result"] = active["processing_result"]
    st.session_state["ocr_result"] = active["ocr_result"]


def _set_manuscript_text(text: str, label: str = "", reset_index: bool = False) -> None:
    """Update the editable manuscript text cleanly across Streamlit reruns."""
    st.session_state["manuscript_text"] = text
    if label:
        st.session_state["manuscript_label"] = label
    st.session_state["editor_version"] += 1
    if reset_index:
        st.session_state["rag_pipeline"] = None
        st.session_state["indexed_chunk_count"] = 0
        st.session_state["indexed_doc_count"] = 0
        st.session_state["indexed_text_hash"] = None
        st.session_state["active_sources"] = []
        st.session_state["active_source_query"] = ""
        st.session_state["last_summary"] = None


def _upsert_uploaded_pages(new_items: List[tuple[str, Image.Image]]) -> int:
    """Add uploaded images (deduplicating by filename) and preprocess with current params."""
    pages: List[Dict[str, object]] = st.session_state["uploaded_pages"]
    existing_names = {str(p["name"]) for p in pages}
    added = 0
    params: ProcessingParams = st.session_state["processing_params"]

    for name, pil_img in new_items:
        if name in existing_names:
            continue
        proc_res = preprocess_manuscript(pil_img, params)
        pages.append(
            {
                "name": name,
                "image": pil_img,
                "processing_result": proc_res,
                "ocr_result": None,
                "text": "",
            }
        )
        existing_names.add(name)
        added += 1

    if added > 0:
        st.session_state["active_page_idx"] = len(pages) - added
    _sync_active_page_shortcuts()
    return added


def _add_kb_document(doc: LoadedDocument) -> None:
    """Store a ``LoadedDocument`` in the session knowledge base."""
    kb: Dict[str, LoadedDocument] = st.session_state["kb_documents"]
    kb[doc.document_name] = doc


def _build_kb_index(
    config: AppConfig,
    chunk_size: int,
    chunk_overlap: int,
    selected_doc_names: Optional[List[str]] = None,
) -> int:
    kb: Dict[str, LoadedDocument] = st.session_state["kb_documents"]
    docs = [
        kb[name]
        for name in (selected_doc_names if selected_doc_names is not None else list(kb.keys()))
        if name in kb and kb[name].pages
    ]
    if not docs:
        raise ValueError("No documents with readable text are selected for indexing.")

    embedder = get_embedder(config.embedding_model, config.use_gpu)
    rag = ManuscriptRAGPipeline(
        embedding_model=config.embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        use_gpu=config.use_gpu,
        embedder=embedder,
    )
    chunk_count = rag.build_index_from_documents(docs)
    st.session_state["rag_pipeline"] = rag
    st.session_state["indexed_chunk_count"] = chunk_count
    st.session_state["indexed_doc_count"] = len(rag.get_indexed_documents())
    st.session_state["indexed_text_hash"] = rag.source_text_hash
    st.session_state["indexed_embedding_model"] = config.embedding_model
    return chunk_count


# ---------------------------------------------------------------------------
# UI Helper Components
# ---------------------------------------------------------------------------
def _render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ml-page-header">
            <h1 class="ml-page-title">{html.escape(title)}</h1>
            <p class="ml-page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_source_items(chunks: List[RetrievedChunk], score_label: str = "Similarity") -> None:
    for chunk in chunks:
        safe_text = html.escape(chunk.text)
        safe_doc = html.escape(chunk.document_name)
        score_text = f"{int(chunk.score)} match{'es' if chunk.score != 1 else ''}" if score_label == "Matches" else f"{score_label} {chunk.score:.3f}"
        st.markdown(
            f"""
            <div class="ml-source-item">
                <div class="ml-source-header">
                    <span class="ml-source-id">Passage {chunk.chunk_id}</span>
                    <span class="ml-source-score">{html.escape(score_text)}</span>
                </div>
                <div class="ml-source-doc">{safe_doc} · Page {chunk.page_number} · {html.escape(chunk.source_type.upper())}</div>
                <div class="ml-source-body">{safe_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_copy_button(text: str, disabled: bool = False) -> None:
    """Render a compact, styled copy-to-clipboard button matching the light UI."""
    escaped_js = json.dumps(text)
    disabled_attr = "disabled" if disabled else ""
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
        <style>
            * {{ box-sizing: border-box; margin: 0; padding: 0; }}
            body {{
                background: transparent;
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            }}
            button {{
                width: 100%;
                height: 38px;
                border-radius: 6px;
                border: 1px solid #CBD3DF;
                background: #FFFFFF;
                color: #172B4D;
                font-size: 13.5px;
                font-weight: 500;
                cursor: pointer;
                transition: background 0.14s ease, border-color 0.14s ease;
            }}
            button:hover:not(:disabled) {{
                background: #F2F4F7;
                border-color: #172B4D;
            }}
            button:disabled {{
                color: #9AA5B4;
                border-color: #E5E9F0;
                background: #F7F8FA;
                cursor: not-allowed;
            }}
            .copied {{
                color: #25836B !important;
                border-color: #25836B !important;
                background: #EEF6F3 !important;
            }}
        </style>
        </head>
        <body>
            <button id="copyBtn" {disabled_attr} onclick="copyText()">Copy Text</button>
            <script>
                function copyText() {{
                    const content = {escaped_js};
                    const btn = document.getElementById("copyBtn");
                    const done = () => {{
                        btn.textContent = "Copied";
                        btn.classList.add("copied");
                        setTimeout(() => {{
                            btn.textContent = "Copy Text";
                            btn.classList.remove("copied");
                        }}, 1800);
                    }};
                    if (navigator.clipboard && navigator.clipboard.writeText) {{
                        navigator.clipboard.writeText(content).then(done).catch(() => fallback(content, done));
                    }} else {{
                        fallback(content, done);
                    }}
                }}
                function fallback(content, done) {{
                    const ta = document.createElement("textarea");
                    ta.value = content;
                    document.body.appendChild(ta);
                    ta.select();
                    try {{ document.execCommand("copy"); done(); }} catch (e) {{}}
                    document.body.removeChild(ta);
                }}
            </script>
        </body>
        </html>
        """,
        height=40,
    )


def _encode_png(image_array: np.ndarray) -> bytes:
    pil_img = Image.fromarray(image_array, mode="L") if image_array.ndim == 2 else Image.fromarray(image_array, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _navigate_to(page_name: str) -> None:
    """Queue a deterministic page transition before the sidebar radio renders."""
    st.session_state["pending_nav"] = page_name
    st.rerun()


# ---------------------------------------------------------------------------
# Sidebar Navigation & Real System Status
# ---------------------------------------------------------------------------
def _render_sidebar(config: AppConfig) -> str:
    pending_nav = st.session_state.pop("pending_nav", None)
    if pending_nav in NAV_OPTIONS:
        st.session_state["nav_page"] = pending_nav

    with st.sidebar:
        st.markdown(
            """
            <div class="ml-brand">
                <div class="ml-brand-mark">
                    <span class="ml-brand-bar"></span>
                    <span class="ml-brand-title">ManuscriptLens</span>
                </div>
                <div class="ml-brand-subtitle">Digital Manuscript Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="ml-nav-heading">Navigation</div>', unsafe_allow_html=True)
        selected = st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            key="nav_page",
            label_visibility="collapsed",
        )

        ocr_ok, _ = is_easyocr_available()
        embed_ok, _ = check_embedding_status()
        rag_ok, missing_rag = check_rag_dependencies()
        groq_ok, _ = check_groq_status(config)

        processed_pages = len(st.session_state["uploaded_pages"])
        indexed_chunks = st.session_state["indexed_chunk_count"]
        indexed_docs = st.session_state["indexed_doc_count"]

        status_rows = [
            ("Pages", str(processed_pages), "ok" if processed_pages > 0 else "warn"),
            ("Indexed Docs", str(indexed_docs), "ok" if indexed_docs > 0 else "warn"),
            (
                "FAISS Index",
                f"{indexed_chunks} chunks" if indexed_chunks > 0 else "Not built",
                "ok" if indexed_chunks > 0 else "warn",
            ),
            ("EasyOCR", "Ready" if ocr_ok else "Missing", "ok" if ocr_ok else "err"),
            ("Embeddings", "Ready" if embed_ok else "Missing", "ok" if embed_ok else "err"),
            ("Groq LLM", "Connected" if groq_ok else "Fallback", "ok" if groq_ok else "warn"),
        ]

        rows_html = "".join(
            f'<div class="ml-status-row">'
            f'<span class="ml-status-key">{html.escape(k)}</span>'
            f'<span class="ml-status-val"><span class="ml-dot ml-dot-{state}"></span>{html.escape(v)}</span>'
            f"</div>"
            for k, v, state in status_rows
        )

        st.markdown(
            f"""
            <div class="ml-status-panel">
                <div class="ml-nav-heading">System Status</div>
                {rows_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not rag_ok and missing_rag:
            st.caption("Missing: " + ", ".join(missing_rag))

        st.markdown(
            f"""
            <div class="ml-sidebar-meta">
                <div><strong>Embeddings</strong><br>{html.escape(config.embedding_model.split('/')[-1])}</div>
                <div style="margin-top:0.45rem;"><strong>LLM</strong> · {html.escape(config.groq_model)}</div>
                <div style="margin-top:0.45rem;"><strong>Compute</strong> · {'CUDA GPU' if config.use_gpu else 'CPU'}</div>
                <div style="margin-top:0.75rem; color:#7A8496;">
                    EasyOCR Hindi targets modern printed Devanagari. Historical handwritten
                    Sanskrit accuracy requires manual evaluation.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected


# ---------------------------------------------------------------------------
# Page 1: Document Workspace (Single & Multiple Image Upload + OpenCV)
# ---------------------------------------------------------------------------
def _render_document_workspace_page() -> None:
    hdr_left, hdr_right = st.columns([3.2, 1], vertical_alignment="bottom")
    with hdr_left:
        _render_page_header(
            title="Document Workspace",
            subtitle=(
                "Upload one or more manuscript images (JPG, JPEG, PNG), compare OpenCV preprocessing "
                "methods, and export clean scans for OCR."
            ),
        )
    with hdr_right:
        if st.button("Load Demo Scan", width="stretch"):
            demo_img = create_synthetic_demo_image()
            added = _upsert_uploaded_pages([("synthetic_folio_demo.png", demo_img)])
            if added == 0:
                st.info("Demo scan is already loaded in the workspace.")
            else:
                st.rerun()

    pages: List[Dict[str, object]] = st.session_state["uploaded_pages"]

    if not pages:
        uploaded_files = st.file_uploader(
            "Upload Manuscript Images (JPG, JPEG, PNG)",
            type=list(SUPPORTED_IMAGE_TYPES),
            accept_multiple_files=True,
            help="Select one or multiple scans (up to 20 MB each).",
        )
        if uploaded_files:
            loaded: List[tuple[str, Image.Image]] = []
            for f in uploaded_files:
                try:
                    loaded.append((f.name, Image.open(f).convert("RGB")))
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not read '{f.name}': {exc}")
            if loaded:
                _upsert_uploaded_pages(loaded)
                st.rerun()

        st.markdown(
            """
            <div class="ml-empty-surface">
                <div class="ml-empty-title">No manuscript scans loaded</div>
                <p class="ml-empty-body">
                    Upload one or more JPG, JPEG, or PNG images above to inspect and preprocess them
                    with OpenCV, or click <strong>Load Demo Scan</strong> to test the pipeline immediately.
                    For TXT/PDF document search without OCR, open <strong>Knowledge Assistant</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Compact page selector + add/remove actions
    bar_l, bar_m, bar_r = st.columns([2.4, 1, 0.85], vertical_alignment="bottom")
    with bar_l:
        page_names = [f"Page {i + 1} · {p['name']}" for i, p in enumerate(pages)]
        selected_label = st.selectbox(
            "Active manuscript page",
            options=page_names,
            index=min(int(st.session_state["active_page_idx"]), len(pages) - 1),
        )
        new_idx = page_names.index(selected_label)
        if new_idx != st.session_state["active_page_idx"]:
            st.session_state["active_page_idx"] = new_idx
            _sync_active_page_shortcuts()
            st.rerun()

    with bar_m:
        with st.popover("Add more scans", width="stretch"):
            extra_files = st.file_uploader(
                "Upload additional images",
                type=list(SUPPORTED_IMAGE_TYPES),
                accept_multiple_files=True,
                key="workspace_add_more",
            )
            if extra_files and st.button("Import Uploaded Scans", type="primary", width="stretch"):
                loaded = []
                for f in extra_files:
                    try:
                        loaded.append((f.name, Image.open(f).convert("RGB")))
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Could not read '{f.name}': {exc}")
                if loaded:
                    added = _upsert_uploaded_pages(loaded)
                    if added:
                        st.rerun()
                    else:
                        st.info("Selected filename(s) are already in the workspace.")

    with bar_r:
        if st.button("Remove Page", width="stretch"):
            pages.pop(st.session_state["active_page_idx"])
            st.session_state["active_page_idx"] = max(0, st.session_state["active_page_idx"] - 1)
            _sync_active_page_shortcuts()
            st.rerun()

    active_page = pages[st.session_state["active_page_idx"]]
    active_image: Image.Image = active_page["image"]  # type: ignore[assignment]
    current_params: ProcessingParams = st.session_state["processing_params"]

    denoise_options = ["Bilateral", "Gaussian", "Median", "Non-Local Means", "None"]
    thresh_options = ["Gaussian", "Mean"]

    with st.expander("Preprocessing Settings", expanded=False):
        with st.form("cv_preprocessing_form", border=False):
            c1, c2, c3 = st.columns(3, gap="large")
            with c1:
                st.markdown('<div class="ml-section-label">Noise Removal &amp; Deskew</div>', unsafe_allow_html=True)
                denoise_method = st.selectbox(
                    "Denoising filter",
                    options=denoise_options,
                    index=denoise_options.index(current_params.denoise_method),
                )
                denoise_strength = st.slider(
                    "Filter strength",
                    min_value=1,
                    max_value=15,
                    value=int(current_params.denoise_strength),
                    step=2,
                )
                deskew = st.toggle("Auto-deskew tilt (0.3°–15°)", value=bool(current_params.deskew))

            with c2:
                st.markdown('<div class="ml-section-label">Contrast &amp; Sharpness</div>', unsafe_allow_html=True)
                apply_clahe = st.toggle("CLAHE contrast enhancement", value=bool(current_params.apply_clahe))
                clahe_clip = st.slider(
                    "CLAHE clip limit",
                    min_value=1.0,
                    max_value=5.0,
                    value=float(current_params.clahe_clip_limit),
                    step=0.2,
                )
                clahe_tile = st.slider(
                    "CLAHE grid size",
                    min_value=2,
                    max_value=16,
                    value=int(current_params.clahe_tile_size),
                    step=2,
                )
                apply_sharpen = st.toggle("Unsharp mask sharpening", value=bool(current_params.apply_sharpen))
                sharpen_amount = st.slider(
                    "Sharpen amount",
                    min_value=0.1,
                    max_value=2.0,
                    value=float(current_params.sharpen_amount),
                    step=0.1,
                )

            with c3:
                st.markdown('<div class="ml-section-label">Adaptive Thresholding</div>', unsafe_allow_html=True)
                apply_threshold = st.toggle("Enable adaptive thresholding", value=bool(current_params.apply_threshold))
                threshold_method = st.selectbox(
                    "Threshold method",
                    options=thresh_options,
                    index=thresh_options.index(current_params.threshold_method),
                )
                block_size = st.slider(
                    "Block size (odd)",
                    min_value=3,
                    max_value=51,
                    value=int(current_params.threshold_block_size),
                    step=2,
                )
                threshold_c = st.slider(
                    "Constant C",
                    min_value=-10,
                    max_value=30,
                    value=int(current_params.threshold_c),
                    step=1,
                )

            sub_l, sub_m, sub_r = st.columns([2.2, 1.1, 1.1], vertical_alignment="center")
            with sub_l:
                apply_scope = st.checkbox("Apply to all uploaded pages", value=False)
            with sub_m:
                compare_btn = st.form_submit_button("Compare Denoisers", width="stretch")
            with sub_r:
                apply_btn = st.form_submit_button("Process Document", type="primary", width="stretch")

        if apply_btn:
            new_params = ProcessingParams(
                denoise_method=denoise_method,  # type: ignore[arg-type]
                denoise_strength=denoise_strength,
                apply_clahe=apply_clahe,
                clahe_clip_limit=clahe_clip,
                clahe_tile_size=clahe_tile,
                apply_sharpen=apply_sharpen,
                sharpen_amount=sharpen_amount,
                apply_threshold=apply_threshold,
                threshold_method=threshold_method,  # type: ignore[arg-type]
                threshold_block_size=block_size,
                threshold_c=threshold_c,
                deskew=deskew,
            )
            st.session_state["processing_params"] = new_params
            targets = pages if apply_scope else [active_page]
            for item in targets:
                item["processing_result"] = preprocess_manuscript(item["image"], new_params)  # type: ignore[arg-type]
            _sync_active_page_shortcuts()

        if compare_btn:
            st.session_state["show_denoiser_comparison"] = True

    result: ProcessingResult = active_page["processing_result"]  # type: ignore[assignment]
    if result is None:
        result = preprocess_manuscript(active_image, current_params)
        active_page["processing_result"] = result
        _sync_active_page_shortcuts()

    active_params: ProcessingParams = st.session_state["processing_params"]

    # Primary comparison view
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(
            f"""
            <div class="ml-pane-header">
                <span class="ml-pane-title">Original Document</span>
                <span class="ml-pane-meta">{html.escape(str(active_page['name']))}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.image(result.original_rgb, width="stretch")

    with right:
        mode_label = (
            f"Adaptive Threshold ({active_params.threshold_method})"
            if active_params.apply_threshold
            else "Enhanced Grayscale"
        )
        st.markdown(
            f"""
            <div class="ml-pane-header">
                <span class="ml-pane-title">Processed Output</span>
                <span class="ml-pane-meta">{html.escape(mode_label)} · {html.escape(active_params.denoise_method)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.image(result.final_output, width="stretch")

    m = result.metrics
    st.markdown(
        f"""
        <div class="ml-stats-bar">
            <div class="ml-stat-item">
                <span class="ml-stat-label">Resolution</span>
                <span class="ml-stat-value">{html.escape(str(m['resolution']))}</span>
            </div>
            <div class="ml-stat-item">
                <span class="ml-stat-label">Contrast (Std Dev)</span>
                <span class="ml-stat-value">{m['contrast_before']} → {m['contrast_after']}</span>
            </div>
            <div class="ml-stat-item">
                <span class="ml-stat-label">Sharpness (Laplacian Var)</span>
                <span class="ml-stat-value">{m['sharpness_before']} → {m['sharpness_after']}</span>
            </div>
            <div class="ml-stat-item">
                <span class="ml-stat-label">Deskew Angle</span>
                <span class="ml-stat-value">{m['deskew_angle']}°</span>
            </div>
            <div class="ml-stat-item">
                <span class="ml-stat-label">Workspace Pages</span>
                <span class="ml-stat-value">{len(pages)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Intermediate Pipeline Stages", expanded=False):
        s1, s2, s3, s4 = st.columns(4, gap="small")
        s1.image(result.grayscale, caption="1. Grayscale", width="stretch")
        s2.image(result.denoised, caption=f"2. Denoised ({active_params.denoise_method})", width="stretch")
        s3.image(result.enhanced, caption="3. Enhanced", width="stretch")
        s4.image(result.thresholded, caption="4. Adaptive Threshold", width="stretch")

    if st.session_state.get("show_denoiser_comparison"):
        with st.expander("Method Comparison: Gaussian vs Bilateral vs Enhanced (No Threshold)", expanded=True):
            c_g, c_b, c_n = st.columns(3, gap="small")
            for col, label, method, thresh in (
                (c_g, "Gaussian + Adaptive", "Gaussian", True),
                (c_b, "Bilateral + Adaptive", "Bilateral", True),
                (c_n, "Bilateral + CLAHE only", "Bilateral", False),
            ):
                cmp_res = preprocess_manuscript(
                    active_image,
                    ProcessingParams(
                        denoise_method=method,  # type: ignore[arg-type]
                        denoise_strength=active_params.denoise_strength,
                        apply_clahe=True,
                        apply_threshold=thresh,
                        deskew=active_params.deskew,
                    ),
                )
                col.image(cmp_res.final_output, caption=label, width="stretch")
                col.caption(
                    f"Contrast: {cmp_res.metrics['contrast_after']} · Sharpness: {cmp_res.metrics['sharpness_after']}"
                )

    st.markdown("---")
    sp, act_dl, act_next = st.columns([2.1, 1.1, 1.25], vertical_alignment="center")
    with sp:
        st.caption("Compare original and processed outputs before running OCR extraction.")
    with act_dl:
        st.download_button(
            label="Download Processed PNG",
            data=_encode_png(result.final_output),
            file_name=f"processed_{active_page['name']}.png",
            mime="image/png",
            width="stretch",
        )
    with act_next:
        if st.button("Continue to OCR & Extraction", type="primary", width="stretch"):
            _navigate_to("OCR & Extraction")


# ---------------------------------------------------------------------------
# Page 2: OCR & Extraction (EasyOCR Devanagari + Bounding Boxes + Editor)
# ---------------------------------------------------------------------------
def _render_ocr_extraction_page(config: AppConfig) -> None:
    hdr_left, hdr_right = st.columns([3, 1.15], vertical_alignment="bottom")
    with hdr_left:
        _render_page_header(
            title="OCR & Extraction",
            subtitle=(
                "Extract Devanagari text using EasyOCR, inspect detected bounding boxes, "
                "correct transcriptions manually, and save pages to the Knowledge Base."
            ),
        )
    with hdr_right:
        samples = load_sample_manuscripts()
        with st.popover("Load Sample Text", width="stretch"):
            st.caption("Test RAG or Evaluation Lab without running OCR.")
            chosen_sample = st.selectbox(
                "Sample manuscript",
                options=list(samples.keys()),
                label_visibility="collapsed",
            )
            if st.button("Load Selected Sample", type="primary", width="stretch"):
                _set_manuscript_text(samples[chosen_sample], label=chosen_sample)
                _add_kb_document(document_from_text(chosen_sample, samples[chosen_sample], source_type="sample"))
                st.rerun()

    ocr_ok, ocr_status = get_ocr_status()
    if not ocr_ok:
        st.markdown(
            f"""
            <div class="ml-notice">
                <strong>EasyOCR Unavailable:</strong> {html.escape(ocr_status)}.
                Install with <code>pip install easyocr torch torchvision</code> to enable live OCR.
                You can still paste text manually or load a built-in Devanagari sample above.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="ml-notice">
                <strong>OCR Scope:</strong> EasyOCR's pretrained <code>hi</code> model targets modern printed
                Devanagari. Reliable handwritten Sanskrit recognition is <strong>not</strong> claimed without
                ground-truth evaluation in the <strong>OCR Evaluation Lab</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    pages: List[Dict[str, object]] = st.session_state["uploaded_pages"]
    if pages:
        page_names = [f"Page {i + 1} · {p['name']}" for i, p in enumerate(pages)]
        selected_label = st.selectbox(
            "Select page to inspect / extract",
            options=page_names,
            index=min(int(st.session_state["active_page_idx"]), len(pages) - 1),
        )
        new_idx = page_names.index(selected_label)
        if new_idx != st.session_state["active_page_idx"]:
            st.session_state["active_page_idx"] = new_idx
            _sync_active_page_shortcuts()
            page_text = str(pages[new_idx].get("text", ""))
            if page_text:
                _set_manuscript_text(page_text, label=str(pages[new_idx]["name"]))
            st.rerun()

    active_page = pages[st.session_state["active_page_idx"]] if pages else None
    uploaded_img: Optional[Image.Image] = active_page["image"] if active_page else None  # type: ignore[assignment]
    proc_result: Optional[ProcessingResult] = active_page["processing_result"] if active_page else None  # type: ignore[assignment]
    last_ocr: Optional[OCRResult] = active_page["ocr_result"] if active_page else None  # type: ignore[assignment]

    left_pane, right_pane = st.columns([1, 1.08], gap="large")

    with left_pane:
        st.markdown(
            """
            <div class="ml-pane-header">
                <span class="ml-pane-title">Document Previews</span>
                <span class="ml-pane-meta">Visual reference</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if uploaded_img is None:
            st.markdown(
                """
                <div class="ml-empty-surface">
                    <div class="ml-empty-title">No scan uploaded</div>
                    <p class="ml-empty-body">
                        Upload JPG, JPEG, or PNG scans in <strong>Document Workspace</strong> to run EasyOCR.
                        You may also edit text directly or load a built-in Devanagari sample from the top right.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            has_boxes = last_ocr is not None and last_ocr.success and bool(last_ocr.blocks)
            tab_labels = ["Original", "Processed"] + (["Detected Regions"] if has_boxes else [])
            tabs = st.tabs(tab_labels)

            with tabs[0]:
                orig_rgb = proc_result.original_rgb if proc_result else np.array(uploaded_img.convert("RGB"))
                st.image(orig_rgb, caption=str(active_page["name"]), width="stretch")  # type: ignore[index]

            with tabs[1]:
                if proc_result is not None:
                    st.image(proc_result.final_output, caption="Preprocessed OpenCV output", width="stretch")

            if has_boxes and last_ocr is not None:
                with tabs[2]:
                    base_rgb = proc_result.original_rgb if proc_result else np.array(uploaded_img.convert("RGB"))
                    annotated = draw_ocr_boxes(base_rgb, last_ocr.blocks)
                    st.image(
                        annotated,
                        caption="Navy: conf ≥ 0.50 · Red: conf < 0.50 · Slate: conf N/A (paragraph mode)",
                        width="stretch",
                    )

            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown('<div class="ml-section-label">EasyOCR Extraction</div>', unsafe_allow_html=True)
                o1, o2 = st.columns(2)
                with o1:
                    source_choice = st.selectbox(
                        "Source image",
                        options=["Processed output", "Enhanced grayscale", "Original image"],
                        index=0,
                    )
                    min_conf = st.slider("Min confidence filter", 0.0, 0.9, 0.15, 0.05)
                with o2:
                    include_en = st.checkbox("Include English (en)", value=False)
                    paragraph_mode = st.checkbox("Merge nearby lines", value=False)
                    extract_all = st.checkbox("Extract all uploaded pages", value=False, disabled=(len(pages) <= 1))

                run_ocr = st.button(
                    "Run OCR Extraction",
                    type="primary",
                    width="stretch",
                    disabled=not ocr_ok,
                )

            if run_ocr and active_page is not None:
                languages = ("hi", "en") if include_en else ("hi",)
                targets = pages if extract_all else [active_page]
                combined_parts: List[str] = []
                engine = get_ocr_engine(languages=languages, use_gpu=config.use_gpu)

                with st.spinner(f"Running EasyOCR on {len(targets)} page(s) (first run downloads model weights)…"):
                    for p_idx, item in enumerate(targets, start=1):
                        p_res: ProcessingResult = item["processing_result"] or preprocess_manuscript(  # type: ignore[assignment]
                            item["image"], st.session_state["processing_params"]  # type: ignore[arg-type]
                        )
                        item["processing_result"] = p_res
                        if source_choice == "Processed output":
                            ocr_input = p_res.final_output
                        elif source_choice == "Enhanced grayscale":
                            ocr_input = p_res.enhanced
                        else:
                            ocr_input = cv2.cvtColor(p_res.original_rgb, cv2.COLOR_RGB2BGR)

                        res = engine.extract_text(
                            ocr_input,
                            min_confidence=min_conf,
                            paragraph=paragraph_mode,
                        )
                        item["ocr_result"] = res
                        if res.success and res.text:
                            item["text"] = res.text
                            combined_parts.append(
                                f"--- Page {p_idx} ({item['name']}) ---\n{res.text}"
                                if len(targets) > 1
                                else res.text
                            )
                        elif not res.success:
                            st.error(f"{item['name']}: {res.error_message}")

                _sync_active_page_shortcuts()
                if combined_parts:
                    joined = "\n\n".join(combined_parts)
                    label = (
                        f"OCR Batch ({len(targets)} pages)"
                        if len(targets) > 1
                        else str(active_page["name"])
                    )
                    _set_manuscript_text(joined, label=label)
                    st.rerun()
                else:
                    st.warning("EasyOCR found no text above the selected confidence threshold.")

    with right_pane:
        active_label = st.session_state["manuscript_label"] or "Editable transcription"
        st.markdown(
            f"""
            <div class="ml-pane-header">
                <span class="ml-pane-title">Extracted Text</span>
                <span class="ml-pane-meta">{html.escape(active_label)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Render OCR confidence metrics ONLY when real EasyOCR output exists.
        if last_ocr is not None and last_ocr.success and last_ocr.blocks:
            mean_conf_display = (
                f"{last_ocr.mean_confidence:.1%}"
                if last_ocr.mean_confidence is not None
                else "N/A"
            )
            st.markdown(
                f"""
                <div class="ml-stats-bar" style="margin-top:0; margin-bottom:0.7rem;">
                    <div class="ml-stat-item">
                        <span class="ml-stat-label">OCR Regions</span>
                        <span class="ml-stat-value">{len(last_ocr.blocks)}</span>
                    </div>
                    <div class="ml-stat-item">
                        <span class="ml-stat-label">Mean Confidence</span>
                        <span class="ml-stat-value">{mean_conf_display}</span>
                    </div>
                    <div class="ml-stat-item">
                        <span class="ml-stat-label">Languages</span>
                        <span class="ml-stat-value">{html.escape(', '.join(last_ocr.languages))}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if last_ocr.mean_confidence is None:
                st.caption("Confidence scores are not returned by EasyOCR in paragraph mode.")

        editor_key = f"ocr_text_editor_{st.session_state['editor_version']}"
        edited_text = st.text_area(
            "Extracted Devanagari / Hindi text",
            value=st.session_state["manuscript_text"],
            height=390,
            key=editor_key,
            label_visibility="collapsed",
            placeholder="Run EasyOCR on the document, paste text here, or load a sample manuscript…",
        )
        if edited_text != st.session_state["manuscript_text"]:
            st.session_state["manuscript_text"] = edited_text
            if active_page is not None:
                active_page["text"] = edited_text

        stripped = st.session_state["manuscript_text"].strip()
        char_count = len(stripped)
        word_count = len(stripped.split()) if char_count else 0
        st.caption(f"{char_count:,} characters  ·  {word_count:,} words")

        a_copy, a_dl, a_save, a_clr = st.columns([0.95, 1.05, 1.25, 0.75])
        with a_copy:
            _render_copy_button(st.session_state["manuscript_text"], disabled=(char_count == 0))
        with a_dl:
            st.download_button(
                "Download .txt",
                data=st.session_state["manuscript_text"].encode("utf-8"),
                file_name="extracted_manuscript.txt",
                mime="text/plain; charset=utf-8",
                disabled=(char_count == 0),
                width="stretch",
            )
        with a_save:
            if st.button("Add to Knowledge Base", type="primary", disabled=(char_count == 0), width="stretch"):
                doc_name = st.session_state["manuscript_label"] or "OCR Manuscript"
                page_no = int(st.session_state["active_page_idx"]) + 1 if pages else 1
                _add_kb_document(
                    document_from_text(
                        document_name=doc_name,
                        text=stripped,
                        source_type="ocr",
                        page_number=page_no,
                    )
                )
                st.success(f"Added '{doc_name}' to Knowledge Base.")
        with a_clr:
            if st.button("Clear", disabled=(char_count == 0), width="stretch"):
                _set_manuscript_text("", label="")
                st.rerun()

        if last_ocr is not None and last_ocr.success and last_ocr.blocks:
            with st.expander(f"OCR Region Breakdown ({len(last_ocr.blocks)} detections)", expanded=False):
                st.dataframe(
                    [
                        {
                            "#": i + 1,
                            "Text": b.text,
                            "Confidence": round(b.confidence, 3) if b.confidence is not None else "N/A",
                        }
                        for i, b in enumerate(last_ocr.blocks)
                    ],
                    width="stretch",
                    hide_index=True,
                )


# ---------------------------------------------------------------------------
# Page 3: Knowledge Assistant (Multi-Doc TXT/PDF/OCR RAG + Follow-up + Terms)
# ---------------------------------------------------------------------------
def _render_knowledge_assistant_page(config: AppConfig) -> None:
    _render_page_header(
        title="Knowledge Assistant",
        subtitle=(
            "Build a metadata-aware FAISS knowledge base from OCR text, TXT, or PDF documents. "
            "Ask grounded questions, request Hindi/English explanations, or search specific Sanskrit terms."
        ),
    )

    kb: Dict[str, LoadedDocument] = st.session_state["kb_documents"]
    samples = load_sample_manuscripts()

    # Document Ingestion Panel
    with st.expander("Knowledge Base Documents (OCR · TXT · PDF · Sample)", expanded=(len(kb) == 0)):
        ing_l, ing_m, ing_r = st.columns([1.6, 1.1, 1.1], vertical_alignment="bottom")
        with ing_l:
            kb_files = st.file_uploader(
                "Upload TXT or PDF documents",
                type=["txt", "pdf"],
                accept_multiple_files=True,
                key="kb_file_uploader",
            )
            if kb_files and st.button("Add Uploaded Files", width="stretch"):
                added_names: List[str] = []
                for f in kb_files:
                    raw = f.getvalue()
                    try:
                        if f.name.lower().endswith(".pdf"):
                            doc = load_pdf_document(f.name, raw)
                        else:
                            doc = load_txt_document(f.name, raw)
                        if doc.warning:
                            st.warning(doc.warning)
                        if doc.pages:
                            _add_kb_document(doc)
                            added_names.append(f"{f.name} ({doc.page_count}p)")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Failed to load '{f.name}': {exc}")
                if added_names:
                    st.success("Added: " + ", ".join(added_names))

        with ing_m:
            has_ocr_text = bool(st.session_state["manuscript_text"].strip())
            st.caption("Current OCR / editor text")
            if st.button("Import Active Text", disabled=not has_ocr_text, width="stretch"):
                label = st.session_state["manuscript_label"] or "Active OCR Text"
                _add_kb_document(
                    document_from_text(
                        document_name=label,
                        text=st.session_state["manuscript_text"],
                        source_type="ocr",
                    )
                )
                st.success(f"Imported '{label}'.")

        with ing_r:
            chosen_sample = st.selectbox("Built-in Devanagari sample", options=list(samples.keys()))
            if st.button("Add Sample", width="stretch"):
                _add_kb_document(
                    document_from_text(chosen_sample, samples[chosen_sample], source_type="sample")
                )
                st.success(f"Added sample '{chosen_sample}'.")

        if kb:
            doc_rows = [
                {
                    "Document": d.document_name,
                    "Type": d.source_type.upper(),
                    "Pages": d.page_count,
                    "Characters": f"{d.total_chars:,}",
                }
                for d in kb.values()
            ]
            st.dataframe(doc_rows, width="stretch", hide_index=True)

            rm_l, rm_r = st.columns([2.5, 1], vertical_alignment="bottom")
            with rm_l:
                to_remove = st.selectbox("Remove document", options=list(kb.keys()), label_visibility="collapsed")
            with rm_r:
                if st.button("Remove Selected", width="stretch"):
                    kb.pop(to_remove, None)
                    st.rerun()

    # Honest dependency / credential notices
    embed_ok, embed_status = check_embedding_status()
    groq_ok, groq_status = check_groq_status(config)

    if not embed_ok:
        st.markdown(
            f"""
            <div class="ml-notice">
                <strong>Embedding Stack Incomplete:</strong> {html.escape(embed_status)}.
                Install with <code>pip install sentence-transformers torch torchvision</code> to build FAISS indexes.
            </div>
            """,
            unsafe_allow_html=True,
        )
    if not groq_ok:
        st.markdown(
            f"""
            <div class="ml-notice">
                <strong>LLM Fallback Active:</strong> {html.escape(groq_status)}.
                Retrieval and source attribution remain fully functional when indexed.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not kb:
        st.info("Add at least one document (OCR text, TXT, PDF, or built-in sample) above to build the FAISS index.")
        return

    # Control Toolbar
    rag_pipeline: Optional[ManuscriptRAGPipeline] = st.session_state["rag_pipeline"]
    doc_names = list(kb.keys())
    filter_options = ["All indexed documents"] + doc_names

    tb1, tb2, tb3, tb4 = st.columns([2.0, 1.0, 1.0, 0.95], vertical_alignment="bottom")
    with tb1:
        doc_scope = st.selectbox("Search scope", options=filter_options, index=0)
    with tb2:
        response_language: ResponseLanguage = st.selectbox(
            "Language",
            options=["English", "Hindi", "Bilingual"],
            index=0,
        )  # type: ignore[assignment]
    with tb3:
        build_btn = st.button("Build Index", type="primary", width="stretch", disabled=not embed_ok)
    with tb4:
        summarize_btn = st.button("Summarize", width="stretch")

    with st.expander("Retrieval & Chunking Settings", expanded=False):
        r1, r2, r3, r4, r5 = st.columns(5)
        with r1:
            chunk_size = st.number_input("Chunk size (chars)", 150, 1500, config.chunk_size, 50)
        with r2:
            chunk_overlap = st.number_input("Chunk overlap", 0, 400, config.chunk_overlap, 20)
        with r3:
            top_k = st.slider("Top-K passages", 1, 8, config.top_k_results)
        with r4:
            min_score = st.slider("Min similarity", 0.0, 0.85, config.min_similarity_score, 0.05)
        with r5:
            summary_detail = st.selectbox("Summary detail", options=["Concise", "Detailed"], index=0)

    if build_btn:
        try:
            with st.spinner(f"Chunking {len(kb)} document(s) and building FAISS index…"):
                count = _build_kb_index(config, int(chunk_size), int(chunk_overlap))
            rag_pipeline = st.session_state["rag_pipeline"]
            st.toast(f"Indexed {count} passages across {st.session_state['indexed_doc_count']} document(s).")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Indexing failed ({type(exc).__name__}): {exc}")
            return

    if rag_pipeline is not None and rag_pipeline.is_indexed:
        doc_summary = rag_pipeline.get_indexed_documents()
        st.markdown(
            f"""
            <div class="ml-notice ml-notice-ok">
                <strong>FAISS Index Active:</strong> {len(rag_pipeline.chunks)} passage(s) from
                {len(doc_summary)} document(s) · {rag_pipeline.dimension}-dim ·
                <code>{html.escape(rag_pipeline.embedding_model.split('/')[-1])}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.caption("Click **Build Index** to chunk, embed, and index all documents currently in the Knowledge Base.")

    active_doc_filter = None if doc_scope == "All indexed documents" else doc_scope
    llm_service = ManuscriptLLMService(config)

    # Summarization
    if summarize_btn:
        if rag_pipeline is None or not rag_pipeline.is_indexed:
            st.warning("Build the FAISS index first before summarizing.")
        else:
            scope_chunks = rag_pipeline.get_all_chunks(document_filter=active_doc_filter)
            with st.spinner("Generating grounded summary…"):
                summary_resp = llm_service.summarize_manuscript(
                    chunks=scope_chunks,
                    language=response_language,
                    detail_level=summary_detail,  # type: ignore[arg-type]
                )
            st.session_state["last_summary"] = summary_resp
            st.session_state["active_sources"] = list(summary_resp.sources)
            st.session_state["active_source_query"] = f"Summary ({doc_scope})"

    # Main Research Split: Chat + Term Search (left) | Source Attribution (right)
    chat_col, src_col = st.columns([1.38, 1], gap="large")

    with chat_col:
        mode_tab_chat, mode_tab_term = st.tabs(["Research Conversation", "Sanskrit / Term Search"])

        with mode_tab_term:
            st.caption("Search exact Devanagari, Sanskrit, or English terms across indexed passages.")
            t_in, t_btn = st.columns([3, 1], vertical_alignment="bottom")
            with t_in:
                term_query = st.text_input("Term", placeholder="e.g. विद्या, तुलसी, पांडुलिपि", label_visibility="collapsed")
            with t_btn:
                run_term = st.button("Search Term", type="primary", width="stretch")

            if run_term:
                if rag_pipeline is None or not rag_pipeline.is_indexed:
                    st.warning("Build the FAISS index first to search indexed passages.")
                elif not term_query.strip():
                    st.warning("Enter a term to search.")
                else:
                    hits = rag_pipeline.search_terms(term_query, document_filter=active_doc_filter)
                    term_resp = llm_service.explain_term(term_query, hits, language=response_language)
                    st.session_state["last_term_result"] = (term_query.strip(), term_resp, hits)
                    st.session_state["active_sources"] = hits
                    st.session_state["active_source_query"] = f"Term: {term_query.strip()}"

            if st.session_state["last_term_result"] is not None:
                t_name, t_resp, t_hits = st.session_state["last_term_result"]
                with st.container(border=True):
                    st.markdown(f'<div class="ml-section-label">Term Analysis · {html.escape(t_name)}</div>', unsafe_allow_html=True)
                    st.markdown(t_resp.content)
                    st.markdown(
                        f'<div class="ml-answer-meta">'
                        f'<span>Found in {len(t_hits)} passage(s)</span>'
                        f'<span>Engine: {html.escape(t_resp.model)}</span>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        with mode_tab_chat:
            if st.session_state["last_summary"] is not None:
                s_resp = st.session_state["last_summary"]
                with st.container(border=True):
                    st.markdown('<div class="ml-section-label">Summary</div>', unsafe_allow_html=True)
                    st.markdown(s_resp.content)
                    st.markdown(
                        f'<div class="ml-answer-meta">'
                        f'<span>Engine: {html.escape(s_resp.model)}</span>'
                        f'<span>Grounded on {len(s_resp.sources)} passage(s)</span>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            if not st.session_state["chat_history"]:
                st.caption("Suggested verification queries:")
                sq_cols = st.columns(2)
                for idx, sample_q in enumerate(SAMPLE_QUESTIONS[:4]):
                    if sq_cols[idx % 2].button(sample_q, key=f"starter_q_{idx}", width="stretch"):
                        st.session_state["pending_question"] = sample_q

            for entry in st.session_state["chat_history"]:
                with st.chat_message("user"):
                    st.markdown(entry["question"])
                with st.chat_message("assistant"):
                    st.markdown(entry["answer"])
                    src_count = len(entry["sources"])
                    st.markdown(
                        f'<div class="ml-answer-meta">'
                        f'<span>Engine: {html.escape(entry["model"])}</span>'
                        f'<span>Language: {html.escape(entry["language"])}</span>'
                        f'<span>{src_count} cited passage{"s" if src_count != 1 else ""}</span>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    if entry["sources"]:
                        with st.expander(f"View citations ({src_count})", expanded=False):
                            _render_source_items(entry["sources"])

            if st.session_state["chat_history"]:
                if st.button("Clear Conversation"):
                    st.session_state["chat_history"] = []
                    st.session_state["active_sources"] = []
                    st.session_state["active_source_query"] = ""
                    st.rerun()

            user_input = st.chat_input("Ask a question or follow-up (English or Hindi)…")
            question = st.session_state.pop("pending_question", None) or user_input

            if question:
                if rag_pipeline is None or not rag_pipeline.is_indexed:
                    if not embed_ok:
                        st.error("Cannot retrieve yet: sentence-transformers is not installed.")
                        return
                    try:
                        with st.spinner("Building FAISS index…"):
                            _build_kb_index(config, int(chunk_size), int(chunk_overlap))
                        rag_pipeline = st.session_state["rag_pipeline"]
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Could not build FAISS index: {exc}")
                        return

                assert rag_pipeline is not None
                with st.spinner("Retrieving relevant passages and generating grounded answer…"):
                    retrieved = rag_pipeline.retrieve(
                        query=question,
                        top_k=int(top_k),
                        min_score=float(min_score),
                        document_filter=active_doc_filter,
                    )
                    answer_resp = llm_service.answer_question(
                        question=question,
                        retrieved_chunks=retrieved,
                        language=response_language,
                        conversation_history=st.session_state["chat_history"],
                    )

                st.session_state["chat_history"].append(
                    {
                        "question": question,
                        "answer": answer_resp.content,
                        "model": answer_resp.model,
                        "language": response_language,
                        "sources": retrieved,
                    }
                )
                st.session_state["active_sources"] = retrieved
                st.session_state["active_source_query"] = question
                st.rerun()

    with src_col:
        st.markdown(
            """
            <div class="ml-pane-header">
                <span class="ml-pane-title">Source Attribution</span>
                <span class="ml-pane-meta">Retrieved passages</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        active_sources: List[RetrievedChunk] = st.session_state["active_sources"]
        active_query: str = st.session_state["active_source_query"]
        score_label = "Matches" if active_query.startswith("Term:") else "Similarity"

        if active_sources:
            if active_query:
                st.caption(f"Evidence for: *{active_query}*")
            _render_source_items(active_sources, score_label=score_label)
        elif active_query:
            st.markdown(
                """
                <div class="ml-empty-surface" style="padding:1.35rem 1.1rem;">
                    <div class="ml-empty-title">No matching passages</div>
                    <p class="ml-empty-body">
                        No indexed passage met the search criteria or minimum cosine similarity threshold.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="ml-empty-surface" style="padding:1.5rem 1.1rem;">
                    <div class="ml-empty-title">Citations appear here</div>
                    <p class="ml-empty-body">
                        Ask a question, search a term, or generate a summary to inspect supporting
                        passages with exact document names and page numbers.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if rag_pipeline is not None and rag_pipeline.is_indexed:
            with st.expander(f"Browse indexed passages ({len(rag_pipeline.chunks)})", expanded=False):
                _render_source_items(rag_pipeline.get_all_chunks(document_filter=active_doc_filter))


# ---------------------------------------------------------------------------
# Page 4: OCR Evaluation Lab (Real CER / WER / Edit Distance + Diff Viz)
# ---------------------------------------------------------------------------
def _render_evaluation_lab_page() -> None:
    _render_page_header(
        title="OCR Evaluation Lab",
        subtitle=(
            "Measure exact Character Error Rate (CER), Word Error Rate (WER), and Levenshtein "
            "edit distances by comparing OCR output against manually verified ground-truth text."
        ),
    )

    prefill_hyp = st.session_state["manuscript_text"]

    opt_l, opt_m, opt_r = st.columns(3)
    with opt_l:
        norm_unicode = st.checkbox("Normalize Unicode (NFC)", value=True)
    with opt_m:
        collapse_ws = st.checkbox("Collapse extra whitespace", value=True)
    with opt_r:
        ignore_punct = st.checkbox("Ignore punctuation & dandas (। ॥)", value=False)

    col_ref, col_hyp = st.columns(2, gap="large")
    with col_ref:
        st.markdown(
            """
            <div class="ml-pane-header">
                <span class="ml-pane-title">Ground-Truth Reference</span>
                <span class="ml-pane-meta">Manually verified text</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        ref_text = st.text_area(
            "Ground-truth reference text",
            height=220,
            key="eval_reference_input",
            label_visibility="collapsed",
            placeholder="Paste or type the manually verified transcription here…",
        )

    with col_hyp:
        st.markdown(
            """
            <div class="ml-pane-header">
                <span class="ml-pane-title">OCR Output (Hypothesis)</span>
                <span class="ml-pane-meta">Extracted text to evaluate</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        hyp_text = st.text_area(
            "OCR hypothesis text",
            value=prefill_hyp,
            height=220,
            key="eval_hypothesis_input",
            label_visibility="collapsed",
            placeholder="Extracted OCR text appears here (or paste any OCR output to benchmark)…",
        )

    b_run, b_clr, _ = st.columns([1.2, 0.9, 2.9])
    with b_run:
        run_eval = st.button("Compute CER & WER", type="primary", width="stretch")
    with b_clr:
        if st.button("Reset Report", width="stretch"):
            st.session_state["last_eval_report"] = None
            st.rerun()

    if run_eval:
        try:
            report = evaluate_ocr_output(
                reference_text=ref_text,
                hypothesis_text=hyp_text,
                normalize_unicode=norm_unicode,
                collapse_whitespace=collapse_ws,
                ignore_punctuation=ignore_punct,
            )
            st.session_state["last_eval_report"] = report
        except ValueError as exc:
            st.error(str(exc))
            return

    report: Optional[EvaluationReport] = st.session_state["last_eval_report"]
    if report is None:
        st.info("Enter both a verified ground-truth reference and OCR output, then click **Compute CER & WER**.")
        return

    st.markdown(
        f"""
        <div class="ml-dash-grid">
            <div class="ml-dash-card">
                <div class="ml-dash-label">Character Error Rate (CER)</div>
                <div class="ml-dash-value">{report.cer * 100:.2f}%</div>
                <div class="ml-dash-sub">Edit distance: {report.char_distance} / {report.ref_chars} chars</div>
            </div>
            <div class="ml-dash-card">
                <div class="ml-dash-label">Word Error Rate (WER)</div>
                <div class="ml-dash-value">{report.wer * 100:.2f}%</div>
                <div class="ml-dash-sub">Edit distance: {report.word_distance} / {report.ref_words} words</div>
            </div>
            <div class="ml-dash-card">
                <div class="ml-dash-label">Character Edit Distance</div>
                <div class="ml-dash-value">{report.char_distance}</div>
                <div class="ml-dash-sub">Ref: {report.ref_chars} · Hyp: {report.hyp_chars}</div>
            </div>
            <div class="ml-dash-card">
                <div class="ml-dash-label">Word Edit Distance</div>
                <div class="ml-dash-value">{report.word_distance}</div>
                <div class="ml-dash-sub">Exact match: {'Yes' if report.exact_match else 'No'}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    viz_col, diff_col = st.columns([1, 1.35], gap="large")

    with viz_col:
        st.markdown('<div class="ml-section-label">Word-Level Operation Breakdown</div>', unsafe_allow_html=True)
        chart_df = pd.DataFrame(
            [
                {"Operation": "Correct", "Count": report.correct_words},
                {"Operation": "Substitutions", "Count": report.substitutions},
                {"Operation": "Insertions", "Count": report.insertions},
                {"Operation": "Deletions", "Count": report.deletions},
            ]
        )
        chart = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Operation:N", sort=None, axis=alt.Axis(labelAngle=0, title=None)),
                y=alt.Y("Count:Q", title="Words", axis=alt.Axis(tickMinStep=1)),
                color=alt.Color(
                    "Operation:N",
                    legend=None,
                    scale=alt.Scale(
                        domain=["Correct", "Substitutions", "Insertions", "Deletions"],
                        range=["#25836B", "#B58A52", "#C44D4D", "#687386"],
                    ),
                ),
                tooltip=["Operation", "Count"],
            )
            .properties(height=250)
            .configure_view(strokeWidth=0)
            .configure(background="#FFFFFF")
        )
        st.altair_chart(chart, width="stretch")

    with diff_col:
        st.markdown('<div class="ml-section-label">Word Alignment Diff</div>', unsafe_allow_html=True)
        spans: List[str] = []
        for step in report.alignment:
            if step.op == "equal":
                spans.append(f'<span class="ml-tok ml-tok-eq">{html.escape(step.ref_token)}</span>')
            elif step.op == "substitute":
                spans.append(
                    f'<span class="ml-tok ml-tok-sub" title="Expected: {html.escape(step.ref_token)}">'
                    f"{html.escape(step.ref_token)} → {html.escape(step.hyp_token)}</span>"
                )
            elif step.op == "insert":
                spans.append(f'<span class="ml-tok ml-tok-ins" title="Extra OCR word">+{html.escape(step.hyp_token)}</span>')
            else:
                spans.append(f'<span class="ml-tok ml-tok-del" title="Missed by OCR">−{html.escape(step.ref_token)}</span>')

        st.markdown(f'<div class="ml-diff-box">{"".join(spans)}</div>', unsafe_allow_html=True)
        st.caption("Legend: plain = match · amber = substitution (`ref → hyp`) · red `+` = insertion · gray `−` = deletion")


# ---------------------------------------------------------------------------
# Page 5: System Dashboard (Real Live Telemetry Only)
# ---------------------------------------------------------------------------
def _render_system_dashboard_page(config: AppConfig) -> None:
    _render_page_header(
        title="System Dashboard",
        subtitle=(
            "Live runtime status of installed AI/ML components, FAISS index health, "
            "and session document counts. All values reflect actual application state."
        ),
    )

    ocr_ok, ocr_detail = get_ocr_status()
    embed_ok, embed_detail = check_embedding_status()
    rag_ok, missing_rag = check_rag_dependencies()
    groq_ok, groq_detail = check_groq_status(config)

    rag_pipeline: Optional[ManuscriptRAGPipeline] = st.session_state["rag_pipeline"]
    faiss_ready = rag_pipeline is not None and rag_pipeline.is_indexed
    processed_pages = len(st.session_state["uploaded_pages"])
    kb_docs: Dict[str, LoadedDocument] = st.session_state["kb_documents"]
    indexed_docs = st.session_state["indexed_doc_count"]
    indexed_chunks = st.session_state["indexed_chunk_count"]

    def _dot(ok: bool, warn: bool = False) -> str:
        cls = "ok" if ok else ("warn" if warn else "err")
        return f'<span class="ml-dot ml-dot-{cls}"></span>'

    st.markdown(
        f"""
        <div class="ml-dash-grid">
            <div class="ml-dash-card">
                <div class="ml-dash-label">OCR Engine (EasyOCR)</div>
                <div class="ml-dash-value" style="font-size:1.05rem;">{_dot(ocr_ok)} {'Available' if ocr_ok else 'Unavailable'}</div>
                <div class="ml-dash-sub">{html.escape(ocr_detail)}</div>
            </div>
            <div class="ml-dash-card">
                <div class="ml-dash-label">Embedding Model</div>
                <div class="ml-dash-value" style="font-size:1.05rem;">{_dot(embed_ok)} {'Available' if embed_ok else 'Unavailable'}</div>
                <div class="ml-dash-sub">{html.escape(embed_detail)}</div>
            </div>
            <div class="ml-dash-card">
                <div class="ml-dash-label">FAISS Index Status</div>
                <div class="ml-dash-value" style="font-size:1.05rem;">{_dot(faiss_ready, warn=not faiss_ready)} {'Built' if faiss_ready else 'Not Built'}</div>
                <div class="ml-dash-sub">{f'{indexed_chunks} vector(s) · {rag_pipeline.dimension}d' if faiss_ready and rag_pipeline else 'Index documents in Knowledge Assistant'}</div>
            </div>
            <div class="ml-dash-card">
                <div class="ml-dash-label">LLM Connection (Groq)</div>
                <div class="ml-dash-value" style="font-size:1.05rem;">{_dot(groq_ok, warn=not groq_ok)} {'Configured' if groq_ok else 'Fallback'}</div>
                <div class="ml-dash-sub">{html.escape(groq_detail)}</div>
            </div>
            <div class="ml-dash-card">
                <div class="ml-dash-label">Indexed Documents</div>
                <div class="ml-dash-value">{indexed_docs}</div>
                <div class="ml-dash-sub">{len(kb_docs)} document(s) loaded in session KB</div>
            </div>
            <div class="ml-dash-card">
                <div class="ml-dash-label">Processed Pages</div>
                <div class="ml-dash-value">{processed_pages}</div>
                <div class="ml-dash-sub">Uploaded &amp; preprocessed in Workspace</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="ml-section-label">Active Configuration</div>', unsafe_allow_html=True)
    cfg_rows = [
        {"Setting": "Embedding Model", "Value": config.embedding_model},
        {"Setting": "Groq LLM Model", "Value": config.groq_model},
        {"Setting": "Compute Device", "Value": "CUDA GPU" if config.use_gpu else "CPU"},
        {"Setting": "Default Chunk Size / Overlap", "Value": f"{config.chunk_size} / {config.chunk_overlap} chars"},
        {"Setting": "Default Top-K / Min Similarity", "Value": f"{config.top_k_results} / {config.min_similarity_score}"},
        {"Setting": "RAG Dependency Check", "Value": "Complete" if rag_ok else "Missing: " + ", ".join(missing_rag)},
    ]
    st.dataframe(cfg_rows, width="stretch", hide_index=True)

    st.markdown('<div class="ml-section-label">Indexed Document Inventory</div>', unsafe_allow_html=True)
    if faiss_ready and rag_pipeline is not None:
        inv_rows = [
            {
                "Document": d["document_name"],
                "Source Type": str(d["source_type"]).upper(),
                "Pages": d["page_count"],
                "Indexed Chunks": d["chunk_count"],
            }
            for d in rag_pipeline.get_indexed_documents()
        ]
        st.dataframe(inv_rows, width="stretch", hide_index=True)
    else:
        st.caption("No documents are currently indexed in FAISS.")

    if not ocr_ok or not embed_ok or not groq_ok:
        st.markdown("---")
        st.markdown('<div class="ml-section-label">Setup Guidance</div>', unsafe_allow_html=True)
        cmds = []
        if not ocr_ok or not embed_ok:
            cmds.append("pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
            pkgs = []
            if not ocr_ok:
                pkgs.append("easyocr")
            if not embed_ok:
                pkgs.append("sentence-transformers")
            if pkgs:
                cmds.append("pip install " + " ".join(pkgs))
        if not groq_ok:
            cmds.append("Copy-Item .env.example .env   # then set GROQ_API_KEY in .env")
        st.code("\n".join(cmds), language="powershell")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    config = load_config()
    _init_session_state(config)
    page = _render_sidebar(config)

    if page == "Document Workspace":
        _render_document_workspace_page()
    elif page == "OCR & Extraction":
        _render_ocr_extraction_page(config)
    elif page == "Knowledge Assistant":
        _render_knowledge_assistant_page(config)
    elif page == "OCR Evaluation Lab":
        _render_evaluation_lab_page()
    else:
        _render_system_dashboard_page(config)


if __name__ == "__main__":
    main()
