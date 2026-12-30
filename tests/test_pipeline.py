"""Comprehensive unit tests for ManuscriptLens AI.

Covers CV preprocessing, OCR guards, TXT/PDF document loading, multi-document
metadata-preserving FAISS RAG, term search, CER/WER evaluation math, and LLM
fallback/follow-up behavior.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.config import AppConfig
from src.document_loader import (
    clean_manuscript_text,
    document_from_text,
    load_pdf_document,
    load_txt_document,
)
from src.evaluation import evaluate_ocr_output, levenshtein_distance
from src.image_processor import (
    ProcessingParams,
    create_synthetic_demo_image,
    ensure_odd,
    preprocess_manuscript,
)
from src.llm_service import ManuscriptLLMService, check_groq_status
from src.ocr_engine import OCRBlock, OCREngine, draw_ocr_boxes, get_ocr_status
from src.rag_pipeline import (
    ManuscriptRAGPipeline,
    RetrievedChunk,
    format_context_block,
    split_manuscript_text,
)
from src.sample_texts import load_sample_manuscripts


def _deterministic_embedder(texts):
    """Lightweight offline bag-of-terms embedder for verifying FAISS indexing & retrieval."""
    vocab = [
        "विद्या",
        "अभ्यास",
        "तुलसी",
        "हल्दी",
        "अदरक",
        "नमी",
        "कीटों",
        "पांडुलिपि",
        "प्रातःकाल",
        "अध्ययन",
        "संरक्षण",
        "क्वांटम",
        "आयुर्वेद",
    ]
    rows = []
    for text in texts:
        vec = np.zeros(len(vocab) + 1, dtype=np.float32)
        for idx, token in enumerate(vocab):
            if token in text:
                vec[idx] = float(text.count(token))
        vec[-1] = 1e-3
        rows.append(vec)
    return np.vstack(rows)


def test_ensure_odd():
    assert ensure_odd(4) == 5
    assert ensure_odd(5) == 5
    assert ensure_odd(1, minimum=3) == 3


def test_preprocess_manuscript_pipeline():
    img = create_synthetic_demo_image((320, 200))
    for method in ("Gaussian", "Bilateral"):
        params = ProcessingParams(
            denoise_method=method,  # type: ignore[arg-type]
            denoise_strength=5,
            apply_clahe=True,
            apply_sharpen=True,
            apply_threshold=True,
            threshold_method="Gaussian",
            threshold_block_size=15,
            threshold_c=8,
            deskew=True,
        )
        result = preprocess_manuscript(img, params)
        assert result.original_rgb.shape == (200, 320, 3)
        assert result.grayscale.shape == (200, 320)
        assert result.final_output.shape == (200, 320)
        assert set(np.unique(result.thresholded)).issubset({0, 255})


def test_preprocess_rejects_tiny_image():
    tiny = Image.new("RGB", (4, 4), color=(255, 255, 255))
    with pytest.raises(ValueError):
        preprocess_manuscript(tiny)


def test_ocr_empty_image_guard_and_status():
    engine = OCREngine(languages=("hi",), use_gpu=False)
    res = engine.extract_text(np.array([], dtype=np.uint8))
    assert not res.success
    assert "No valid image" in res.error_message
    ok, msg = get_ocr_status()
    assert isinstance(ok, bool) and isinstance(msg, str)


def test_draw_ocr_boxes():
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    blocks = [
        OCRBlock(text="नमस्ते", confidence=0.85, bbox=[[10, 10], [80, 10], [80, 40], [10, 40]]),
        OCRBlock(text="अस्पष्ट", confidence=0.30, bbox=[[10, 50], [80, 50], [80, 80], [10, 80]]),
        OCRBlock(text="अनुच्छेद", confidence=None, bbox=[[10, 82], [80, 82], [80, 96], [10, 96]]),
    ]
    annotated = draw_ocr_boxes(img, blocks)
    assert annotated.shape == img.shape
    assert annotated.sum() > 0


def test_ocr_paragraph_mode_never_fabricates_confidence():
    class _FakeParagraphReader:
        def readtext(self, image, detail=1, paragraph=False):
            assert paragraph is True
            return [
                ([[5, 5], [90, 5], [90, 30], [5, 30]], "पहला अनुच्छेद"),
                ([[5, 40], [90, 40], [90, 70], [5, 70]], "दूसरा अनुच्छेद"),
            ]

    engine = OCREngine(languages=("hi",), use_gpu=False)
    engine._reader = _FakeParagraphReader()
    dummy_img = np.full((80, 100), 255, dtype=np.uint8)

    result = engine.extract_text(dummy_img, min_confidence=0.5, paragraph=True)
    assert result.success is True
    assert len(result.blocks) == 2
    assert all(b.confidence is None for b in result.blocks)
    assert result.mean_confidence is None
    assert "पहला अनुच्छेद" in result.text


def test_ocr_standard_mode_confidence_filtering_and_error_handling():
    class _FakeStandardReader:
        def readtext(self, image, detail=1, paragraph=False):
            return [
                ([[0, 0], [50, 0], [50, 20], [0, 20]], "उच्च", 0.8),
                ([[0, 25], [50, 25], [50, 45], [0, 45]], "निम्न", 0.1),
                ([[0, 50], [50, 50], [50, 70], [0, 70]], "मध्यम", 0.6),
            ]

    engine = OCREngine(languages=("hi",), use_gpu=False)
    engine._reader = _FakeStandardReader()
    dummy_img = np.full((80, 100), 255, dtype=np.uint8)

    result = engine.extract_text(dummy_img, min_confidence=0.5, paragraph=False)
    assert result.success is True
    assert [b.text for b in result.blocks] == ["उच्च", "मध्यम"]
    assert result.mean_confidence == pytest.approx(0.7, abs=1e-3)

    class _FailingReader:
        def readtext(self, image, detail=1, paragraph=False):
            raise RuntimeError("simulated reader failure")

    engine._reader = _FailingReader()
    err_res = engine.extract_text(dummy_img)
    assert err_res.success is False
    assert "simulated reader failure" in err_res.error_message


def test_pdf_loader_preserves_page_metadata_in_rag():
    fpdf = pytest.importorskip("fpdf")
    pytest.importorskip("faiss")

    pdf = fpdf.FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Ayurveda discusses tulsi on page one.", ln=1)
    pdf.add_page()
    pdf.cell(200, 10, txt="Conservation advice appears on page two.", ln=1)
    raw = pdf.output(dest="S").encode("latin-1")

    doc = load_pdf_document("archive_test.pdf", raw)
    assert doc.page_count == 2
    assert doc.pages[0].page_number == 1
    assert doc.pages[1].page_number == 2

    def _ascii_embed(texts):
        vocab = ["ayurveda", "tulsi", "conservation", "advice"]
        rows = []
        for t in texts:
            low = t.lower()
            v = np.array([float(low.count(w)) for w in vocab] + [1e-3], dtype=np.float32)
            rows.append(v)
        return np.vstack(rows)

    rag = ManuscriptRAGPipeline(chunk_size=300, chunk_overlap=40, embed_fn=_ascii_embed)
    rag.build_index_from_documents([doc])
    hits = rag.retrieve("conservation advice", top_k=1, min_score=0.2)
    assert len(hits) == 1
    assert hits[0].document_name == "archive_test.pdf"
    assert hits[0].page_number == 2
    assert hits[0].source_type == "pdf"


def test_search_terms_sorts_before_truncating():
    pytest.importorskip("faiss")
    docs = [
        document_from_text("d1.txt", "तुलसी एक पौधा है।", page_number=1),
        document_from_text("d2.txt", "अन्य पाठ।", page_number=1),
        document_from_text("d3.txt", "तुलसी तुलसी तुलसी मुख्य उल्लेख।", page_number=1),
    ]
    rag = ManuscriptRAGPipeline(chunk_size=300, chunk_overlap=0, embed_fn=_deterministic_embedder)
    rag.build_index_from_documents(docs)
    top = rag.search_terms("तुलसी", max_hits=1)
    assert len(top) == 1
    assert top[0].document_name == "d3.txt"
    assert top[0].score == 3.0


def test_document_cleaning_and_txt_loader():
    raw = "  नमस्ते   दुनिया \r\n\r\n\r\n\r\n पांडुलिपि\tलेखन।  "
    cleaned = clean_manuscript_text(raw)
    assert "\r" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "नमस्ते दुनिया" in cleaned

    doc = load_txt_document("notes.txt", raw.encode("utf-8"))
    assert doc.document_name == "notes.txt"
    assert doc.source_type == "txt"
    assert doc.page_count == 1
    assert "पांडुलिपि" in doc.full_text


def test_sample_manuscripts_loaded():
    catalog = load_sample_manuscripts()
    assert len(catalog) >= 2
    primary = next(iter(catalog.values()))
    assert "पांडुलिपि" in primary


def test_split_manuscript_text_devanagari():
    sample = next(iter(load_sample_manuscripts().values()))
    chunks = split_manuscript_text(sample, chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 3
    assert all(len(c) > 0 for c in chunks)


def test_multidoc_rag_metadata_and_term_search():
    pytest.importorskip("faiss")
    sample = next(iter(load_sample_manuscripts().values()))
    doc1 = document_from_text("folio_alpha.txt", sample, source_type="ocr", page_number=2)
    doc2 = document_from_text(
        "notes_beta.pdf",
        "आयुर्वेद में तुलसी और अदरक का उल्लेख प्राचीन ग्रंथों में मिलता है।",
        source_type="pdf",
        page_number=5,
    )

    rag = ManuscriptRAGPipeline(
        chunk_size=320,
        chunk_overlap=50,
        embed_fn=_deterministic_embedder,
    )
    count = rag.build_index_from_documents([doc1, doc2])
    assert count >= 4

    inv = rag.get_indexed_documents()
    names = {d["document_name"] for d in inv}
    assert names == {"folio_alpha.txt", "notes_beta.pdf"}

    hits = rag.retrieve("आयुर्वेद तुलसी", top_k=2, min_score=0.2)
    assert len(hits) >= 1
    assert hits[0].document_name == "notes_beta.pdf"
    assert hits[0].page_number == 5

    filtered = rag.retrieve("तुलसी", top_k=2, min_score=0.1, document_filter="folio_alpha.txt")
    assert all(c.document_name == "folio_alpha.txt" for c in filtered)

    term_hits = rag.search_terms("तुलसी")
    assert len(term_hits) >= 1

    ctx = format_context_block(hits)
    assert "Document: notes_beta.pdf" in ctx
    assert "Page: 5" in ctx


def test_rag_threshold_filters_unrelated_query():
    pytest.importorskip("faiss")
    sample = next(iter(load_sample_manuscripts().values()))
    rag = ManuscriptRAGPipeline(
        chunk_size=320,
        chunk_overlap=50,
        embed_fn=_deterministic_embedder,
    )
    rag.build_index(sample, document_name="sample.txt", page_number=1)
    assert rag.retrieve("क्वांटम", top_k=3, min_score=0.3) == []


def test_cer_wer_evaluation_metrics():
    assert levenshtein_distance("kitten", "sitting") == 3
    exact = evaluate_ocr_output("सच्ची विद्या अभ्यास से मिलती है।", "सच्ची विद्या अभ्यास से मिलती है।")
    assert exact.cer == 0.0
    assert exact.wer == 0.0
    assert exact.exact_match is True
    assert exact.char_distance == 0
    assert exact.word_distance == 0

    diff = evaluate_ocr_output(
        reference_text="the quick brown fox",
        hypothesis_text="the quik brown dog jumped",
    )
    assert diff.word_distance == 3  # 2 substitutions + 1 insertion
    assert diff.wer == pytest.approx(0.75)
    assert diff.substitutions == 2
    assert diff.insertions == 1
    assert diff.deletions == 0
    assert diff.correct_words == 2
    assert diff.char_distance > 0
    assert diff.cer > 0

    with pytest.raises(ValueError):
        evaluate_ocr_output("   ", "some ocr text")


def test_llm_fallback_and_term_explanation():
    cfg = AppConfig(
        groq_api_key="",
        groq_model="llama-3.3-70b-versatile",
        embedding_model="dummy",
        use_gpu=False,
        chunk_size=450,
        chunk_overlap=80,
        top_k_results=4,
        min_similarity_score=0.25,
    )
    ok, _ = check_groq_status(cfg)
    assert ok is False

    service = ManuscriptLLMService(cfg)
    sources = [
        RetrievedChunk(
            chunk_id=1,
            text="सच्ची विद्या अभ्यास से प्राप्त होती है।",
            score=0.81,
            document_name="folio.txt",
            page_number=1,
        )
    ]

    resp_en = service.answer_question("विद्या कैसे मिलती है?", sources, language="English")
    assert not resp_en.used_llm
    assert resp_en.fallback_reason == "missing_api_key"
    assert "folio.txt" in resp_en.content

    resp_hi = service.answer_question("विद्या कैसे मिलती है?", sources, language="Hindi")
    assert not resp_hi.used_llm
    assert "फ़ॉलबैक" in resp_hi.content

    resp_empty = service.answer_question("Quantum computers?", [], language="English")
    assert not resp_empty.used_llm
    assert resp_empty.fallback_reason == "no_relevant_context"

    term_resp = service.explain_term("विद्या", sources, language="English")
    assert not term_resp.used_llm
    assert term_resp.fallback_reason == "missing_api_key"

    missing_term = service.explain_term("अज्ञात", [], language="English")
    assert missing_term.fallback_reason == "term_not_found"
