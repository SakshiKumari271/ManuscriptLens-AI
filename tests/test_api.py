"""Integration tests for the FastAPI backend (reusing existing src/ modules)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import main as backend_main
from src.image_processor import create_synthetic_demo_image


class _OfflineEmbedder:
    """Deterministic offline embedder so FAISS RAG endpoints can be tested without Hugging Face downloads."""

    def __init__(self) -> None:
        self.vocab = [
            "विद्या",
            "अभ्यास",
            "तुलसी",
            "हल्दी",
            "अदरक",
            "नमी",
            "कीटों",
            "पांडुलिपि",
            "संरक्षण",
            "क्वांटम",
        ]

    def encode(self, texts):
        rows = []
        for text in texts:
            vec = np.zeros(len(self.vocab) + 1, dtype=np.float32)
            for idx, tok in enumerate(self.vocab):
                if tok in text:
                    vec[idx] = float(text.count(tok))
            vec[-1] = 1e-3
            rows.append(vec)
        return np.vstack(rows)


@pytest.fixture()
def client():
    return TestClient(backend_main.app)


def test_health_and_status(client):
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    s = client.get("/api/status", headers={"X-Session-Id": "test-status"})
    assert s.status_code == 200
    body = s.json()
    assert "ocr" in body and "embeddings" in body and "faiss" in body and "groq" in body
    assert body["counts"]["indexed_documents"] == 0


def test_samples_and_demo_image(client):
    samples = client.get("/api/samples")
    assert samples.status_code == 200
    data = samples.json()
    assert len(data["manuscripts"]) >= 2
    assert len(data["questions"]) >= 3

    demo = client.get("/api/demo-image")
    assert demo.status_code == 200
    assert demo.json()["data_url"].startswith("data:image/png;base64,")


def test_cv_process_endpoint(client):
    img = create_synthetic_demo_image((320, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/api/cv/process",
        headers={"X-Session-Id": "test-cv"},
        files={"file": ("demo.png", buf, "image/png")},
        data={
            "denoise_method": "Bilateral",
            "denoise_strength": "5",
            "apply_clahe": "true",
            "apply_threshold": "true",
            "threshold_method": "Gaussian",
            "include_stages": "true",
            "include_comparison": "true",
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["original"].startswith("data:image/png;base64,")
    assert payload["final_output"].startswith("data:image/png;base64,")
    assert "stages" in payload and set(payload["stages"].keys()) == {
        "grayscale",
        "denoised",
        "enhanced",
        "thresholded",
    }
    assert len(payload["comparisons"]) == 3


def test_cv_rejects_bad_extension(client):
    res = client.post(
        "/api/cv/process",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert res.status_code == 400


def test_kb_rag_ask_summarize_term_flow(client, monkeypatch):
    pytest.importorskip("faiss")
    sid = "test-rag-flow"
    headers = {"X-Session-Id": sid}

    monkeypatch.setattr(
        backend_main,
        "_get_embedder",
        lambda model_name, use_gpu: _OfflineEmbedder(),
    )

    txt_content = "सच्ची विद्या अभ्यास से प्राप्त होती है। तुलसी और हल्दी उपयोगी पौधे हैं।"
    up = client.post(
        "/api/kb/upload",
        headers=headers,
        files={"file": ("folio_one.txt", io.BytesIO(txt_content.encode("utf-8")), "text/plain")},
    )
    assert up.status_code == 200
    assert up.json()["added"] is True

    idx = client.post(
        "/api/rag/index",
        headers=headers,
        json={"chunk_size": 300, "chunk_overlap": 40},
    )
    assert idx.status_code == 200
    assert idx.json()["chunk_count"] >= 1
    assert idx.json()["document_count"] == 1

    ask = client.post(
        "/api/rag/ask",
        headers=headers,
        json={
            "question": "तुलसी और हल्दी",
            "language": "English",
            "top_k": 2,
            "min_score": 0.2,
        },
    )
    assert ask.status_code == 200
    ask_body = ask.json()
    assert len(ask_body["sources"]) >= 1
    assert ask_body["sources"][0]["document_name"] == "folio_one.txt"
    assert ask_body["sources"][0]["page_number"] == 1

    # Unrelated question refused by threshold guard
    refuse = client.post(
        "/api/rag/ask",
        headers=headers,
        json={
            "question": "क्वांटम",
            "language": "English",
            "top_k": 2,
            "min_score": 0.5,
        },
    )
    assert refuse.status_code == 200
    assert refuse.json()["sources"] == []
    assert refuse.json()["fallback_reason"] == "no_relevant_context"

    summ = client.post(
        "/api/rag/summarize",
        headers=headers,
        json={"language": "English", "detail_level": "Concise"},
    )
    assert summ.status_code == 200
    assert len(summ.json()["sources"]) >= 1

    term = client.post(
        "/api/rag/term-search",
        headers=headers,
        json={"term": "तुलसी", "language": "Hindi"},
    )
    assert term.status_code == 200
    assert len(term.json()["sources"]) >= 1

    # Cleanup
    deleted = client.delete("/api/kb/documents/folio_one.txt", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json()["removed"] is True


def test_eval_compare_endpoint(client):
    res = client.post(
        "/api/eval/compare",
        json={
            "reference_text": "सच्ची विद्या अभ्यास से मिलती है।",
            "hypothesis_text": "सच्ची विध्या अभ्यास से मिलती है।",
            "normalize_unicode": True,
            "collapse_whitespace": True,
            "ignore_punctuation": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["char_distance"] == 1
    assert body["word_distance"] == 1
    assert body["cer"] > 0
    assert body["wer"] > 0
    assert len(body["alignment"]) > 0
