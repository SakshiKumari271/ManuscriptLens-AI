# ManuscriptLens AI

An intelligent manuscript research and document intelligence platform combining **OpenCV Computer Vision**, **EasyOCR (Hindi / Devanagari)**, **multi-document RAG (LangChain + Sentence Transformers + FAISS)**, **optional Groq LLM Q&A**, an **OCR Evaluation Lab (CER / WER)**, and a live **System Dashboard**.

---

## Architecture (Vercel Frontend + Python ML Backend)

Why Vercel previously threw `PYTHON_ENTRYPOINT_NOT_FOUND`: Vercel's Python runtime expects an ASGI/WSGI `app` symbol in `app.py`, whereas the original `app.py` is a **Streamlit script** (which requires a persistent WebSocket server). In addition, `torch`, `easyocr`, `sentence-transformers`, `faiss-cpu`, and pretrained model weights exceed Vercel's serverless function size limits.

The repository now supports **both** deployment modes while reusing the exact same `src/` ML modules:

1. **Production Web App (Vercel + FastAPI)**
   - **`frontend/` (Next.js 15 + TypeScript + Tailwind CSS)** — deployed on **Vercel** via root [vercel.json](vercel.json). Implements all 5 views with the light enterprise design (`#F7F8FA` / `#FFFFFF` / `#172B4D` / `#B58A52`).
   - **`backend/main.py` (FastAPI + Uvicorn)** — wraps the existing `src/` modules directly (`Dockerfile` + `render.yaml` included) for hosting on **Render**, **Railway**, **Hugging Face Spaces**, or any Docker host.
   - Communicates via HTTPS REST API with CORS configured via `ALLOWED_ORIGINS` and `NEXT_PUBLIC_API_URL`.

2. **Local Streamlit App (Preserved Intact)**
   - **`app.py`** remains untouched and runnable locally with `streamlit run app.py`.

---

## Project Structure

```text
ManuscriptLens-AI/
├── vercel.json                  # Vercel Next.js build config (fixes PYTHON_ENTRYPOINT_NOT_FOUND)
├── Dockerfile                   # Production container for FastAPI ML backend
├── render.yaml                  # Ready-to-use Render deployment blueprint
├── .env.example                 # Environment template (no hardcoded secrets)
├── backend/
│   ├── __init__.py
│   ├── main.py                  # FastAPI server reusing src/* directly
│   └── requirements.txt         # Backend Python dependencies
├── frontend/                    # Next.js 15 App Router frontend (Vercel)
│   ├── package.json
│   ├── next.config.mjs
│   ├── tailwind.config.ts
│   ├── .env.example
│   └── src/
│       ├── app/
│       ├── components/          # All 5 workspace views + sidebar
│       └── lib/                 # Typed API client & TypeScript types
├── src/                         # Shared core Python ML/CV/OCR/RAG/LLM/Eval modules
├── sample_data/                 # Synthetic Devanagari sample manuscript
├── tests/
│   ├── test_pipeline.py         # Core unit tests (16 tests)
│   └── test_api.py              # FastAPI endpoint integration tests (6 tests)
├── app.py                       # Original Streamlit dashboard (preserved)
└── requirements.txt             # Full local dependencies (including Streamlit)
```

---

## Local Development

### Option A — Full-Stack (Next.js + FastAPI)

**1. Start the FastAPI backend:**

```powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

**2. Configure and start the Next.js frontend:**

```powershell
cd frontend
Copy-Item .env.example .env.local   # NEXT_PUBLIC_API_URL=http://localhost:8000
npm install
npm run dev
```

Open `http://localhost:3000`.

### Option B — Local Streamlit Dashboard

```powershell
streamlit run app.py
```

---

## Cloud Deployment Guide

### 1. Deploy the FastAPI ML Backend on Render

> **Important:** Set Render **Root Directory** to blank (`.` — the repository root), **not** `backend`, because `backend/main.py` imports the shared `src/` package and `sample_data/` from the repository root.

**Recommended — Docker Runtime (`render.yaml` / `Dockerfile`):**

| Setting | Exact Value |
| --- | --- |
| **Runtime** | `Docker` |
| **Root Directory** | *(leave blank / `.`)* |
| **Dockerfile Path** | `./Dockerfile` |
| **Health Check Path** | `/api/health` |
| **Start Command** | *(handled by Dockerfile `CMD`: `uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}`)* |

**Alternative — Native Python Runtime:**

| Setting | Exact Value |
| --- | --- |
| **Runtime** | `Python 3` (set `PYTHON_VERSION=3.11.9`) |
| **Root Directory** | *(leave blank / `.`)* |
| **Build Command** | `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements.txt` |
| **Start Command** | `uvicorn backend.main:app --host 0.0.0.0 --port $PORT` |
| **Health Check Path** | `/api/health` |

**Environment Variables on Render:**

| Variable | Required | Value / Notes |
| --- | --- | --- |
| `ALLOWED_ORIGINS` | Recommended | Your exact Vercel URL (e.g. `https://your-app.vercel.app`, comma-separated if multiple; trailing slashes are stripped automatically; `*.vercel.app` previews are allowed via regex). |
| `GROQ_API_KEY` | Optional | Your Groq key from `console.groq.com/keys`. Without it, RAG retrieval still works in honest fallback mode. |
| `GROQ_MODEL` | Optional | Default: `llama-3.3-70b-versatile` |
| `EMBEDDING_MODEL` | Optional | Default: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `USE_GPU` | Optional | `false` on CPU instances |
| `PYTHON_VERSION` | Native Python only | `3.11.9` |

*(Render sets `PORT` automatically at runtime; `backend/main.py` and `Dockerfile` both honor `$PORT`.)*
Copy the deployed backend HTTPS URL (e.g., `https://manuscriptlens-api.onrender.com`).

### 2. Deploy the Next.js Frontend on Vercel

1. Import `https://github.com/SakshiKumari271/ManuscriptLens-AI` in Vercel.
2. Root `vercel.json` builds `frontend/` using Next.js static export (`output: "export"` → `frontend/out`) with `"framework": null`, so deploying from the repository root works out of the box without triggering `PYTHON_ENTRYPOINT_NOT_FOUND` or `NEXT_NO_VERSION`.
   *(Optional: if you set **Root Directory** = `frontend` in Vercel Project Settings, `frontend/vercel.json` handles the build identically.)*
3. Add Environment Variable in Vercel:
   - `NEXT_PUBLIC_API_URL` = `https://<your-backend-url>`
4. Deploy.

---

## Core Capabilities

1. **Document Workspace:** Multi-image JPG/JPEG/PNG upload, OpenCV preprocessing (grayscale, Gaussian/Bilateral/Median/NLMeans denoising, CLAHE, unsharp sharpening, adaptive thresholding, deskew), 3-way denoiser comparison, intermediate stages, metrics, and PNG download.
2. **OCR & Extraction:** EasyOCR (`hi` + optional `en`), bounding-box overlay, editable Devanagari text area, Copy / Download `.txt`, Add to Knowledge Base, and honest `N/A` confidence reporting in paragraph mode.
3. **Knowledge Assistant:** TXT/PDF/OCR/sample document ingestion preserving document name and page metadata, Devanagari-aware LangChain chunking, Sentence Transformers + FAISS vector indexing, grounded follow-up Q&A, summarization, and exact Sanskrit/Devanagari term search.
4. **OCR Evaluation Lab:** Exact Levenshtein CER, WER, character/word edit distance, operation breakdown bar chart, and color-coded word alignment diff.
5. **System Dashboard:** Live backend API health, EasyOCR / Embeddings / FAISS / Groq statuses, indexed documents, processed pages, and active config.

---

## Automated Tests

```powershell
python -m pytest -v -s
```

*(On Windows, `-s` avoids a stdout-capture handle conflict when loading FAISS's native DLL inside pytest.)*

Latest audit run (Python `3.11.9`, Windows):
- `tests/test_pipeline.py`: **16 passed, 0 failed** (CV, OCR paragraph-mode `None` confidence → `N/A`, PDF page metadata, FAISS RAG, term search ranking, CER/WER, Groq fallbacks).
- `tests/test_api.py`: FastAPI endpoint integration tests (health, status, samples, demo image, CV processing + comparisons, KB upload, FAISS index/ask/refusal/summarize/term-search, CER/WER evaluation).

---

## Limitations & Notes

- **Historical handwritten Sanskrit OCR is NOT claimed or benchmarked:** EasyOCR's pretrained `hi` model targets modern printed Devanagari. Validate scans against ground truth in **OCR Evaluation Lab**.
- **Paragraph-mode OCR confidence:** When EasyOCR omits confidence scores in paragraph mode, both the API and UI report `null` / `N/A` rather than fabricating `100%`.
- **Groq API fallback:** Without a valid `GROQ_API_KEY`, RAG retrieval and citations continue working in transparent fallback mode.
- **Session-scoped FAISS store:** In-memory per `X-Session-Id` on the FastAPI backend (TTL 6 hours); restarting the backend clears in-memory indexes.
- **First-run model downloads:** EasyOCR and Sentence Transformers download weights on first live use.
- **Image-only PDFs:** Scanned PDFs with no text layer require exporting pages as JPG/PNG for OCR.
