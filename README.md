# ManuscriptLens AI

An intelligent manuscript research and document intelligence platform combining **OpenCV Computer Vision**, **EasyOCR (Hindi / Devanagari)**, **multi-document RAG (LangChain + Sentence Transformers + FAISS)**, **optional Groq LLM Q&A**, an **OCR Evaluation Lab (CER / WER)**, and a live **System Dashboard** in a clean, light-mode enterprise **Streamlit** interface.

---

## Core Capabilities

1. **Document Workspace (Multi-Image Upload & OpenCV Preprocessing)**
   - Upload single or multiple `JPG`, `JPEG`, or `PNG` manuscript scans (or load a synthetic demo scan).
   - Grayscale conversion, Gaussian/Bilateral/Median/Non-Local Means denoising, CLAHE contrast enhancement, unsharp mask sharpening, adaptive thresholding (*Gaussian / Mean*), and auto-deskewing.
   - Side-by-side Original vs. Processed comparison, denoiser method comparison (*Gaussian vs. Bilateral vs. CLAHE-only*), intermediate stage inspection, apply-to-all pages option, and PNG download.

2. **OCR & Extraction (EasyOCR — Devanagari / Hindi)**
   - Modular lazy-loading EasyOCR engine with Hindi (`hi`) and optional English (`en`) support, plus batch extraction across multiple uploaded pages.
   - Detected text region bounding-box visualization (`navy`: confidence ≥ 0.50, `red`: confidence < 0.50) and detection table.
   - Editable Devanagari text area for manual correction, one-click clipboard copy, `.txt` download, and direct export into the Knowledge Base.
   - Real OCR confidence statistics are displayed **only** when EasyOCR actually produces detections.

3. **Knowledge Assistant (Multi-Document RAG + Research Chat)**
   - Supports **extracted OCR text**, **TXT upload**, **PDF upload** (page-by-page extraction with `pdfplumber` / `PyPDF2`), and built-in Devanagari sample texts.
   - Pipeline: Document Loading → Unicode NFC Cleaning → LangChain `RecursiveCharacterTextSplitter` (Devanagari-aware separators `॥`, `।`) → Sentence Transformers Embeddings → FAISS (`IndexFlatIP` cosine similarity) → Grounded Retrieval.
   - Preserves **document name**, **page number**, and **source type** metadata on every indexed passage and citation.
   - Conversational follow-up Q&A, passage summarization, **English / Hindi / Bilingual** explanations, and exact **Sanskrit / Devanagari term search**.
   - Strict grounding guardrails: refuses to fabricate information when source passages do not support an answer.
   - Graceful fallback mode when `GROQ_API_KEY` is not set (retrieval and source attribution continue working).

4. **OCR Evaluation Lab**
   - Compare manually verified ground-truth text against OCR output.
   - Computes exact **Character Error Rate (CER)**, **Word Error Rate (WER)**, **character edit distance**, **word edit distance**, and exact match status.
   - Displays a word-level operation chart (*Correct, Substitutions, Insertions, Deletions*) and color-coded alignment diff.

5. **System Dashboard**
   - Live status of EasyOCR, embedding model, FAISS index, Groq LLM connection, number of indexed documents, and number of processed pages.
   - Active configuration summary, indexed document inventory table, and exact setup commands for any missing dependencies.

---

## Project Structure

```text
ManuscriptLens-AI/
├── .env.example                 # Optional Groq & model environment template
├── .gitignore
├── .streamlit/
│   └── config.toml              # Light enterprise theme configuration
├── app.py                       # 5-page Streamlit dashboard
├── requirements.txt
├── README.md
├── sample_data/
│   └── sample_manuscript.txt    # Built-in Devanagari/Hindi sample text
├── src/
│   ├── __init__.py
│   ├── config.py                # Env-driven settings (no hardcoded keys)
│   ├── document_loader.py       # TXT/PDF loaders, page metadata, Unicode cleaning
│   ├── evaluation.py            # Exact Levenshtein CER, WER & word alignment
│   ├── image_processor.py       # OpenCV preprocessing & synthetic demo generator
│   ├── llm_service.py           # Groq client, follow-ups, term explanations, fallbacks
│   ├── ocr_engine.py            # EasyOCR Hindi wrapper & bbox rendering
│   ├── rag_pipeline.py          # Multi-doc metadata-aware LangChain + FAISS RAG
│   ├── sample_texts.py          # Sample manuscripts & suggested test queries
│   └── ui_styles.py             # Light enterprise CSS (#F7F8FA / #FFFFFF / #172B4D)
└── tests/
    └── test_pipeline.py         # Automated tests for all backend modules
```

---

## Setup & Installation

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install PyTorch (CPU) and Project Dependencies

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

*(For NVIDIA GPU acceleration, install the matching CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) and set `USE_GPU=true` in `.env`.)*

### 3. Configure Groq API (Optional)

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your key from [console.groq.com/keys](https://console.groq.com/keys):

```env
GROQ_API_KEY=your_actual_key_here
GROQ_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
USE_GPU=false
```

Never commit `.env` (already excluded by `.gitignore`).

### 4. Run the Application

```powershell
streamlit run app.py
```

### 5. Run Automated Tests

```powershell
pytest -v -s
```

*(On Windows, `-s` avoids a stdout-capture handle conflict when loading FAISS's native DLL inside pytest.)*

---

## Limitations & Evaluation Notes

- **Historical handwritten Sanskrit OCR is NOT claimed:** EasyOCR's pretrained `hi` model targets **modern printed Devanagari**. Always benchmark against manually verified transcriptions in the **OCR Evaluation Lab** before trusting extracted text on degraded or handwritten folios.
- **First-run weight downloads:** EasyOCR and Sentence Transformers require internet access the first time they download pretrained weights.
- **Session-scoped vector store:** FAISS indexes reside in Streamlit session memory; rebuild the index after adding or editing documents.
- **Image-only PDFs:** Scanned PDFs with no embedded text layer cannot be extracted directly via `pdfplumber`/`PyPDF2`; export pages as JPG/PNG and process them through **Document Workspace** → **OCR & Extraction**.
