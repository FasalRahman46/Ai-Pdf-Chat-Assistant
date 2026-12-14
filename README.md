# AI PDF Chat Assistant — RAG v2.0

**Fasal Rahman P | AI engineering portfolio**  
Python · TF-IDF · NumPy · Gemini API · pypdf · Tesseract OCR · Pydantic · Streamlit

A local-first document question-answering assistant upgraded from the original PDF chat project. Index multiple PDFs, retrieve relevant passages, inspect page-level source citations, and create an extractive summary. The original three-page fictional HR policy PDF is included unchanged.

[![PDF RAG checks](https://github.com/FasalRahman46/Ai-Pdf-Chat-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/FasalRahman46/Ai-Pdf-Chat-Assistant/actions/workflows/tests.yml)

## How it works

```text
PDF upload → size/page limits → page text extraction (pypdf)
                             ↳ optional scanned-page OCR (PDFium + Tesseract)
           → overlapping chunks + SHA-256 document identity
           → offline TF-IDF or consented Gemini embeddings
Question   → cosine similarity retrieval → top-k source excerpts
           → offline sentence selection or Gemini evidence selection
           → validate exact evidence and attach real filename/page → chat
```

Offline retrieval uses lexical TF-IDF, not a local generative LLM or semantic embedding model. Optional Gemini mode uses remote semantic embeddings and a model to select exact quotations. It deliberately does not display unrestricted model-generated claims. The original project's automatic conversational follow-up history is removed; ask self-contained questions. Every displayed citation comes from indexed chunk metadata, not from the model. The short file hash distinguishes documents sharing a filename.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe cli.py --demo --question "How many days of annual leave do employees receive?"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.maxUploadSize 10
```

Open http://127.0.0.1:8501. Leave the **offline** mode selected, include the fictional HR policy, click **Build new index**, and ask a self-contained question. For macOS/Linux, use `.venv/bin/python` instead of the Windows executable. Python 3.12 is used in CI. Offline text-PDF indexing and retrieval need no API key, and make no network requests after installation.

Example question: **How many days of annual leave do employees receive?** The original fictional sample includes: “Full-time employees receive 30 calendar days of paid annual leave per year after completing one year of service.” The answer includes page 2 and the document identifier. This sample is not an actual employer policy or legal advice.

## OCR (optional)

Install the Tesseract executable and English language data using https://tesseract-ocr.github.io/tessdoc/Installation.html. Add it to PATH, or configure `TESSERACT_CMD` in a private `.env` (see `.env.example`). Enable OCR in the sidebar or pass `--ocr` in the CLI. The loader invokes OCR only for pages with fewer than 20 extracted characters; mixed text/image pages may need separate handling. OCR-derived citations are marked for human verification. Do not interpret OCR as guaranteed transcription accuracy.

```powershell
.\.venv\Scripts\python.exe cli.py --ocr scanned_document.pdf --question "What is the refund policy?"
.\.venv\Scripts\python.exe cli.py --demo --summary
.\.venv\Scripts\python.exe cli.py sample_docs/sample_hr_policy.pdf
```

## Optional Gemini mode

Obtain your own key from https://aistudio.google.com/apikey. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, `GEMINI_MODEL` and `GEMINI_EMBED_MODEL` to supported models available on your account. Never commit the key. Select **gemini**, explicitly consent to sending document text and questions, and build a new index. Or use:

```powershell
.\.venv\Scripts\python.exe cli.py --demo --mode gemini --allow-ai-transfer --question "What is the probation period?"
```

Gemini receives document text chunks for embeddings and selected excerpts/questions for generation; it does not receive the original PDF binary. The application uses HTTPS with a fixed provider endpoint, request timeouts, no redirects, a key header, bounded inputs and generic error messages. It rejects obvious suspicious instruction patterns before sending document text. The model returns structured evidence IDs and quotations, checked against the retrieved passages by Pydantic and exact-substring validation. Unknown IDs, invented text, or malformed output are rejected. This is defense in depth, not complete prompt-injection detection or a guarantee of relevance. Live Gemini API operation is not verified; mocked integration tests cover the request/response flow. No private documents should be sent without authorization.

## Automated testing and evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe evaluate.py
```

Verified locally: **33 automated tests passed**, including real OCR of a synthetic image-only PDF, PDF restrictions, document deduplication, invalid embedding checks, retrieval, mocked Gemini calls, consent, and citation rejection. **6/6 retrieval smoke-evaluation cases passed** (five expected passages plus one unsupported question) on the supplied fictional HR PDF. See `outputs/evaluation.json` for exact queries and source excerpts. This tiny dataset does not establish general retrieval accuracy or an absence of hallucinations. The GitHub Actions workflow installs Tesseract, runs the test suite and evaluation, and executes an offline CLI demonstration. On December 14, 2026, [GitHub Actions](https://github.com/FasalRahman46/Ai-Pdf-Chat-Assistant/actions/runs/49256516791) independently passed all 33 tests, all six smoke-evaluation cases and the offline CLI demonstration.

## Project structure

- `app.py`: Streamlit interface; session-specific index, consent and plain-text source viewer
- `cli.py`: interactive or single-question terminal client
- `src/pdf_loader.py`: bounded page extraction, OCR and chunking
- `src/vector_store.py`: in-memory TF-IDF and dense-vector cosine retrieval
- `src/rag.py`: retrieval, evidence selection and source validation
- `sample_docs/sample_hr_policy.pdf`: original fictional test document
- `tests/test_rag.py`: automated tests
- `evaluate.py`, `outputs/evaluation.json`: repeatable retrieval evaluation and results
- `.github/workflows/tests.yml`: read-only CI workflow

## Security and limitations

- No Pickle loading, persisted vector database or executable index format. Duplicate PDFs are identified by SHA-256 content hash, not by filename. Indexes and chat messages are held in session memory; reset clears the application's references but is not guaranteed memory erasure.
- Limits: up to 10 unique PDFs/session, 10 MB and 30 pages per PDF, 12 OCR pages per PDF, 150,000 extracted characters per document, 800 indexed chunks, 1,000-character question, and 1–8 retrieved chunks. Encrypted PDFs are rejected.
- Resource bounds and timeouts reduce ordinary abuse but cannot fully sandbox malformed PDFs or guarantee protection from decompression bombs, parser vulnerabilities or excessive execution time. Only process trusted/authorized PDFs in a local environment. No malware scanning, tenant isolation, role-based access, data retention guarantees or production authentication are provided.
- Keyword matching can miss paraphrases and retrieve irrelevant passages; Gemini similarity is a heuristic, not confidence. Exact citations verify quotation provenance, not whether a quotation answers the question. Extractive summaries are representative excerpts, not exhaustive summaries. Verify source and OCR yourself.
- The Streamlit source has been syntax-checked; interactive browser rendering has not been tested in the upgrade environment. No live provider call or public deployment has been performed.
- `.env`, local documents, caches and index files are excluded from the publication-ready archive. Only the supplied fictional PDF and evaluation outputs are included.
