```text
███╗   ██╗ ██████╗ ████████╗ █████╗ ██████╗ ███████╗███╗   ██╗███████╗
████╗  ██║██╔═══██╗╚══██╔══╝██╔══██╗██╔══██╗██╔════╝████╗  ██║██╔════╝
██╔██╗ ██║██║   ██║   ██║   ███████║██████╔╝█████╗  ██╔██╗ ██║█████╗  
██║╚██╗██║██║   ██║   ██║   ██╔══██║██╔══██╗██╔══╝  ██║╚██╗██║██╔══╝  
██║ ╚████║╚██████╔╝   ██║   ██║  ██║██████╔╝███████╗██║ ╚████║███████╗
╚═╝  ╚═══╝ ╚═════╝    ╚═╝   ╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═══╝╚══════╝
                                                                     
══════════════════════════════════════════════════════════════════════
 Research Knowledge Base                    by  The Performer  ◆
══════════════════════════════════════════════════════════════════════
```

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-177%20passing-brightgreen.svg)]()
[![Coverage](https://img.shields.io/badge/coverage-89%25-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://notabene-by-theperformer.streamlit.app/)

**Smart academic research assistant — local-first by default, 100% open-source.**

[**English**] | [🇫🇷 Version Française](./README.fr.md)

> 🎯 **Live Demo Available**: Try NotaBene instantly without installing anything at [**notabene-by-theperformer.streamlit.app**](https://notabene-by-theperformer.streamlit.app/) — pre-indexed on foundational RAG & NLP papers, powered by Google Gemini 2.5 Flash.
> 
> *Note: On Streamlit Community Cloud (free tier), the app may take 1–2 minutes to wake up from cold start on the first visit.*

NotaBene turns your chaotic pile of research papers (PDFs) and web articles into a personal, searchable vector knowledge base. Ask questions with grounded source citations (RAG), generate structured academic summaries, and search by concept rather than just keywords — all running **100% locally and for free**, with an optional dual-backend to plug in your favorite cloud LLM when you need extra horsepower.

![NotaBene Web Interface Overview](img/Overview.png)

---

## 💡 The Story (Why I Built This)

While writing my master's research thesis on *concurrency bug analysis in distributed systems*, I ran into a classic academic nightmare: dozens of PDFs, preprints, and blog posts were piling up in my downloads folder. Remembering *which paper introduced which algorithm*, or *which benchmark revealed which limitation*, became completely unmanageable.

I didn't want to upload sensitive research drafts to paid proprietary cloud tools, so I built **NotaBene**: a lightweight, modular research assistant that runs locally on your machine, respects your privacy, and actually cites exact document passages instead of hallucinating answers.

---

## ✨ Features

- 📑 **Smart Ingestion**: Extracts text and metadata cleanly from PDFs (via PyMuPDF) and web articles (via Trafilatura).
- 🧩 **Context-Aware Chunking**: Hierarchical text splitting respecting paragraphs, sentences, and window boundaries.
- 🔍 **Semantic Search**: Search by meaning across your library using multilingual dense embeddings (`intfloat/multilingual-e5-base`), with source-type filtering.
- 🎯 **Structured Research Summaries**: Instant 4-quadrant academic breakdown: **Problem**, **Method**, **Key Result**, and **Limitations**.
- 💬 **Grounded Q&A (RAG)**: Answers questions strictly from your indexed documents, with explicit citations (`[Source 1]`, `[Source 2]`) that point to the exact PDF page (`p. 7`, or `pp. 7–8` when a passage spans a page break).
- ✅ **Verified Quotes**: Every sentence the model claims to quote is checked against the source text, without any model: ✓ verified, ≈ approximate, or ✗ not found (likely made up), and located on its exact page.
- ⚡ **Content-Hash Deduplication**: Automatic SHA-256 fingerprinting prevents re-indexing documents you've already processed.
- 🔄 **Dual-Engine LLM Support**: Runs 100% locally with [Ollama](https://ollama.com) (free & private), or connects to any OpenAI-compatible API (OpenAI, Gemini, Groq, Mistral, DeepSeek, OpenRouter).
- 🖥️ **Three Interfaces**: A blazing-fast rich terminal CLI (`notab`), a sleek, interactive web dashboard ([Streamlit](https://streamlit.io)), and a documented HTTP API ([FastAPI](https://fastapi.tiangolo.com)).

---

## 🏗️ Architecture

```text
┌─────────────┐     ┌──────────────┐     ┌──────────────────┐
│  Ingestion  │ --> │  Processing  │ --> │  Library (SQLite) │  source of truth:
│  PDF / Web  │     │ chunking,    │     │  documents, pages │  metadata + text
│             │     │ embeddings   │     └────────┬─────────┘
└─────────────┘     └──────────────┘              │ notab reindex
                                                  v
                                         ┌──────────────────┐
                                         │ Vector index      │  derived, rebuildable
                                         │ (ChromaDB)        │
                                         └────────┬─────────┘
                     ┌──────────────┐             │
                     │  Generation  │ <───────────┘
                     │ (Ollama or   │
                     │ external API)│
                     │ summary, RAG │
                     └──────────────┘
                              │
                    ┌─────────┴─────────┐
                    │                   │
             ┌─────────────┐     ┌─────────────┐
             │  CLI notab  │     │ Streamlit UI│
             └─────────────┘     └─────────────┘
```

Each module (`ingestion`, `processing`, `storage`, `generation`) is completely decoupled, heavily tested in isolation with mocks, and verified end-to-end through integration pipelines. The `services` layer composes them into business workflows: document ingestion (deduplication → extraction → chunking → embedding → storage) is written once in `notabene/services/ingestion.py` and reports progress through a callback, so it never prints anything itself. The CLI, the Web App and the demo-corpus script are thin presentation layers on top of it.

Storage is split between **what is precious** and **what can be recomputed**. The SQLite library (`notabene/library`) is the source of truth: each document's metadata and its extracted text, page by page, in a versioned schema. ChromaDB is only a vector index derived from it: `notab reindex` rebuilds it from the library without re-downloading or re-extracting anything, for instance after changing the chunk size. An import writes the index first and the library second, and removes the new chunks if the library write fails, so a document is never searchable without being recorded.

LLM replies are **structured and validated**, not parsed with regular expressions. Summaries and RAG answers are declared as Pydantic models (`SummaryPayload`, `RAGPayload`); `generation/structured.py` turns each into a portable JSON schema that the backend enforces when it can (Ollama's `format`, the OpenAI-compatible `response_format`), validates the reply, and on failure asks the model once more with the validation errors. A RAG answer lists, for each source it cites, the passages the model says it copied word for word.

Those quotes are then **checked, not trusted**. `processing/quote_matching.py` looks each one up in the chunk it is attributed to, after normalizing both texts the way PDF extraction requires (ligatures, accents stored as separate marks, words cut at line ends, case and punctuation). A quote is ✓ *verified* when its words appear consecutively in the source (each part, in order, for a quote shortened with “…”), ≈ *approximate* when at least 80 % of them do (trimmed or slightly reworded) and no negation or number differs, since “not significant” quoted as “significant” says the opposite. Otherwise it is ✗ *not found*, unless it appears word for word in another source of the answer: it is then flagged ⚠ as misattributed rather than made up. Both interfaces show the status. A verified quote is then located in the library's page texts, so a passage that straddles a page break is cited on its exact page. Each answer reports its share of verified quotes, a metric for the upcoming evaluation. On the demo corpus, 298 of 300 faithful quotes are verified, and 300 of 300 quotes taken from another document are rejected.

---

## 🛠️ Tech Stack

| Component | Tool / Library | Role |
|---|---|---|
| **PDF Extraction** | PyMuPDF (`fitz`) | High-speed text & metadata parsing |
| **Web Extraction** | Trafilatura | Boilerplate removal & main article extraction |
| **Chunking** | Custom implementation | Paragraph → sentence → sliding-window splitting |
| **Embeddings** | `sentence-transformers` (`multilingual-e5-base`) | Normalized dense semantic vectors (768d) |
| **Document Library** | SQLite (`sqlite3`, standard library) | Source of truth: metadata and page texts |
| **Vector Database** | ChromaDB | Rebuildable cosine-similarity index |
| **LLM Generation** | Ollama (local) or OpenAI-compatible API | Structured synthesis, grounded RAG |
| **Structured Output** | Pydantic v2 + JSON Schema | Validated LLM replies, one corrective retry |
| **Terminal CLI** | Typer + Rich | Colorized terminal UI with tables & panels |
| **Web Interface** | Streamlit | Responsive tabbed interface with Material symbols |
| **HTTP API** | FastAPI + Uvicorn | REST endpoints, OpenAPI docs at `/docs` |

---

## 🚀 Quickstart & Installation

### Prerequisites
- **Python ≥ 3.10**
- *(Optional for local LLM)* [Ollama](https://ollama.com) installed and running.

```bash
# 1. Clone the repository
git clone https://github.com/ThePerformer0/notabene.git
cd notabene

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate       # On Windows: venv\Scripts\activate

# 3. Install in editable mode with dev dependencies
pip install -e ".[dev]"
```

---

### Choosing your LLM Backend

#### Option A — 100% Local & Private (Ollama)
Install [Ollama](https://ollama.com), start the service, and pull your preferred model:
```bash
ollama serve
ollama pull llama3.1:8b        # Or llama3.2:3b for lower RAM
```

#### Option B — External API (Gemini, OpenAI, Groq, Mistral, OpenRouter)
No heavy local setup required. Grab an API key from your provider and set it as an environment variable:
```bash
export NOTABENE_API_KEY="your-api-key"   # Windows PowerShell: $env:NOTABENE_API_KEY="your-api-key"
```

> **💡 Tip for Gemini users**: Google AI Studio provides a free OpenAI-compatible endpoint! Set `base_url` to `https://generativelanguage.googleapis.com/v1beta/openai/` and model to `gemini-2.5-flash`.

---

## 💻 Usage — Terminal CLI (`notab`)

NotaBene provides a clean, Unix-friendly command-line interface with formatted Rich output:

```bash
# Index a PDF document
notab add pdf path/to/research_paper.pdf

# Index a web article
notab add web https://arxiv.org/html/2301.00001

# Semantic search across your entire library
notab search "concurrency bug detection static analysis" --top-k 5

# Structured academic summary (Problem / Method / Result / Limitations)
notab summarize path/to/research_paper.pdf

# Structured summary with an external API model
notab summarize path/to/paper.pdf --backend api --model gpt-4o-mini

# Grounded Q&A (RAG) with strict citations
notab ask "What are the key differences between dynamic and static analysis in this paper?"

# List all documents with their page and chunk counts
notab list

# Remove a document (the shortened id shown by `notab list` works)
notab remove <document_id>

# Rebuild the vector index from the library (no re-download, no re-extraction)
notab reindex
```

> **Upgrading from a version without the SQLite library?** Documents indexed before it remain searchable but are not listed or summarizable until you import them again (`notab add pdf <file>`); no command deletes them.

---

## 🌐 Usage — Interactive Web Dashboard

If you prefer a graphical interface, launch the Streamlit app:

```bash
streamlit run notabene/webapp/app.py
```

The web dashboard keeps the embedding model warm in memory for instantaneous multi-turn searches across 5 dedicated tabs:

### 1. Grounded Question-Answering (RAG)
Get syntheses that cite exact chunk references and paper titles:

![Question-Answering Generation](img/Question-Answering%20Generation.png)

### 2. Structured Academic Summary
Extract the 4 core pillars of any research paper in seconds:

![Structured Research Summary](img/Structured%20research%20summary.png)

---

## 🔌 Usage — HTTP API

The same services are exposed as a REST API, for a web front end or any other client:

```bash
notab serve            # http://127.0.0.1:8000, interactive documentation at /docs
```

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | State of the library, the vector index and the language model |
| `GET` | `/documents` | List the documents |
| `GET` | `/documents/{id}` | One document's metadata |
| `POST` | `/documents` | Upload a PDF (multipart field `file`): 201 when indexed, 200 when already there |
| `DELETE` | `/documents/{id}` | Remove a document and its chunks |
| `POST` | `/documents/{id}/summary` | Structured summary |
| `POST` | `/ask` | Grounded answer, its sources, and the check of every quote |

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Does sparse attention hurt accuracy?"}'
```

Every error has the same shape, `{"error": {"code": "...", "message": "..."}}`, with a stable `code` (`document_not_found`, `pdf_unreadable`, `llm_unavailable`...) and a generic message that never exposes server paths.

The server is configured through environment variables, never through requests, so no API key travels through a browser: `NOTABENE_LLM_BACKEND` (`ollama` or `api`), `NOTABENE_LLM_MODEL`, `NOTABENE_API_KEY`, `NOTABENE_API_BASE_URL`, `NOTABENE_OLLAMA_HOST`, `NOTABENE_LIBRARY_PATH`, `NOTABENE_CHROMA_DIR`, `NOTABENE_MAX_UPLOAD_MB` (50 by default).

A local API is reachable by every web page the user opens, and CORS alone does not stop a cross-site form POST or a DNS-rebinding attack. The server therefore only answers to the host names in `NOTABENE_ALLOWED_HOSTS` (the local machine by default), refuses state-changing requests sent by a page whose origin is not in `NOTABENE_CORS_ORIGINS`, and cuts off a request body as soon as it exceeds the upload limit, before it is written to disk.

---

## 🧪 Testing & Code Quality

NotaBene enforces strict software engineering standards:
- **100% hermetic unit tests**: Zero network calls, zero unmocked LLM requests, and zero real disk writes during testing.
- **Strong typing**: Full type annotations and `frozen=True` domain dataclasses.
- **Typed exception hierarchy**: No bare `except Exception` blocks, except the HTTP API's last-resort handler, which turns a bug into a clean 500 response.

Run the test suite with coverage:
```bash
pytest --cov=notabene -v
```

```text
============================= 170 passed, 2 skipped in 99s =============================
TOTAL COVERAGE: 89%
```

---

## 📌 Known Limitations

- **Scanned PDFs**: Requires a selectable text layer (OCR pipeline is planned for a future release).
- **Context Size for Summaries**: `notab summarize` sends the full extracted text in a single prompt; papers exceeding the model's context window should be chunk-summarized.
- **Single-User Local Design**: Built for personal academic workflows; not intended for multi-tenant multi-user deployments without an auth layer.

---

## 🗺️ Roadmap

- [ ] **Token-Aware Chunking**: Tokenizer-aligned boundary splitting.
- [ ] **Hybrid Search**: BM25 keyword matching fused with dense vector cosine similarity.
- [ ] **OCR Engine**: Tesseract integration for scanned historical documents.
- [ ] **Synthesis Draft Generator**: State-of-the-art draft synthesis across user-selected document subsets.

---

## 📄 License

Distributed under the [MIT License](./LICENSE). Feel free to use, modify, and build upon it!