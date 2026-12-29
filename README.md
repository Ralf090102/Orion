# Orion

A fully local RAG (Retrieval-Augmented Generation) assistant with a modern chat interface, voice synthesis, and real-time knowledge base monitoring. Built for privacy-first personal knowledge management.

![Status](https://img.shields.io/badge/status-active%20development-blue)
![Python](https://img.shields.io/badge/python-3.12+-green)
![License](https://img.shields.io/badge/license-MIT-orange)

<img width="1919" height="1028" alt="image" src="https://github.com/user-attachments/assets/4604a344-fabd-40e4-8376-9df9b4dc20fc" />

---

## What's new in 0.2.0

- **Your documents:** the settings have a list of them. Remove one, or add an edited file again and it replaces the old version. A document whose file is gone stays, marked "File not found".
- **Ingestion:** the report names each file that failed, and why. Tables in Word are read, and files in UTF-16 and older encodings. The app stays usable meanwhile.
- **Answers say what they rest on:** "Not from your documents" when nothing in them fits, and a search that failed is no longer shown as an empty one.
- **Chats** are kept until you delete them, and a deleted chat leaves nothing in the file. An answer always lands in the chat it was asked in, also when you are in another one by then.
- **Stop** ends the answer in Ollama too, and keeps what was written. Retry and Edit work on the last question.
- **Settings** are saved when you press Save, and are still there after a restart.
- **Ollama off, or the model missing:** the page says so, and the question stays in the box.
- **Start:** each model is loaded once, and after the first start Orion needs no internet.
- **Safety:** the backend listens on this PC only, and refuses changes that another website sends.

Documents that were added with an older version should be added again once: the text is now cut and cleaned more carefully.

---

## Architecture

Orion consists of four main components:

| Component | Description | Tech Stack |
|-----------|-------------|------------|
| **RAG Pipeline** | Document ingestion, chunking, embedding, hybrid search, and reranking | ChromaDB, sentence-transformers, rank-bm25 |
| **Backend** | REST API and WebSocket server for chat, RAG queries, and system management | FastAPI, Uvicorn |
| **Frontend** | Modern chat interface based on HuggingFace's Chat-UI | SvelteKit, TailwindCSS |
| **Desktop App** | Native system tray application with window management | Tauri (Rust) |

```
┌─────────────────────────────────────────────────────────────┐
│                      Orion Desktop                          │
│  ┌─────────────┐  ┌──────────────────────────────────────┐  │
│  │ System Tray │  │         Svelte Frontend              │  │
│  │   (Tauri)   │  │   Chat UI / Settings / Ingestion     │  │
│  └─────────────┘  └──────────────────────────────────────┘  │
│                              │                              │
│                    REST API / WebSocket                     │
│                              │                              │
│  ┌───────────────────────────┴───────────────────────────┐  │
│  │                  FastAPI Backend                      │  │
│  │    RAG Pipeline │ Watchdog │ TTS │ LLM (Ollama)       │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## Features

### Retrieval Pipeline
- **Hybrid Search**: Combines semantic vector search with BM25 keyword matching
- **Reciprocal Rank Fusion (RRF)**: Industry-standard fusion algorithm for optimal result merging
- **MMR Diversity**: Maximal Marginal Relevance prevents redundant results (off by default: it dropped right passages)
- **Cross-Encoder Reranking**: Two-stage retrieval with precision reranking
- **SQLite Embedding Cache**: Fast cached lookups with 10-100x improvement over file-based caching

### Document Processing
- **30+ File Formats**: PDF, DOCX, PPTX, XLSX, RTF, TXT, MD, JSON, CSV, YAML, XML, HTML, and source code files
- **Intelligent Chunking**: Recursive text splitting with configurable overlap
- **Automatic Deduplication**: Hash-based and similarity-based duplicate detection

### Real-Time Monitoring
- **File Watchdog**: Monitors knowledge base directories for changes
- **Incremental Ingestion**: Automatically processes new and modified files
- **Content Hash Tracking**: Skips re-ingestion when file content is unchanged
- **Debounced Events**: Consolidates rapid file system events

### Voice Synthesis
- **Piper TTS**: Fast, local neural text-to-speech with multiple voices
- **Qwen3-TTS**: Premium voice synthesis with voice design capabilities (requires GPU)
- **Streaming Audio**: Real-time audio generation during chat responses

### Chat Interface
- **Chat-UI Design**: Modern interface inspired by [HuggingFace Chat-UI](https://github.com/huggingface/chat-ui)
- **Conversation Modes**: Standard chat, RAG-enhanced, and conversation mode
- **Markdown Rendering**: Full markdown support with syntax highlighting
- **Source Citations**: Inline citations linking to source documents

### GPU Acceleration
- **CUDA Support**: 5-10x faster embeddings and reranking on NVIDIA GPUs
- **Automatic Fallback**: Seamlessly falls back to CPU when GPU unavailable
- **Configurable Batch Sizes**: Tune memory usage based on available VRAM

---

## Installation

### Prerequisites
- Python 3.12+
- [Ollama](https://ollama.ai) for local LLM inference
- Node.js 20+ (for frontend development)

### Quick Start

```bash
# Clone the repository
git clone https://github.com/Ralf090102/Orion.git
cd Orion

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Start the backend (FastAPI server)
python -m backend.app
```

The backend listens on `http://127.0.0.1:8000`, for this PC only, and refuses changes that another website sends. If another program has the port, it stops with a message and exit code 98.

### GPU Acceleration (Recommended)

```bash
# Install PyTorch with CUDA 12.8 support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install remaining dependencies
pip install -r requirements.txt

# Verify GPU detection
python check_gpu.py
```

### Frontend Development

```bash
cd frontend
npm install
npm run dev
```

### Desktop App (Tauri)

The desktop build wraps the SvelteKit frontend and the Python backend (auto-started as a sidecar process) in a native window with a system tray.

**Additional prerequisites (Windows):**
- [Rust](https://rustup.rs) (`winget install Rust.Rustup`)
- **Microsoft C++ Build Tools** — install via `winget install Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools"`, or through the Visual Studio Installer with the "Desktop development with C++" workload. Tauri's build needs the real MSVC `link.exe`; without this workload, Rust/Cargo either fails with `linker 'link.exe' not found`, or — if running from a Git Bash/MSYS shell — silently picks up MSYS's unrelated `link` (hard-link) utility instead and fails with a confusing `link: missing operand` error. Build from PowerShell/cmd, not Git Bash, to avoid the latter.

```bash
cd frontend
npx tauri dev    # dev mode, hot-reloads frontend + Rust
npx tauri build  # production installer
```

App launch itself should be fast (the backend just needs to bind its port) — it's the *first RAG query* that pays a one-time cost loading the embedding + reranker models, not app startup. (Prior to a 2026-09 fix, `backend/app.py` eagerly imported the entire ML stack — torch, sentence-transformers, chromadb — at module load, before the backend could even bind its port; that's what used to make launch itself slow. Those imports are now deferred to first actual use.)

**Building a distributable installer** (i.e. for a machine without this repo's `.venv`): `npx tauri build` needs a bundled, self-contained Python runtime — it doesn't ship one by default. Generate it once (or whenever `requirements.txt` changes) with:

```powershell
.\scripts\build_python_runtime.ps1
```

This downloads the official Python embeddable package into `python-runtime/` (gitignored — it's a build artifact, ~1.8GB with the CPU-only ML stack) and installs `requirements.txt` into it. `tauri.conf.json`'s `bundle.resources` then packages `python-runtime/`, `backend/`, and `src/` alongside the installer; at runtime, `backend.rs` prefers this bundled runtime and only falls back to a dev `.venv` (or system Python) when it isn't present.

**Verified end-to-end 2026-08-05**: `bundle.targets` is currently scoped to `"nsis"` (WiX/MSI has more historical friction with the large, deeply-nested file tree an ML stack produces — untested here, but a one-line config change to add back if wanted). A real release build (`npx tauri build`, no `--debug`/`--no-bundle`) produced `Orion_0.1.0_x64-setup.exe` (~626MB, compressed from the ~1.86GB bundled runtime) — roughly 7 minutes to compile the Rust release binary, then another ~15-20 minutes for NSIS to LZMA-compress the resource payload (single-threaded, genuinely slow on this much data but not stuck). Installed silently over a real pre-existing install, launched cleanly (backend healthy in ~5s), and a full RAG round-trip through the actual REST API returned a correctly grounded answer with real citations and sources — the same verification depth as dev mode, not just a smoke test. TTS, sessions, and the vector store all resolve correctly in the installed build (fixed 2026-08-04, re-confirmed 2026-08-05).

**Note (2026-09-01):** despite the ~5s figure above, backend startup on a real installed build was later found to take up to several minutes in practice, traced to `backend/app.py` eagerly importing the entire ML stack (torch, sentence-transformers, chromadb, PyMuPDF/langchain) at module load, before Uvicorn could even bind the port — likely compounded by Windows Defender scanning the ~20,000+ loose files those packages unpack to in the bundled `python-runtime`. Fixed by deferring those imports to the functions that actually use them (so the cost lands on first RAG query / first ingestion instead of app launch); the ~5s figure above predates that regression and hasn't been re-measured against the fix yet — needs a fresh install timing pass to replace this note with a real number.

---

## Configuration

The app is configured on its settings page. What is saved there is kept in `settings.json` in the app-data directory (`./data` in a checkout), and holds only what differs from the defaults in `src/utilities/config.py`. "Reset to Defaults" forgets it again, except for the language model, which has a page of its own.

Every value of the settings page and of the language model can also be set by an environment variable, which wins over a saved value and can't be changed on the page. The names are in `config.py`:

```bash
# Address of the backend, for tests. It has no login: another host opens it to the network.
# The pages look for it on port 8000, unless they are built with VITE_BACKEND_URL and VITE_BACKEND_WS.
ORION_HOST=127.0.0.1
ORION_PORT=8000

# Core settings
ORION_GPU_ENABLED=true

# Embedding settings
# Only for a fresh folder: with another model, nothing in an existing index is found any more
ORION_EMBEDDING_MODEL=all-MiniLM-L12-v2
ORION_EMBEDDING_BATCH_SIZE=64

# Retrieval settings
ORION_RETRIEVAL_DEFAULT_K=5            # passages handed to the model
ORION_RETRIEVAL_MMR_FETCH_K=20         # candidates the reranker picks them from
ORION_RETRIEVAL_ENABLE_RERANKING=true
ORION_RETRIEVAL_ENABLE_MMR=false
ORION_RERANKER_SCORE_THRESHOLD=-3.0    # a logit, about -11 to 11, not 0-1
```

The command line (`run.py`) reads neither the saved settings nor most of the variables. It uses the defaults in `config.py`.

---

## Usage

In the app: **Settings → Document Ingestion** adds files and folders, follows a folder for changes ("Auto-Ingestion"), and lists what is in it ("Your Documents"). Then ask in the chat.

From the command line, on `./data` of the folder it is started in, not on the documents of the installed app:

```powershell
.venv\Scripts\python.exe run.py ingest "D:\Notes"       # --watch keeps following its changes
.venv\Scripts\python.exe run.py query "When does the bakery open?"
.venv\Scripts\python.exe run.py ask "When does the bakery open?"
```

---

## Testing Orion from outside

For a program that checks Orion, such as an evaluation of its answers. Everything goes over HTTP, to a copy with a folder and a port of its own, so your chats and documents aren't touched. The commands are for PowerShell, from the repository's folder.

**1. Start it** in a terminal of its own. Ctrl+C ends it.

```powershell
$env:ORION_DATA_DIR = "$env:TEMP\orion-test"
$env:ORION_PORT = "8100"
.venv\Scripts\python.exe -m backend.app
```

**2. In a second terminal,** see that it is on the test folder, and wait until the models are loaded. The path must be in `orion-test`:

```powershell
$orion = "http://127.0.0.1:8100"
Invoke-RestMethod "$orion/api/settings/vectorstore" | Format-List persist_directory
Invoke-RestMethod "$orion/api/ready" | Format-List
```

`models` goes from `loading` to `ready`, or to `failed` with the reason in `models_error`. `ollama` (`running`, `off`) and `model` (`installed`, `missing`) say whether a question can be answered. Search needs neither.

**3. Ingest, search, ask, list, delete:**

```powershell
function Send($path, $body) {
    $json = [Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json))
    Invoke-RestMethod "$orion$path" -Method Post -ContentType "application/json" -Body $json
}

# A folder or one file. "stats" has the counts, and "failures" with a reason for each file that failed
New-Item -ItemType Directory -Force "$env:TEMP\orion-docs" | Out-Null
"The bakery on Mill Street opens at seven." | Set-Content "$env:TEMP\orion-docs\bakery.txt" -Encoding utf8
(Send "/api/ingest" @{ path = "$env:TEMP\orion-docs" }).stats | Format-List

# Search alone. "results" is empty when nothing fits
(Send "/api/query" @{ query = "When does the bakery open?"; k = 5 }).results | Format-List content, score

# An answer from Ollama. "grounding" is documents, none, empty or failed
Send "/api/ask" @{ query = "When does the bakery open?" } | Format-List answer, grounding, grounded

# What is in the index, and removing one document. The file stays
$documents = (Invoke-RestMethod "$orion/api/documents").documents
$documents | Format-Table name, passages, on_disk
Invoke-RestMethod "$orion/api/documents/$($documents[0].id)" -Method Delete | Format-List
```

Good to know:

- `/api/ask/stream` sends the same answer word by word. All endpoints are described at `http://127.0.0.1:8100/docs`.
- With Ollama off or the model missing, a question gets status 503 with `ollama_off` or `model_missing` in `detail.code`. A search in an empty index gets status 400.
- The copy starts with the default settings. Change them with environment variables (see [Configuration](#configuration)) or `PUT /api/settings`, which saves them in the test folder.
- **`run.py` knows neither variable.** It works on `./data` of the folder it is started in, so don't use it on a copy.

---

## Project Structure

```
Orion/
├── backend/              # FastAPI application
│   ├── api/              # REST endpoints
│   ├── models/           # Pydantic schemas
│   └── websockets/       # WebSocket handlers
├── frontend/             # SvelteKit application
│   ├── src/
│   │   ├── lib/          # Components and utilities
│   │   └── routes/       # Page routes
│   └── src-tauri/        # Tauri desktop wrapper
├── src/
│   ├── core/             # Ingestion and LLM integration
│   ├── generation/       # Prompt building and response generation
│   ├── retrieval/        # Search, embeddings, and reranking
│   └── utilities/        # Configuration and helpers
└── test/                 # Test suite
```

---

## Tests

```bash
# With the project's own .venv: another Python lacks some packages
.venv\Scripts\python.exe -m pytest test/unit test/api
```

They need no Ollama, no internet and no models, and take one to two minutes. The language model and the search models are stand-ins, set in `test/conftest.py`; the index is a real one in a temporary folder.

---

## Logs & Diagnostics

Orion writes two persistent log files to a `logs/` folder inside its app-data
directory (the same stable, per-user directory `ORION_DATA_DIR` resolves to
-- survives reinstalls/updates):

- `orion-shell.log` — the Tauri/Rust shell's own lifecycle logging, plus the
  Python backend's relayed stdout/stderr.
- `orion-backend.log` — the Python backend's own structured logging.

Open this folder from **Settings → Application → Open Logs Folder** (wraps
the existing `open_folder` command — there's no in-app log viewer by
design; this is deliberately the entire feature).

Every chat request is tagged with a correlation ID (a UUID, logged as
`[request_id]` on every line for that request in both files, and returned
to the client as `metadata.request_id` on the chat response/WS
payload) so one query's lines can be grepped out of either file. Each chat
turn also gets a structured **retrieval trace** — which documents were
retrieved by which retriever, what survived fusion/reranking/MMR, and what
actually made it into the prompt — persisted in the `query_traces` table of
the same `sessions.db` used for chat history, keyed by that same
`request_id`. There's no UI for the trace yet; inspect it directly with
`sqlite3`:

```bash
sqlite3 "%APPDATA%\com.orion.app\chat-data\sessions.db" \
  "select trace_json from query_traces where request_id = '<id>'"
```

**Retention & redaction**: both log files rotate (bounded to roughly 20MB
and 60MB respectively) but are never redacted. `query_traces` rows stay as long
as their chat, and are deleted with it. This is a deliberate choice, not an oversight: Orion is a
single-user, single-machine, fully local tool with no cloud sync or
telemetry, and the whole point of the trace is to show exactly what
retrieved chunk and prompt content the LLM actually saw -- the only reader
already owns the source documents. If Orion ever adds multi-user access,
cloud sync, or crash-report upload, this decision needs revisiting first.

---

## Acknowledgments

- [HuggingFace Chat-UI](https://github.com/huggingface/chat-ui) - Frontend design inspiration
- [Piper TTS](https://github.com/rhasspy/piper) - Local neural text-to-speech
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) - Advanced voice synthesis
- [ChromaDB](https://github.com/chroma-core/chroma) - Vector database
- [Ollama](https://ollama.ai) - Local LLM inference

---

## License

MIT License - See [LICENSE](LICENSE) for details.
