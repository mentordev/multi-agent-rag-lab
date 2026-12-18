# Multi-Agent RAG Lab

[PROJECT.md](PROJECT.md) is the authoritative development specification.

## Overview

**Multi-Agent RAG Lab** is an open-source Python library for building, comparing, and learning Retrieval-Augmented Generation (RAG) systems. Learners and developers pick a combination of retrieval engine, orchestrator, LLM, embedding model, and vector database from a named profile and install/run that combination without setting it up by hand.

The library serves two audiences:

- **Learners**: compare alternatives side by side on the same documents and questions.
- **Developers**: start from a working, tested combination and modify it for their own projects.

## Prerequisites

Python 3.14.x is required (3.14.11 tested). Any other minor version is rejected before any virtual environment is created or package installed.

- Windows: install Python 3.14.11 from python.org, then verify with `py -3.14 --version`.
- Linux: install `python3.14` and `python3.14-venv`, then verify with `python3.14 --version`.
- macOS: run `brew install python@3.14`, then verify with `python3.14 --version`.

Do not use bare `py` or `python`: they may resolve to another version (3.10, 3.13, 3.15, ...) and setup will abort with the required version in the error message.

If environments were created with a different Python version, delete the `.venvs/` directory before installing again. A virtual environment is bound to the interpreter that created it.

## Quick Start

Prerequisites are satisfied (Python 3.14.x verified). Then install the profile, activate its environment, and run `ingest`/`run` with that environment's Python. The commands below use the system `py -3.14` / `python3.14` for `install` and `check`:

### Windows PowerShell

```powershell
# Verify Python version
py -3.14 --version

# Generate pinned packages from the configured index (default PyPI)
py -3.14 -m lab.cli generate freellmapi-langchain-chroma

# Install the default profile (FreeLLMAPI while building; no OpenAI credits needed)
py -3.14 -m lab.cli install freellmapi-langchain-chroma

# Check profile setup
py -3.14 -m lab.cli check freellmapi-langchain-chroma

# Ingest documents
py -3.14 -m lab.cli ingest freellmapi-langchain-chroma

# Run the RAG system
py -3.14 -m lab.cli run freellmapi-langchain-chroma
```

### Linux / macOS (bash / zsh)

```bash
# Verify Python version
python3.14 --version

# Generate pinned packages from the configured index (default PyPI)
python3.14 -m lab.cli generate freellmapi-langchain-chroma

# Install the default profile (FreeLLMAPI while building; no OpenAI credits needed)
python3.14 -m lab.cli install freellmapi-langchain-chroma

# Check profile setup
python3.14 -m lab.cli check freellmapi-langchain-chroma

# Ingest documents
python3.14 -m lab.cli ingest freellmapi-langchain-chroma

# Run the RAG system
python3.14 -m lab.cli run freellmapi-langchain-chroma
```

## Profiles

Profiles included (FreeLLMAPI profile is the default while building):

| Profile | Python | Components |
|---|---|---|
| `openai-langchain-chroma` | `3.14` | OpenAI embeddings, LangChain retriever, Chroma vector store, plain Python orchestrator |
| `openai-llamaindex-chroma` | `3.14` | OpenAI embeddings, LlamaIndex retriever, Chroma vector store, plain Python orchestrator |
| `openai-haystack-faiss` | `3.14` | OpenAI embeddings, Haystack retriever, FAISS vector store (library, no server), plain Python orchestrator |
| `openai-langchain-qdrant` | `3.14` | OpenAI embeddings, LangChain retriever, Qdrant vector store (local persistent client), plain Python orchestrator |
| `openai-langchain-pgvector` | `3.14` | OpenAI embeddings, LangChain retriever, pgvector store (PostgreSQL server required), plain Python orchestrator |
| `freellmapi-langchain-chroma` | `3.14` | FreeLLMAPI aggregator LLM/embeddings (local router at `http://127.0.0.1:31415/v1`, unified key in `FREELLMAPI_API_KEY`), LangChain retriever, Chroma vector store, plain Python orchestrator |

Each profile runs in its own isolated virtual environment because LangChain, LlamaIndex, and CrewAI have conflicting dependencies.

Phase 2 profiles also read `.csv`, `.json`, `.html`, `.pptx`, and `.xlsx` files, and handle images per the profile's `documents.image_mode` setting (`describe` with a vision model, `ocr` with Tesseract, or `skip`). Legacy `.doc` files need LibreOffice installed; `labctl check` reports missing external tools with install steps. The pgvector profile needs a reachable PostgreSQL server with the `vector` extension: set `DATABASE_URL` (or `PGVECTOR_DSN`) before `check`/`install`. A Docker-based PostgreSQL/pgvector server or a Qdrant server can replace the local modes later; the FAISS and Qdrant-local profiles need no server.

## Requirements

- Python 3.14.x (3.14.11 tested)
<<<<<<< HEAD
- `OPENAI_API_KEY` for OpenAI profiles, and/or `FREELLMAPI_API_KEY` for the FreeLLMAPI profile — set in `.env` (see below)
- See `PROJECT.md` Section 3 for cross-platform (Windows/Linux/macOS) support details

## API Keys

- Copy `.env.example` to `.env` and put real keys **only** in `.env`. Never paste a real key into code, scripts, tests, docs, or chat.
- Code reads keys only from environment variables populated by `.env` (loaded via `python-dotenv` where applicable). Adapters never contain hard-coded keys or fallbacks.
- OpenAI profiles: `OPENAI_API_KEY=...`
- FreeLLMAPI profile: `FREELLMAPI_API_KEY=...` and optionally `FREELLMAPI_BASE_URL=http://127.0.0.1:31415/v1`
- Tests use clearly fake dummy values only (e.g. `sk-test`), never real keys.
- Throwaway probe/check scripts must read keys from env/`.env` and be deleted after use — do not leave scratch scripts at the repo root.
- If a real key is ever written into a file: revoke/rotate it in the provider dashboard immediately, delete the file, and issue a new key into `.env` only. Deleting the file alone does not un-leak the key.

=======
- `OPENAI_API_KEY` environment variable set (or in `.env`)
- See `PROJECT.md` Section 3 for cross-platform (Windows/Linux/macOS) support details

>>>>>>> 7296a7a68fc2f6a4f02ebd58f039809bb7c331b3
## Development

See `PROJECT.md` for the complete specification, including:

- Phase 1 foundation and initial profiles
- Phase 2: vector store alternatives (pgvector, Chroma, Qdrant, Weaviate, Pinecone)
- Phase 2: LLM/orchestrator frameworks (LangChain, LlamaIndex, CrewAI, AutoGen)
- Phase 3: evaluation harness — `labctl evaluate <profile> [--sweep]` reports retrieval hit rate, correctness, and latency; results are saved to `eval/results/<profile>_<chunk_size>_<chunk_overlap>.json`. Profiles without required services (e.g. pgvector without `DATABASE_URL`) are reported as skipped.
- Profile YAML format (Section 4.4)
- CLI commands: `labctl check`, `install`, `ingest`, `run`, `evaluate`
- Environment isolation per profile (Section 4.7)
- Phased implementation roadmap

## License

See `PROJECT.md` for license information.