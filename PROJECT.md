# PROJECT.md: Multi-Agent RAG Lab

## 1. Overview

Multi-Agent RAG Lab is an open-source Python library for building, comparing, and learning Retrieval-Augmented Generation (RAG) systems. Learners and developers pick a combination of retrieval engine, orchestrator, LLM, embedding model, and vector database, then install and run that combination from a named profile without setting it up by hand.

The library serves two audiences:

- **Learners** compare alternatives side by side on the same documents and questions.
- **Developers** start from a working, tested combination and modify it for their own projects.

## 2. Core Goals

1. Every component (loader, splitter, embedder, vector store, retriever, LLM, orchestrator) sits behind a small interface, so swapping one does not require changing the others.
2. A combination is defined by its component choices and produced as a YAML profile by labctl generate, not by code edits.
3. Each profile runs in its own isolated virtual environment, because LangChain, LlamaIndex, and CrewAI have conflicting dependencies.
4. Every profile runs the same evaluation harness, so comparisons are measured, not anecdotal.
5. Hosted LLM profiles work before any local model is installed.
6. Document location, document formats, and chunking (size and overlap) are configurable, because they strongly affect retrieval quality, speed, and cost.
7. The library is installable with `pip install .` and usable from developers' own code.

## 3. Target Platforms

Supported platforms:

- Windows 10/11 (PowerShell)
- Linux (Ubuntu 22.04+ with deadsnakes PPA, or any distribution with Python 3.14)
- macOS (13+, Intel or Apple Silicon); brew install python@3.14

All three platforms are first-class. Every setup step, command, and path in the documentation must show the Windows, Linux, and macOS variant. Where a command is identical on all platforms, one form is enough.

| Task | Windows (PowerShell) | Linux / macOS (bash or zsh) |
|---|---|---|
| Python launcher | `py -3.14` | `python3.14` |
| Create environment | `py -3.14 -m venv .venvs\<profile>` | `python3.14 -m venv .venvs/<profile>` |
| Activate environment | `.venvs\<profile>\Scripts\Activate.ps1` | `source .venvs/<profile>/bin/activate` |
| Path separator in config | Accept both `\` and `/` | Use `/` |
| Docker (Phase 2) | Docker Desktop | Docker Engine or Docker Desktop |
| LibreOffice (`.doc`, Phase 2) | Installer or `winget install TheDocumentFoundation.LibreOffice` | Package manager (`apt`, `brew install --cask libreoffice`) |
| Tesseract (`ocr` mode, Phase 2) | Installer from the UB Mannheim build, added to PATH | `apt install tesseract-ocr` or `brew install tesseract` |

Rules:

- `lab/checks.py` and `lab/installer.py` enforce Python 3.14 at runtime: checks abort before venv creation if interpreter is not 3.14.x; launcher resolves `py -3.14` (Windows) / `python3.14` (Linux/macOS) and never bare `py`/`python` (which picks newest and may pick 3.15, breaking binary wheels).
- Paths in YAML files use forward slashes (`documents/`). Code converts them with `pathlib`, so they work on all platforms.
- `labctl install` prints the activation command for the current OS only.
- Lock files are platform-specific, because resolved versions can differ between operating systems. The lock file name includes the OS: `profiles/<profile>.<os>.lock.txt` (for example `openai-langchain-chroma.windows.lock.txt`). A profile must be verified separately on Windows, Linux, and macOS.
- On Windows, keep the project path short (for example `C:\labs\rag-lab`) to avoid path-length issues. Linux and macOS have no equivalent limit.

## 4. Architecture

### 4.1 Pipeline

```
Ingestion (offline):  Documents -> Reader (by extension) -> Text + metadata
                                 -> Splitter (chunk_size, chunk_overlap)
                                 -> Embedder -> Vector Store
Query (online):       User -> Orchestrator -> Retriever -> Vector Store -> LLM -> Answer
Evaluation:           Questions -> same pipeline -> metrics table
```

The chat LLM is not used during ingestion for text-based formats. Extraction is done by code (readers). The only model calls during ingestion are embedding calls, plus vision description calls for images when `image_mode: describe` is set (Section 4.9).

### 4.2 Component Interfaces (`components/interfaces.py`)

Define Python `Protocol` classes for:

- `Loader`: discovers files in a resolved folder, honoring `recursive` and `types`, and returns a list of document objects. Reports loaded, skipped, and failed files with reasons.
- `Splitter`: splits documents into chunks using `chunk_size` and `chunk_overlap`.
- `Embedder`: `embed_documents(texts)` and `embed_query(text)`.
- `VectorStore`: `add(chunks, vectors)`, `search(vector, k)`, and `delete(source)`.
- `Retriever`: `retrieve(question, k)` returns chunks with source metadata.
- `LLM`: `complete(prompt)` returns text.
- `Orchestrator`: `ask(question)` returns an answer with sources.

Each library gets adapters that implement these protocols, under `components/`.

A document dict has `text` (extracted plain text) and `metadata` (`source`, `type`, and where available `page`, `section`, or `sheet`).

### 4.3 Repository Layout

```
multi-agent-rag-lab/
├── pyproject.toml
├── .env.example
├── .gitignore                  # must include .env, .venvs/, storage/
├── PROJECT.md
├── README.md
├── config/
│   └── settings.yaml           # shared defaults (documents, chunking, storage)
├── documents/                  # default folder for source files to ingest
├── profiles/                   # one YAML per combination, plus lock files
│   ├── openai-langchain-chroma.yaml
│   ├── openai-langchain-chroma.windows.lock.txt   # one <os> lock file per OS, e.g. linux, macos
│   ├── openai-llamaindex-chroma.yaml
│   ├── openai-haystack-faiss.yaml
│   ├── openai-langchain-qdrant.yaml
│   └── openai-langchain-pgvector.yaml
├── components/
│   ├── interfaces.py
│   ├── loaders/
│   │   ├── files.py            # discovery: recursive scan, type matching, hashing
│   │   └── readers/            # one reader per format family
│   │       ├── text.py         # txt, md, rst, log (Phase 1)
│   │       ├── pdf.py          # pdf via pypdf (Phase 1)
│   │       ├── docx.py         # docx via python-docx (Phase 1)
│   │       ├── csv_json.py     # csv, json (Phase 2)
│   │       ├── html.py         # html, htm (Phase 2)
│   │       ├── office.py       # doc (via LibreOffice), pptx, xlsx (Phase 2)
│   │       ├── images.py       # png, jpg, jpeg, gif, tiff; image_mode (Phase 2)
│   │       └── (later: email.py, epub.py, notebook.py, media.py, archive.py)
│   ├── splitters/              # recursive.py (uses chunk_size, chunk_overlap)
│   ├── llms/                   # openai.py (later: anthropic.py, ollama.py, gemini.py, groq.py)
│   ├── embedders/              # openai.py (later: ollama.py, voyage.py, sentence_transformers.py)
│   ├── stores/                 # chroma.py, faiss.py, qdrant.py, pgvector.py (later: pinecone.py)
│   ├── retrievers/             # langchain.py, llamaindex.py, haystack.py
│   └── orchestrators/          # plain_python.py (later: langgraph.py, crewai.py)
├── lab/
│   ├── cli.py                  # labctl entry point
│   ├── registry.py             # loads and merges settings, builds components, exposes build_rag()
│   ├── generator.py            # builds install.pip; pins from the configured index
│   ├── installer.py            # creates venvs, installs packages, writes lock files
│   ├── checks.py               # Python version, env keys, document path, types, chunk values, disk space, external tools
│   ├── ingest_state.py         # file hashes and ingest index metadata
│   └── platform.py             # OS detection and OS-specific paths and commands
├── eval/
│   ├── questions.jsonl         # shared questions with expected sources
│   ├── results/                # saved evaluation output per profile and chunk setting
│   └── run_eval.py
├── docs/                       # one guide per component and per profile, all three OSes
├── tests/                      # smoke tests per profile, isolation test, reader tests
└── storage/                    # vector store data and ingest state, created by labctl ingest (git-ignored)
```

### 4.4 Profile Format

openai-langchain-chroma is the first and default combination. While the project is being built, `freellmapi-langchain-chroma` is the default working profile (local FreeLLMAPI router, no OpenAI credits); the OpenAI profiles remain available variants. Profiles are not written by hand. The system generates each profile in profiles/ from a combination definition, and install.pip is always generated and pinned. Developers and reviewers can read the sample YAML and details below that.

```yaml
name: openai-langchain-chroma
description: Hosted OpenAI models with LangChain retrieval and embedded Chroma storage
platforms: [windows, linux, macos]

documents:
  path: documents/            # inherited from config/settings.yaml unless overridden
  recursive: true             # also read subfolders
  types: [.pdf, .txt, .md, .docx] # Phase 1 readers; other types are reported as skipped

chunking:
  chunk_size: 800             # characters per chunk
  chunk_overlap: 120          # characters shared between neighboring chunks

requires:
  env: [OPENAI_API_KEY]
  python: "3.14"
  docker: false

components:
  llm:          { provider: openai, model: gpt-4o-mini, temperature: 0 }
  embedder:     { provider: openai, model: text-embedding-3-small }
  vector_store: { provider: chroma }
  retriever:    { framework: langchain, top_k: 4 }
  orchestrator: { framework: plain_python }

install:
  pip: []                     # filled by labctl generate; empty until then
```


Profile fields:

The sample YAML above is the Phase 1 profile. It does not include image_mode, which is added only to profiles that ingest images in Phase 2 (Section 4.9).

Each profile declares these fields, in this order:

- name, description, platforms
- documents: path, recursive, types, and image_mode if images are used
- chunking: chunk_size, chunk_overlap
- requires: environment variables, Python version, Docker, and any external tools
- components: llm, embedder, vector_store, retriever, orchestrator
- install.pip: the generated, pinned package list

Profile: openai-langchain-chroma (default)

Documents:

- Path: documents/ (from config/settings.yaml unless overridden)
- Recursive: yes
- Types: pdf, txt, md, docx

Chunking:

- chunk_size: 800 characters per chunk
- chunk_overlap: 120 characters shared between neighboring chunks
- Both are positive integers, and chunk_overlap must be smaller than chunk_size. Values come from config/settings.yaml unless the profile overrides them.

Requirements:

- Environment variable: OPENAI_API_KEY
- Python: 3.14
- Docker: not required

Components:

- LLM: OpenAI, gpt-4o-mini, temperature 0
- Embedder: OpenAI, text-embedding-3-small
- Vector store: Chroma, embedded, no server
- Retriever: LangChain, top 4 chunks per question
- Orchestrator: plain Python

Profile: openai-llamaindex-chroma

This profile uses the same documents, chunking, and requirements as the default profile. Only the components and generated packages differ.

Components:

- LLM: OpenAI, gpt-4o-mini, temperature 0
- Embedder: OpenAI, text-embedding-3-small
- Vector store: Chroma, embedded, no server
- Retriever: LlamaIndex, top 4 chunks per question
- Orchestrator: plain Python

Generation rules:

- A combination is defined by its component choices, for example `retriever: langchain`, `vector_store: chroma`, and `llm: openai`. The generator maps each choice to its required packages.
- The generator reads package releases from the index set by `package_index` in `config/settings.yaml`. The default is `https://pypi.org/simple`. A team may point it to a private index (for example Artifactory or Nexus). If a package is not available on the configured index, generation stops with a clear error.
- The generator resolves each package to the current release on the configured index and confirms that release publishes a Python 3.14 wheel for Windows, Linux, and macOS. A package without a 3.14 wheel on any OS stops generation with a clear error. It is never silently downgraded.
- Every resolved package is written as name==version. Nothing is left unpinned.
- Shared packages, such as python-dotenv and chromadb, are resolved once per generation run, and the same pin is written into every profile generated in that run. No separate shared-pins file is used.
- Generated profiles are written to profiles/<profile>.yaml. Regenerating a profile overwrites only its install.pip block and keeps the other fields.
- `labctl check <profile>` fails if an install.pip entry is unpinned, or if a shared package has different pins in two profiles (see Section 4.5).
- `labctl install <profile>` runs only on a generated profile. If install.pip has no generated pins, it refuses to run and tells the user to run `labctl generate` first (see Section 4.5).

### 4.5 CLI (`labctl`)

| Command | Behavior |
|---|---|
| `labctl check <profile>` | Verifies Python version, required env keys (values never printed), document path and file counts per type, that every type in `types` has a reader, chunk settings, free disk space, and any external tools or services required (Docker, Ollama, LibreOffice, Tesseract). Prints the resolved settings and reports everything that is missing. Fails if the running interpreter is not 3.14.x. |
| `labctl generate <profile>` | Builds the profile's install.pip list from its component choices, on the configured package index, confirms a Python 3.14 wheel exists for Windows, Linux, and macOS, and writes the pinned list into profiles/<profile>.yaml. Fails with a clear message if any package has no usable wheel. Requires the running interpreter to be 3.14.x. |
| `labctl install <profile>` | Runs checks, creates `.venvs/<profile>`, installs the profile's pip packages only, runs `pip check`, writes `profiles/<profile>.<os>.lock.txt` for the current OS, and prints the activation command for the current OS. Pulls local models if listed, with a size warning and confirmation. Refuses to run on a profile with no generated pins. |
| `labctl ingest <profile>` | Discovers files, reads them with the matching readers, splits them using the chunking settings, embeds them, and stores them in the vector store. Only new or changed files are processed. Removed files have their chunks deleted. Prints an ingest report (Section 4.9). `--rebuild` clears the index and processes everything. Records the chunk settings with the index. |
| `labctl run <profile>` | Warns if the stored index was built with different chunk settings. Builds the profile's components and starts an interactive question loop. |
| `labctl evaluate <profile>` | Runs the shared evaluation set and prints metrics. Shows an estimated token count and cost first, and asks for confirmation before paid calls. Records the chunk settings with each result. |

Windows example:

```powershell
py -3.14 -m lab.cli check openai-langchain-chroma
py -3.14 -m lab.cli install openai-langchain-chroma
.venvs\openai-langchain-chroma\Scripts\Activate.ps1
py -3.14 -m lab.cli ingest openai-langchain-chroma
py -3.14 -m lab.cli run openai-langchain-chroma
```

Linux and macOS example:

```bash
python3.14 -m lab.cli check openai-langchain-chroma
python3.14 -m lab.cli install openai-langchain-chroma
source .venvs/openai-langchain-chroma/bin/activate
python -m lab.cli ingest openai-langchain-chroma
python -m lab.cli run openai-langchain-chroma
```

After `pip install .`, the same commands are available as `labctl <command> <profile>` on every platform.

### 4.6 Developer API

```python
from lab.registry import build_rag

rag = build_rag("openai-langchain-chroma")
print(rag.ask("What does the refund policy say?"))
```

### 4.7 Environment Isolation

Each profile gets its own virtual environment:

```
.venvs/
├── openai-langchain-chroma/        # first profile, default
└── openai-llamaindex-chroma/
```

Rules:

- Environments are named after the profile and created at `.venvs/<profile>` (or `.venvs\<profile>` on Windows) in the project root.
- Every environment is created with the Python version pinned in the profile (`3.14` in Phase 1).
- `labctl install <profile>` installs only that profile's `install.pip` packages. It never touches another profile's environment.
- Installation **aborts** before venv creation if the running interpreter is not 3.14.x; an explicit message prints to stderr: `ERROR: Python 3.14.x required (found X.Y.Z). Install Python 3.14.11 from python.org, verify with py -3.14 --version (Windows) or python3.14 --version (Linux/macOS), then re-run. No virtual environment was created and no packages were installed.`
- After installation, `labctl install` runs `pip check` inside the new environment and fails if any dependency conflict is reported.
- After installation, `labctl install` writes the resolved versions to `profiles/<profile>.<os>.lock.txt` (via `pip freeze`). Lock files are committed so the same versions can be reinstalled later.
- Packages shared across profiles (for example `python-dotenv`) are pinned to the same version in every profile file (enforced by `labctl check`, see Section 4.4).
- Adding a package to one profile must not require changes to any other profile. A profile that needs a conflicting version of a package gets its own environment, which is the default behavior.
- Removing one profile's environment must not affect any other profile.
- Changing the Python patch version (for example 3.14.11 → 3.14.12) does not require recreating venvs or regenerating lock files.
- Changing the Python minor version (3.14 → 3.15) requires recreating venvs and regenerating every lock file. On the next `labctl install`, the existing `profiles/<profile>.<os>.lock.txt` is replaced by a new lock file.

### 4.8 Shared Settings (`config/settings.yaml`)

`config/settings.yaml` holds defaults used by every profile. A profile overrides only what it needs.

```yaml
# config/settings.yaml
package_index: https://pypi.org/simple   # default; change for a private index

documents:
  path: documents/            # default folder for source files
  recursive: true
  types: [.pdf, .txt, .md, .docx]

chunking:
  chunk_size: 800
  chunk_overlap: 120

storage:
  root: storage/              # vector store data and ingest state for all profiles go under here
```

Resolution order, highest priority first:

1. Values in the profile YAML.
2. Values in `config/settings.yaml`.
3. Built-in defaults in `lab/registry.py`.

`lab/registry.py` merges these before building any component. `labctl check` prints the final resolved values (document path, file counts, types, chunk size, chunk overlap) so the user sees exactly what will run.

#### Document path rules

- `path` may be relative to the project root or absolute (for example `C:\rag-docs\policies` on Windows, or `/home/user/rag-docs/policies` on Linux and macOS).
- Relative paths resolve from the project root, not the current working directory.
- `path` must exist when `labctl check` runs. If it does not, `check` reports the problem and stops before installation.
- `labctl check` prints the number of files per type under `path`. Files of other types are listed as skipped, never silently ignored.
- `recursive: true` includes subfolders. `false` reads only the top folder.
- Changing `documents.path` in a profile changes which files are ingested, with no code edits.

#### Chunking rules

- `chunk_size` and `chunk_overlap` are in characters. Both must be positive integers, and `chunk_overlap` must be smaller than `chunk_size`. `labctl check` fails if this is violated.
- Chunking affects retrieval quality, speed, and cost. Smaller chunks give more precise matches but create more vectors to store and search. Larger chunks carry more context per match but can dilute relevance. Overlap keeps sentences that cross a boundary available in at least one chunk.
- Each index is tied to its chunking values. If `chunk_size` or `chunk_overlap` changes, the index must be rebuilt with `labctl ingest <profile> --rebuild`. `labctl run` warns when the stored index was built with different settings.
- `labctl evaluate` records the chunking values with each result, so comparisons across chunk settings are traceable.

## 4.9 Supported Document Formats

Files placed in `documents/` (or any configured path) are read by a **reader** for their format. A reader extracts text and metadata. The LLM is not used for extraction, with two explicit exceptions noted below.

### Pipeline per file

```
File -> Reader (by extension) -> Text + metadata -> Splitter -> Embedder -> Vector Store
```

### Reader registry

Readers live in `components/loaders/readers/`, one file per format family. The `Loader` (`components/loaders/files.py`) dispatches to readers by extension and returns a list of document dicts with:

- `text`: extracted plain text.
- `metadata`: `source` (file path relative to the documents root), `type`, and where available `page`, `section`, or `sheet`.

Adding a format means adding one reader and listing its extension in `types`. A reader is added to the core package only if every profile needs it. Otherwise it goes in the profile's generated install.pip list (Section 4.4).

### Format support by phase

| Format | Extensions | Reader approach | Library | Phase |
|---|---|---|---|---|
| Plain text | `.txt`, `.md`, `.rst`, `.log` | Read as UTF-8 | standard library | 1 |
| PDF | `.pdf` | Text layer, page-level metadata | `pypdf` | 1 |
| Word | `.docx` | Paragraphs and tables | `python-docx` | 1 |
| CSV | `.csv` | Row-based text, header kept with each chunk | standard library | 2 |
| JSON | `.json` | Flattened key-value text | standard library | 2 |
| HTML | `.html`, `.htm` | Visible text only | `beautifulsoup4` | 2 |
| Legacy Word | `.doc` | Convert to `.docx` with LibreOffice, then read | LibreOffice (system install) | 2 |
| PowerPoint | `.pptx` | Text per slide, slide number in metadata | `python-pptx` | 2 |
| Excel | `.xlsx` | Text per sheet, row-based | `openpyxl` | 2 |
| Images | `.png`, `.jpg`, `.jpeg`, `.gif`, `.tiff` | Depends on `image_mode` (see below) | Tesseract or vision model | 2 |
| Email | `.eml` | Headers and body | standard library | Later |
| EPUB | `.epub` | Chapter text | `ebooklib` | Later |
| Notebook | `.ipynb` | Markdown and code cells | standard library | Later |
| Audio and video | `.mp3`, `.wav`, `.mp4` | Speech-to-text transcript with timestamps | Whisper or transcription API | Later |
| Archives | `.zip` | Unpack, then route each file to its reader | standard library | Later |

### Rules

- **Discovery:** The loader scans the configured path (honoring `recursive`) and matches extensions against `types`. Matching is case-insensitive.
- **Unsupported types:** A file whose extension is listed in `types` but has no reader fails `labctl check`. A file whose extension is not in `types` is listed as skipped, never silently ignored.
- **Empty extraction:** If a reader returns no text (for example a scanned PDF with no text layer, or an image with `image_mode: skip`), the file is reported as skipped with the reason. It is not indexed as empty.
- **Reporting:** `labctl ingest` prints a summary: files loaded, files skipped (with reason), files failed (with reason), chunks created, and conversion failures.
- **Legacy `.doc`:** Requires LibreOffice on the PATH. `labctl check` verifies this when `.doc` is in `types`, and prints the install command for the current OS.
- **Layout-heavy files:** Tables and charts lose structure when flattened. Readers for `.xlsx`, `.csv`, and `.pptx` keep the header or slide context with each chunk so retrieved text remains understandable.
- **Quality over format:** Retrieval quality depends on the extracted text, not the original format. Readers must preserve page, section, and sheet metadata so answers can cite sources precisely.

### Image handling (`image_mode`)

Images are supported in Phase 2 with a per-profile setting:

```yaml
documents:
  types: [.pdf, .txt, .md, .docx, .png, .jpg]
  image_mode: describe        # describe | ocr | skip
```

- `describe`: a vision-capable chat model writes a text description, which is stored and indexed. The profile must declare a vision-capable model in `components.llm`, and `labctl check` verifies it.
- `ocr`: Tesseract extracts visible text. Requires Tesseract installed on the system, checked by `labctl check`.
- `skip`: images are reported as skipped.
- Animated `.gif` files read only the first frame.
- Image content becomes text before embedding. Embedding models in Phase 1 and Phase 2 are text-only.

Image descriptions are generated once at ingestion and stored with the file's hash, so unchanged images are not sent to the model again.

### Scanned PDFs

A PDF with no text layer returns empty text from `pypdf`. The reader reports it as skipped with the reason "no text layer". OCR for scanned PDFs is a Phase 2 option that reuses the `ocr` path for images.

### Change detection

`labctl ingest` stores a hash of each file in `storage/` (managed by `lab/ingest_state.py`). On re-ingest, only new or changed files are read and embedded. Removed files have their chunks deleted from the store. A full rebuild is available with `labctl ingest <profile> --rebuild`, and is required whenever chunk settings change (Section 4.8).

## 5. Configuration and Security

- API keys live in `.env` in the project root. Commit only `.env.example`.
- `.env`, `.venvs/`, and `storage/` must be listed in `.gitignore` before the first commit.
<<<<<<< HEAD
- Keys are fetched only from environment variables populated by the project `.env` file (loaded via `python-dotenv` where applicable). No code file, script, test, or doc may contain a literal API key or a hard-coded fallback key. Tests use clearly fake dummy values only (for example `sk-test`).
- Throwaway probe/check scripts must read keys from env/`.env` the same way and be deleted after use. Do not leave scratch scripts at the repository root.
- If a real key is ever written into a file, treat it as compromised: revoke/rotate it in the provider dashboard, delete the file, and issue a new key into `.env` only.
=======
>>>>>>> 7296a7a68fc2f6a4f02ebd58f039809bb7c331b3
- Checks report whether a key is present. They never print key values.
- Hosted calls cost money. `evaluate` shows an estimate and caps the number of questions per run.
- Documents may contain confidential data. The ingest report and logs must not print document content, only file names and counts.

## 6. Phased Implementation Plan

### Phase 1: Foundation and Initial Profiles

Goal: Ship a working foundation with two hosted, conflict-free profiles that share the same interfaces, so later phases build on verified ground.

Scope:

- `pyproject.toml` with the `labctl` console entry point.
- `components/interfaces.py` with all protocols (`Loader`, `Splitter`, `Embedder`, `VectorStore`, `Retriever`, `LLM`, `Orchestrator`) and the `Document` type.
- Shared components used by every Phase 1 profile:
  - Loader discovery with `recursive` and `types` matching, from the resolved document path (`components/loaders/files.py`).
  - Reader registry in `components/loaders/readers/` with readers for `.txt`, `.md`, `.rst`, `.log` (`text.py`), `.pdf` (`pdf.py`, via `pypdf`), and `.docx` (`docx.py`, via `python-docx`). Readers keep page metadata for PDFs.
  - Recursive splitter using `chunk_size` and `chunk_overlap` (`components/splitters/recursive.py`).
  - OpenAI LLM adapter (`components/llms/openai.py`).
  - OpenAI embedder adapter (`components/embedders/openai.py`).
  - Chroma vector store adapter (`components/stores/chroma.py`, embedded, no server), with delete-by-source support.
  - Plain Python orchestrator adapter (`components/orchestrators/plain_python.py`).
- Retriever adapters:
  - LangChain retriever (`components/retrievers/langchain.py`).
  - LlamaIndex retriever (`components/retrievers/llamaindex.py`).
- Settings handling: `config/settings.yaml`, profile overrides, and the resolution order in Section 4.8.
- Profile loader and `build_rag()` in `lab/registry.py`.
- Prerequisite checks in `lab/checks.py`: Python version, env keys (values never printed), document path existence, file counts per type, types-to-reader validation, chunk settings validation, and free disk space.
- Ingest state and change detection in `lab/ingest_state.py`: file hashing, incremental ingest, removal of deleted files, and `--rebuild`.
- OS detection in `lab/platform.py`.
- Installer in `lab/installer.py`: environment creation, pip installation, `pip check`, and lock file generation, for Windows, Linux, and macOS.
- `lab/cli.py` with `check`, `generate`, `install`, `ingest`, and `run` commands.
- Ingest report: files loaded, skipped (with reason), failed (with reason), and chunk count.
- Profiles, in priority order:
  1. `profiles/openai-langchain-chroma.yaml`: the first and default profile. LangChain retriever, plain Python orchestrator.
  2. `profiles/openai-llamaindex-chroma.yaml`: LlamaIndex retriever, plain Python orchestrator.
- `config/settings.yaml`, `.env.example`, and `.gitignore`.
- Sample documents in `documents/` for the first run, covering each Phase 1 type.
- A smoke test per profile (`tests/test_profile_<name>.py`) that ingests a test folder set in the profile and answers one question from `eval/questions.jsonl`.
- Reader tests (`tests/test_readers.py`) for each Phase 1 type, including a PDF with no text layer that must be reported as skipped.
- `tests/test_isolation.py`: confirms each profile's environment contains only its own dependency set, that `pip check` passes in each, and that no LangChain packages exist in the LlamaIndex environment or the reverse.
- Setup docs for Windows, Linux, and macOS for the first profile.

Acceptance criteria:

- On a clean machine (Windows, Linux, or macOS) with Python 3.14.x (tested on 3.14.11) and an OpenAI key:
  - `labctl generate openai-langchain-chroma` writes pinned `name==version` entries into `install.pip`, with no unpinned entries and no placeholders.
  - `labctl install openai-langchain-chroma` creates `.venvs/openai-langchain-chroma`, passes `pip check`, and writes `profiles/openai-langchain-chroma.<os>.lock.txt`.
  - `labctl ingest openai-langchain-chroma` loads documents from the resolved path, reports loaded, skipped, and failed files with reasons, and reports the chunk count.
  - `labctl run openai-langchain-chroma` answers a question from the sample documents.
- `labctl generate` and `labctl install` run for `openai-llamaindex-chroma` as well. It gets its own environment and its own `<os>` lock file, and the first profile's environment and lock file are unchanged.
- `labctl install` refuses to run on a profile with no generated pins and tells the user to run `labctl generate` first.
- Changing `documents.path` in a profile changes which files are ingested, with no code edits.
- Changing `chunking.chunk_size` and running `labctl ingest --rebuild` produces a different number of chunks, with no code edits.
- Re-running `labctl ingest` without changes processes no files. Modifying one file re-processes only that file.
- `labctl check` fails with a clear message when the document path does not exist, when `chunk_overlap` is not smaller than `chunk_size`, when a type in `types` has no reader, or when an install.pip entry is unpinned.
- `labctl check` reports a missing key without printing its value.
- Both smoke tests pass, the reader tests pass, and the isolation test passes.
- Removing one profile's environment does not affect the other.

### Phase 2: Retrievers, Vector Databases, and More Document Formats

Scope:

- Haystack retriever adapter (`components/retrievers/haystack.py`).
- Vector store adapters: FAISS (library, no server), Qdrant (local Docker), pgvector (PostgreSQL).
- One profile per new retriever and vector store combination, all using the OpenAI LLM and embedder from Phase 1, so only the retrieval layer changes between runs.
- Additional readers:
  - `.csv` and `.json` (`csv_json.py`): row-based text with header kept per chunk; flattened key-value text.
  - `.html` and `.htm` (`html.py`, via `beautifulsoup4`): visible text only.
  - `.doc` (`office.py`): converted to `.docx` with LibreOffice, then read.
  - `.pptx` (`office.py`, via `python-pptx`): text per slide, slide number in metadata.
  - `.xlsx` (`office.py`, via `openpyxl`): text per sheet, sheet name in metadata.
  - Images (`images.py`): `.png`, `.jpg`, `.jpeg`, `.gif`, `.tiff`, with `image_mode` set to `describe`, `ocr`, or `skip`.
  - Scanned PDF OCR, reusing the `ocr` path.
- `labctl check` verifies LibreOffice (for `.doc`), Tesseract (for `ocr` mode and scanned PDFs), and a vision-capable model (for `describe` mode) when they are required, and prints install steps for the current OS.
- Docs for Docker Desktop setup on Windows and Docker Engine or Desktop setup on Linux and macOS, for Qdrant and pgvector.
- Docs for LibreOffice and Tesseract installation on all three OSes.
- Each new profile gets its own environment, lock file, `pip check`, isolation check, and smoke test, as in Phase 1.

Acceptance criteria:

- Each new profile installs, ingests, and answers the sample question on Windows, Linux, and macOS.
- Changing only the retriever or vector store line in a profile changes the behavior, with no code edits.
- A mixed test folder containing one file of each Phase 2 type is ingested, and every skipped or failed file appears in the ingest report with its reason.
- Image descriptions are generated once per file hash. Re-ingesting an unchanged image makes no model call.

### Phase 3: Evaluation Harness

Scope:

- `eval/questions.jsonl` with questions and expected source documents.
- `eval/run_eval.py` and `labctl evaluate <profile>`.
- Metrics: retrieval hit rate (expected source in top k), answer correctness, latency per question, estimated cost, and ingestion failures per run.
- Chunk sweep: run the same profile at several chunk settings (for example 400/50, 800/120, 1200/200) and report how hit rate, latency, and cost change.
- Pre-run cost estimate and question cap, with confirmation before paid calls.
- Output as a comparison table and saved to `eval/results/<profile>_<chunk_size>_<chunk_overlap>.json`, with the chunk settings and the ingest summary recorded in each file.

Acceptance criteria:

- Running the evaluation on two profiles produces comparable tables using the same questions.
- Running one profile at three chunk settings produces three results, each traceable to its chunk values.

### Phase 4: Orchestrator Variety

Scope:

- LangGraph orchestrator adapter (`components/orchestrators/langgraph.py`) with a grade, rewrite, and generate loop.
- CrewAI orchestrator adapter (`components/orchestrators/crewai.py`), using the RAG retriever as a tool.
- Profiles for LangGraph and CrewAI, combined with the existing retrievers and stores.
- Docs explaining when each orchestrator is appropriate.

Acceptance criteria:

- LangGraph and CrewAI profiles run the same evaluation set and report results in the same format.

### Phase 5: Local Models (Optional)

Scope:

- Ollama LLM and embedding adapters.
- Sentence Transformers embedding adapter.
- Installer support for Ollama model pulls, with a size warning and confirmation before each download.
- Local-model checks: Ollama running, model present.
- Profiles: `ollama-llamaindex-chroma` and a Sentence Transformers variant.

Acceptance criteria:

- A fully local profile runs with no API key and no outbound calls. Local vision models are used for `image_mode: describe` only when declared in the profile.

### Phase 6: Developer Packaging and Dashboard

Scope:

- `pip install .` works on all three platforms and provides the `labctl` command.
- Public `build_rag(profile)` API documented with examples.
- Smoke tests for every profile, runnable with a single command, to catch library API changes early.
- Dashboard (static HTML or a simple Streamlit app) that reads `eval/results/*.json` and plots comparisons, including chunk sweeps.
- Contributor guide explaining how to add a component adapter, a document reader, or a profile.

Acceptance criteria:

- A developer can install the package in a new virtual environment on Windows, Linux, or macOS and build a profile from their own code.

## 7. Low Priority Backlog

These items come after Phase 6 unless the scope changes:

- Additional document readers, each as a separate reader with its own profile option and tests:
  - Email (`.eml`): headers and body.
  - EPUB (`.epub`): chapter text, via `ebooklib`.
  - Notebooks (`.ipynb`): markdown and code cells.
  - Audio and video (`.mp3`, `.wav`, `.mp4`): speech-to-text transcript with timestamps, via Whisper or a transcription API.
  - Archives (`.zip`): unpack, then route each file to its reader.
- Anthropic LLM adapter with Voyage AI embeddings (`anthropic-langgraph-chroma` profile). Model IDs must be taken from the provider's current model list.
- Gemini and Groq profiles for cost and speed comparison.
- Hosted vector store options such as Qdrant Cloud or Pinecone, alongside embedded Chroma.

## 8. Engineering Rules for OpenCode

- Before writing code that uses LangChain, LlamaIndex, Haystack, CrewAI, LangGraph, or any document parser, check the current documentation for import paths and class names. These libraries change often.
- Package versions are set only by labctl generate. Do not write, edit, or hand-pin versions in any profile's install.pip list.
<<<<<<< HEAD
- Never hard-code API keys in code, scripts, tests, or docs. Fetch keys only from environment variables populated by `.env`; tests use fake dummy values only. Delete throwaway probe scripts after use.
=======
>>>>>>> 7296a7a68fc2f6a4f02ebd58f039809bb7c331b3
- A profile with no generated pins is incomplete. Run labctl generate <profile> before labctl install <profile>.
- The Python minor version must be 3.14. Patch versions within 3.14 are accepted.
- Keep each adapter and reader small and implement only the interface it serves.
- Do not add a dependency to the core package if only one profile needs it. Add it to that profile's component choices so labctl generate includes it in that profile's install.pip.
- Developers do not edit install.pip directly. It is regenerated from component choices.
- Every document reader must return text and metadata only. Readers must not call a chat LLM, except the image description path under `image_mode: describe`.
- Every command, path, and setup step must have a Windows, Linux, and macOS form in the docs.
- Do not hard-code path separators. Use `pathlib` in all code.
- Do not hard-code document paths, file types, chunk values, or model names in code. They come from configuration only; adapter constructor defaults are fallbacks that configuration overrides.
- Every profile must have its own environment and lock file. Never share environments between profiles.
- A profile is not complete until `labctl install` passes `pip check` on every OS it claims to support.
- When adding a profile, run the isolation test to confirm it does not conflict with existing profiles.
- The running Python interpreter must be 3.14.x before any `labctl install` or venv creation; the installer and CLI must gate with a non-zero exit and clear message on mismatch (see `lab/checks.py`, `lab/installer.py`).
- Each phase ends with passing smoke tests and an updated README section for the new features.

## 9. Definition of Done (Each Phase)

- All new code is covered by at least one test or smoke test.
- The README and relevant docs are updated for Windows, Linux, and macOS.
- `labctl generate`, `check`, `install`, `ingest`, and `run` work for every profile added in that phase on each supported OS, with Python 3.14.x verified before any venv creation.
- Every new reader has a test that covers a normal file, an empty or unreadable file, and an unsupported file.
- Lock files exist for every profile on every OS it claims to support. When the Python minor version changes, each lock file is replaced as described in Section 4.7.
<<<<<<< HEAD
- No API keys, secrets, document contents, or generated storage appear in the repository or in logs.
- No literal API key appears in any code, script, test, or doc file (verified by `tests/test_no_hardcoded_secrets.py`); keys are read only from environment variables populated by `.env`.
=======
- No API keys, secrets, document contents, or generated storage appear in the repository or in logs.
>>>>>>> 7296a7a68fc2f6a4f02ebd58f039809bb7c331b3
