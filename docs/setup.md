# Setup Guide: Multi-Agent RAG Lab

This guide covers setup for the **openai-langchain-chroma** profile on all three platforms. Python 3.14.x is required; setup aborts on any other minor version before anything is created.

## Prerequisites

- Python 3.14.x (3.14.11 tested): Windows `py -3.14`, Linux/macOS `python3.14`. Verify with `py -3.14 --version` or `python3.14 --version`.
- OpenAI API key (`OPENAI_API_KEY`) in `.env` at the project root:

```dotenv
OPENAI_API_KEY=sk-...
```

- Git (optional, for cloning/repo operations)

Do not use bare `py`, `python`, or `python3`: they may resolve to another Python version and setup will abort.

## Windows (PowerShell)

```powershell
# 1. Clone / open the project
git clone <repo-url>
cd multi-agent-rag-lab

# 2. Verify Python version and profile
py -3.14 --version
py -3.14 -m lab.cli check openai-langchain-chroma

# 3. Generate pinned packages, then install
py -3.14 -m lab.cli generate openai-langchain-chroma
py -3.14 -m lab.cli install openai-langchain-chroma

# 4. Activate the profile environment
.venvs\openai-langchain-chroma\Scripts\Activate.ps1

# 5. Ingest and run with the environment Python
python -m lab.cli ingest openai-langchain-chroma
python -m lab.cli run openai-langchain-chroma
```

## Linux (Ubuntu/Debian)

```bash
# 1. Clone / open the project
git clone <repo-url>
cd multi-agent-rag-lab

# 2. Verify Python version and profile
python3.14 --version
python3.14 -m lab.cli check openai-langchain-chroma

# 3. Generate pinned packages, then install
python3.14 -m lab.cli generate openai-langchain-chroma
python3.14 -m lab.cli install openai-langchain-chroma

# 4. Activate the profile environment
source .venvs/openai-langchain-chroma/bin/activate

# 5. Ingest and run with the environment Python
python -m lab.cli ingest openai-langchain-chroma
python -m lab.cli run openai-langchain-chroma
```

## macOS

```bash
# 1. Clone / open the project
git clone <repo-url>
cd multi-agent-rag-lab

# 2. Verify Python version and profile
python3.14 --version
python3.14 -m lab.cli check openai-langchain-chroma

# 3. Generate pinned packages, then install
python3.14 -m lab.cli generate openai-langchain-chroma
python3.14 -m lab.cli install openai-langchain-chroma

# 4. Activate the profile environment
source .venvs/openai-langchain-chroma/bin/activate

# 5. Ingest and run with the environment Python
python -m lab.cli ingest openai-langchain-chroma
python -m lab.cli run openai-langchain-chroma
```

## What Each Command Does

| Command | Description |
|---|---|
| `labctl generate <profile>` | Resolves component-choice packages on the configured index (default PyPI), requires a Python 3.14 wheel for Windows, Linux, and macOS, and writes pinned `name==version` entries to `install.pip`. |
| `labctl check <profile>` | Validates Python version, environment keys, document paths and file counts, chunk settings, generated pins, and required component files. Reports missing items without printing key values. |
| `labctl install <profile>` | Creates an isolated virtual environment (`.venvs/<profile>`), installs the profile's pinned packages only, runs `pip check`, and writes `profiles/<profile>.<os>.lock.txt`. Refuses profiles without generated pins. |
| `labctl ingest <profile>` | Discovers documents from the profile's `documents.path`, reads them with registered readers, splits into chunks, embeds them, and stores in the vector store. Reports loaded/skipped/failed counts and chunk total. |
| `labctl run <profile>` | Builds the RAG components and starts an interactive question loop. Send an empty line to stop. |

## Troubleshooting

- **`labctl check` fails with "Missing required env keys: OPENAI_API_KEY"**: Ensure `OPENAI_API_KEY` is set in `.env` or the OS environment.
- **`labctl check` fails with "Documents path does not exist"**: Create the `documents/` folder and add sample files, or adjust `documents.path` in the profile.
- **`labctl check` fails on install.pip**: Run `labctl generate <profile>` on Python 3.14 to write pinned versions, then re-check.
- **`pip check` reports conflicts**: The installer creates separate venvs per profile to avoid dependency conflicts (LangChain, LlamaIndex, CrewAI have conflicting packages).
- **`labctl ingest` loads 0 files**: Verify the `documents.path` exists and contains files with extensions listed in the profile's `types`.
