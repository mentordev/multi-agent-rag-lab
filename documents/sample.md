# Vector Stores in the Lab

The default profile uses Chroma as its vector store. Chroma runs
embedded in the same process, so no separate database server is
needed for the first run.

## Profiles

Each profile pins its own Python packages and runs in its own
virtual environment. This matters because LangChain, LlamaIndex, and
other frameworks can require conflicting dependency versions.

## Ingest

Ingest reads files by type: PDF, TXT, Markdown, and DOCX in Phase 1.
Empty files and PDFs without a text layer are skipped with a reason
in the ingest report. Failed files are also reported with a reason.

## Questions

Answers come from retrieved chunks plus the language model. Sources
listed with an answer identify the file each chunk came from.
