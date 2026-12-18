from typing import Protocol, runtime_checkable


@runtime_checkable
class Loader(Protocol):
    """Loads documents from a resolved folder, honoring recursive and types.

    Reports loaded and skipped files with reasons.
    Returns a list of Document objects (text plus metadata).
    """

    def load(self, folder: str, recursive: bool, types: list[str]) -> list[dict]:
        """Load documents from the specified folder.

        Args:
            folder: Path to the documents folder (relative to project root or absolute)
            recursive: Whether to include subfolders
            types: List of file extensions to include (e.g., ['.pdf', '.txt'])

        Returns:
            List of dictionaries with 'text' and 'metadata' keys
        """
        ...


@runtime_checkable
class Splitter(Protocol):
    """Splits documents into chunks using chunk_size and chunk_overlap."""

    def split(self, documents: list[dict], chunk_size: int, chunk_overlap: int) -> list[dict]:
        """Split documents into chunks.

        Args:
            documents: List of document dictionaries with 'text' key
            chunk_size: Characters per chunk
            chunk_overlap: Characters shared between neighboring chunks

        Returns:
            List of chunk dictionaries with 'text' and 'metadata' keys
        """
        ...


@runtime_checkable
class Embedder(Protocol):
    """Embeds documents and queries."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors
        """
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text.

        Args:
            text: Query text to embed

        Returns:
            Embedding vector
        """
        ...


@runtime_checkable
class VectorStore(Protocol):
    """Vector store for document retrieval."""

    def add(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        """Add chunks and their vectors to the store.

        Args:
            chunks: List of chunk dictionaries with 'text' and 'metadata' keys
            vectors: List of embedding vectors corresponding to chunks
        """
        ...

    def search(self, vector: list[float], k: int) -> list[dict]:
        """Search for the k nearest vectors.

        Args:
            vector: Query embedding vector
            k: Number of results to return

        Returns:
            List of result dictionaries with 'text' and 'metadata' keys
        """
        ...

    def delete(self, source: str) -> None:
        """Delete chunks associated with a source file.

        Args:
            source: Source file path or identifier
        """
        ...


@runtime_checkable
class Retriever(Protocol):
    """Retrieves relevant document chunks for a question."""

    def retrieve(self, question: str, k: int | None = None) -> list[dict]:
        """Retrieve relevant chunks for a question.

        Args:
            question: User's question
            k: Number of chunks to retrieve (uses default if None)

        Returns:
            List of chunk dictionaries with 'text' and 'metadata' keys
        """
        ...


@runtime_checkable
class LLM(Protocol):
    """Large language model for completion."""

    def complete(self, prompt: str) -> str:
        """Complete a prompt and return text.

        Args:
            prompt: The prompt to complete

        Returns:
            Generated text response
        """
        ...


@runtime_checkable
class Orchestrator(Protocol):
    """Orchestrates the RAG pipeline."""

    def ask(self, question: str) -> dict:
        """Ask a question and return an answer with sources.

        Args:
            question: The user's question

        Returns:
            Dictionary with 'answer' and 'sources' keys
        """
        ...


@runtime_checkable
class Document(Protocol):
    """A document with text and metadata."""

    @property
    def text(self) -> str:
        """Get the extracted plain text."""
        ...

    @property
    def metadata(self) -> dict:
        """Get the metadata (source, type, and where available page, section, or sheet)."""
        ...