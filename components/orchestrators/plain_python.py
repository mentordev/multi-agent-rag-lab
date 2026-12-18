"""Plain Python orchestrator for Multi-Agent RAG Lab.

Implements the Orchestrator protocol from components/interfaces.py.
Simple question loop that retrieves from vector store and asks LLM for answer.
"""

from components.interfaces import Orchestrator, Retriever, LLM, VectorStore


class PlainPythonOrchestrator(Orchestrator):
    """Simple Python orchestrator for RAG pipeline.

    Coordinates the RAG pipeline: retrieve -> generate answer.
    Used by default in Phase 1 profiles.
    """

    def __init__(self, retriever: Retriever, llm: LLM):
        """Initialize the plain Python orchestrator.

        Args:
            retriever: LangChainRetriever instance
            llm: OpenAILLM instance
        """
        self.retriever = retriever
        self.llm = llm

    def ask(self, question: str) -> dict:
        """Ask a question and return answer with sources.

        Args:
            question: User's question

        Returns:
            Dictionary with 'answer' and 'sources' keys
        """
        # Retrieve relevant chunks
        chunks = self.retriever.retrieve(question)

        # Build context from retrieved chunks
        context = "\n".join([c.get("text", "") for c in chunks])

        # Generate answer using LLM
        prompt = f"""Context:
{context}

Question: {question}

Answer: """
        answer = self.llm.complete(prompt)

        # Build sources metadata
        sources = []
        for c in chunks:
            sources.append({
                "text": c.get("text", "")[:200],
                "metadata": c.get("metadata", {}),
            })

        return {
            "answer": answer,
            "sources": sources,
        }