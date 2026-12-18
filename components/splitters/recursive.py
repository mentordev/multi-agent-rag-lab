"""Recursive splitter using chunk_size and chunk_overlap (Phase 1)."""

from typing import List, Dict


def split(documents: List[Dict], chunk_size: int, chunk_overlap: int) -> List[Dict]:
    """Split documents into overlapping chunks.

    Args:
        documents: List of document dictionaries with 'text' key
        chunk_size: Characters per chunk
        chunk_overlap: Characters shared between neighboring chunks

    Returns:
        List of chunk dictionaries with 'text' and 'metadata' keys
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks = []
    for doc in documents:
        text = doc.get("text", "")
        metadata = doc.get("metadata", {})

        if not text.strip():
            continue

        # Simple character-based splitting
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            chunks.append({
                "text": chunk_text,
                "metadata": dict(metadata,
                    chunk_index=len(chunks),
                    start_pos=start,
                    end_pos=min(end, len(text)),
                ),
            })

            start = end - chunk_overlap
            if start < 0:
                start = 0
            if start >= len(text):
                break

    return chunks