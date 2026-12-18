"""FAISS vector store adapter (Phase 2): library index, no server.

Persists the index plus a JSON sidecar (documents, metadata, vectors)
under <persist_path>/<collection_name>/.
"""

import json
from pathlib import Path

from components.interfaces import VectorStore


class FaissVectorStore(VectorStore):
    def __init__(self, collection_name: str = "rag", persist_path: str | None = None):
        import faiss

        self._faiss = faiss
        self.dir = Path(persist_path or "./storage") / collection_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.faiss"
        self.meta_path = self.dir / "entries.json"
        self.entries = []
        self.index = None
        if self.meta_path.exists() and self.index_path.exists():
            self.entries = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.index = faiss.read_index(str(self.index_path))

    def _save(self):
        self._faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(json.dumps(self.entries), encoding="utf-8")

    def add(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        import numpy as np

        if not chunks:
            return
        arr = np.asarray(vectors, dtype="float32")
        if self.index is None:
            self.index = self._faiss.IndexFlatL2(arr.shape[1])
        self.index.add(arr)
        for chunk, vector in zip(chunks, vectors):
            self.entries.append({
                "text": chunk.get("text", ""),
                "metadata": chunk.get("metadata", {}),
                "vector": [float(x) for x in vector],
            })
        self._save()

    def search(self, vector: list[float], k: int) -> list[dict]:
        import numpy as np

        if self.index is None or not self.entries:
            return []
        n = min(k, len(self.entries))
        distances, indices = self.index.search(np.asarray([vector], dtype="float32"), n)
        return [
            {
                "text": self.entries[i]["text"],
                "metadata": self.entries[i]["metadata"],
                "distance": float(distances[0][j]),
            }
            for j, i in enumerate(indices[0]) if i >= 0
        ]

    def delete(self, source: str) -> None:
        import numpy as np

        remaining = [e for e in self.entries if e["metadata"].get("source") != source]
        if len(remaining) == len(self.entries):
            return
        self.entries = remaining
        if remaining:
            self.index = self._faiss.IndexFlatL2(len(remaining[0]["vector"]))
            self.index.add(np.asarray([e["vector"] for e in remaining], dtype="float32"))
            self._save()
        else:
            self.index = None
            for path in (self.index_path, self.meta_path):
                path.unlink(missing_ok=True)
