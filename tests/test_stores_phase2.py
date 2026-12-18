"""Phase 2 store tests: FAISS and Qdrant local adapters (offline)."""
import os
import sys

sys.path.insert(0, os.getcwd())

import pytest

CHUNKS = [
    {"text": "alpha chunk about retrieval", "metadata": {"source": "a.txt"}},
    {"text": "beta chunk about vectors", "metadata": {"source": "b.txt"}},
]


def _exercise_store(store, fake_embedder, reopen):
    vectors = fake_embedder.embed_documents([c["text"] for c in CHUNKS])
    store.add(CHUNKS, vectors)

    hits = store.search(fake_embedder.embed_query("alpha chunk about retrieval"), 2)
    assert hits and hits[0]["text"] == "alpha chunk about retrieval"

    store.delete("a.txt")
    hits = store.search(fake_embedder.embed_query("alpha chunk about retrieval"), 2)
    assert all(h["metadata"].get("source") != "a.txt" for h in hits)

    close = getattr(store, "close", None)
    if close is not None:
        close()
    store = reopen()
    hits = store.search(fake_embedder.embed_query("beta chunk about vectors"), 2)
    assert hits and hits[0]["text"] == "beta chunk about vectors"


def test_faiss_store_add_search_delete(tmp_path, fake_embedder):
    pytest.importorskip("faiss")
    from components.stores.faiss import FaissVectorStore

    def make():
        return FaissVectorStore(collection_name="t", persist_path=str(tmp_path))

    _exercise_store(make(), fake_embedder, make)


def test_qdrant_store_add_search_delete(tmp_path, fake_embedder):
    pytest.importorskip("qdrant_client")
    from components.stores.qdrant import QdrantVectorStore

    def make():
        return QdrantVectorStore(collection_name="t", persist_path=str(tmp_path / "qdb"))

    _exercise_store(make(), fake_embedder, make)
