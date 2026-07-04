from __future__ import annotations

import pytest

from kaliya.memory_schema import connect_memory_database, initialize_memory_schema
from kaliya.vector_memory import (
    DeterministicEmbeddingBackend,
    VectorMemoryStore,
    cosine_similarity,
    normalize_vector,
    pack_vector,
    unpack_vector,
)


def test_vector_pack_unpack_and_cosine_similarity() -> None:
    vector = normalize_vector([3.0, 4.0, 0.0])
    restored = unpack_vector(pack_vector(vector))

    assert restored == pytest.approx(vector)
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_vector_memory_embeds_missing_chunks_and_searches(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    graph_chunk = _insert_chunk(
        database_path,
        title="Knowledge Graph Memory",
        text="graph memory relations entities evidence",
        fingerprint="graph",
    )
    _insert_chunk(
        database_path,
        title="Image generation",
        text="draw picture photo style",
        fingerprint="image",
    )
    backend = DeterministicEmbeddingBackend(dim=32)
    store = VectorMemoryStore(database_path)

    embedded = store.embed_missing_chunks(backend, batch_size=1)
    embedded_again = store.embed_missing_chunks(backend)
    results = store.search("graph memory", backend, limit=2)

    assert embedded == 2
    assert embedded_again == 0
    assert results[0].chunk_id == graph_chunk
    assert results[0].score > results[1].score


def test_vector_memory_reembeds_when_model_changes(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    chunk_id = _insert_chunk(
        database_path,
        title="Kaliya project",
        text="telegram assistant codex memory",
        fingerprint="kaliya",
    )
    first = DeterministicEmbeddingBackend(model="test-a", dim=8)
    second = DeterministicEmbeddingBackend(model="test-b", dim=8)
    store = VectorMemoryStore(database_path)

    assert store.embed_missing_chunks(first) == 1
    assert store.embed_missing_chunks(second) == 1

    with connect_memory_database(database_path) as db:
        row = db.execute(
            "select model from memory_embeddings where chunk_id = ?",
            (chunk_id,),
        ).fetchone()

    assert row["model"] == "test-b"


def test_vector_memory_rejects_bad_batch_size(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    store = VectorMemoryStore(database_path)

    with pytest.raises(ValueError):
        store.embed_missing_chunks(DeterministicEmbeddingBackend(), batch_size=0)


def _insert_chunk(database_path, *, title: str, text: str, fingerprint: str) -> int:
    initialize_memory_schema(database_path)
    with connect_memory_database(database_path) as db:
        source_id = db.execute(
            """
            insert into memory_sources (
                source_type, source_key, title, created_at, updated_at, fingerprint
            )
            values ('manual_fact', ?, ?, 'now', 'now', ?)
            """,
            (fingerprint, title, f"source-{fingerprint}"),
        ).lastrowid
        chunk_id = db.execute(
            """
            insert into memory_chunks (
                source_id, source_type, chunk_type, title, text,
                created_at, updated_at, fingerprint
            )
            values (?, 'manual_fact', 'important', ?, ?, 'now', 'now', ?)
            """,
            (source_id, title, text, fingerprint),
        ).lastrowid
    return int(chunk_id)
