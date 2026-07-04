from __future__ import annotations

from kaliya.knowledge_graph import KnowledgeGraphStore
from kaliya.memory_retriever import (
    MemoryRetriever,
    format_retrieved_memory,
    fts_query_from_text,
)
from kaliya.memory_schema import connect_memory_database, initialize_memory_schema
from kaliya.vector_memory import DeterministicEmbeddingBackend, VectorMemoryStore


def test_fts_query_from_text_sanitizes_words() -> None:
    assert fts_query_from_text("что мы решили про Kaliya memory?") == (
        '"мы" OR "решили" OR "kaliya" OR "memory"'
    )
    assert fts_query_from_text("и как это?") == ""


def test_memory_retriever_combines_fts_and_vector_results(tmp_path) -> None:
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
    VectorMemoryStore(database_path).embed_missing_chunks(backend)

    result = MemoryRetriever(database_path).retrieve(
        "graph memory",
        embedding_backend=backend,
        top_k=2,
    )

    assert result.chunks[0].chunk_id == graph_chunk
    assert result.chunks[0].channels == ("fts", "vector")
    assert result.chunks[0].score > result.chunks[1].score


def test_memory_retriever_returns_graph_facts_for_matched_entity(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    source_id = _insert_source(database_path)
    graph = KnowledgeGraphStore(database_path)
    user = graph.upsert_entity(canonical_name="Расул", entity_type="person")
    kaliya = graph.upsert_entity(canonical_name="Kaliya", entity_type="project", aliases=["Калия"])
    memory = graph.upsert_entity(canonical_name="Knowledge Graph Memory", entity_type="feature")
    graph.upsert_relation(
        source_entity_id=user.id,
        relation_type="works_on",
        target_entity_id=kaliya.id,
        fact_text="Расул работает над Kaliya.",
        source_id=source_id,
        confidence=0.9,
    )
    graph.upsert_relation(
        source_entity_id=kaliya.id,
        relation_type="needs",
        target_entity_id=memory.id,
        fact_text="Kaliya нужна Knowledge Graph Memory.",
        source_id=source_id,
        confidence=0.9,
    )

    result = MemoryRetriever(database_path).retrieve("что мы делаем с Калия", top_k=5)
    formatted = format_retrieved_memory(result)

    assert [fact.relation.relation_type for fact in result.graph_facts] == [
        "needs",
        "works_on",
    ]
    assert "Graph facts:" in formatted
    assert "Kaliya --needs-> Knowledge Graph Memory" in formatted


def test_memory_retriever_redacts_secret_like_chunk_text(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    _insert_chunk(
        database_path,
        title="Secret note sk-SECRETSECRETSECRET",
        text="api_key=sk-SECRETSECRETSECRET",
        fingerprint="secret",
    )

    result = MemoryRetriever(database_path).retrieve("api_key SECRET", top_k=1)
    formatted = format_retrieved_memory(result)

    assert "api_key=<redacted>" in formatted
    assert "sk-SECRET" not in formatted


def test_memory_retriever_empty_result_formats_to_empty_string(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"

    result = MemoryRetriever(database_path).retrieve("ничего не найдется")

    assert result.chunks == ()
    assert result.graph_facts == ()
    assert format_retrieved_memory(result) == ""


def _insert_source(database_path, *, key: str = "source") -> int:
    initialize_memory_schema(database_path)
    with connect_memory_database(database_path) as db:
        return int(
            db.execute(
                """
                insert into memory_sources (
                    source_type, source_key, title, created_at, updated_at, fingerprint
                )
                values ('manual_fact', ?, 'Source', 'now', 'now', ?)
                """,
                (key, key),
            ).lastrowid
        )


def _insert_chunk(database_path, *, title: str, text: str, fingerprint: str) -> int:
    source_id = _insert_source(database_path, key=f"source-{fingerprint}")
    with connect_memory_database(database_path) as db:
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
