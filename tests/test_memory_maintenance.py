from __future__ import annotations

from kaliya.knowledge_graph import KnowledgeGraphStore
from kaliya.memory_maintenance import (
    build_memory_maintenance_report,
    format_memory_maintenance_report,
)
from kaliya.memory_schema import connect_memory_database, initialize_memory_schema


def test_memory_maintenance_reports_health_issues(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    initialize_memory_schema(database_path)
    graph = KnowledgeGraphStore(database_path)
    user = graph.upsert_entity(
        canonical_name="Пользователь",
        entity_type="person",
        aliases=["owner"],
    )
    project = graph.upsert_entity(
        canonical_name="Owner Project",
        entity_type="project",
        aliases=["owner"],
    )
    memory = graph.upsert_entity(canonical_name="Memory System", entity_type="feature")
    graph.upsert_relation(
        source_entity_id=user.id,
        relation_type="wants",
        target_entity_id=memory.id,
        fact_text="Пользователь хочет систему памяти.",
    )
    graph.upsert_relation(
        source_entity_id=user.id,
        relation_type="wants",
        target_entity_id=memory.id,
        fact_text="Пользователь хочет графовую память.",
    )
    graph.upsert_relation(
        source_entity_id=project.id,
        relation_type="needs",
        target_entity_id=memory.id,
        fact_text="Owner Project needs memory.",
        status="uncertain",
    )
    _insert_source_without_chunks(database_path)
    _insert_chunk_without_embedding(database_path)

    report = build_memory_maintenance_report(database_path)
    codes = {issue.code for issue in report.issues}
    text = format_memory_maintenance_report(report)

    assert report.stats["entities"] == 3
    assert report.stats["uncertain_relations"] == 1
    assert "relations_without_evidence" in codes
    assert "duplicate_entity_aliases" in codes
    assert "duplicate_relation_groups" in codes
    assert "chunks_without_embeddings" in codes
    assert "sources_without_chunks" in codes
    assert "uncertain_relations_need_review" in codes
    assert "KG maintenance report:" in text
    assert "duplicate_entity_aliases" in text


def test_memory_maintenance_report_can_be_clean(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    initialize_memory_schema(database_path)

    report = build_memory_maintenance_report(database_path)
    text = format_memory_maintenance_report(report)

    assert report.issues == ()
    assert "- none" in text


def _insert_source_without_chunks(database_path) -> None:
    with connect_memory_database(database_path) as db:
        db.execute(
            """
            insert into memory_sources (
                source_type, source_key, title, created_at, updated_at, fingerprint
            )
            values ('manual', 'empty', 'Empty source', 'now', 'now', 'empty')
            """
        )


def _insert_chunk_without_embedding(database_path) -> None:
    with connect_memory_database(database_path) as db:
        source_id = db.execute(
            """
            insert into memory_sources (
                source_type, source_key, title, created_at, updated_at, fingerprint
            )
            values ('manual', 'chunk', 'Chunk source', 'now', 'now', 'chunk-source')
            """
        ).lastrowid
        db.execute(
            """
            insert into memory_chunks (
                source_id, source_type, chunk_type, title, text,
                created_at, updated_at, fingerprint
            )
            values (?, 'manual', 'note', 'Chunk', 'needs embedding',
                    'now', 'now', 'chunk')
            """,
            (source_id,),
        )
