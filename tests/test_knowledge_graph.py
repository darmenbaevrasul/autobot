from __future__ import annotations

from kaliya.knowledge_graph import KnowledgeGraphStore
from kaliya.memory_schema import connect_memory_database, initialize_memory_schema


def test_knowledge_graph_deduplicates_entities_by_alias(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    graph = KnowledgeGraphStore(database_path)

    first = graph.upsert_entity(
        canonical_name="Rasul",
        entity_type="person",
        aliases=["Расул", "owner"],
    )
    second = graph.upsert_entity(
        canonical_name="Расул",
        entity_type="person",
        aliases=["Rasul"],
        summary="Владелец Kaliya",
    )

    assert second.id == first.id
    assert "Rasul" in second.aliases
    assert "Расул" in second.aliases
    assert graph.find_entity("owner").id == first.id
    assert graph.find_entity("расул").summary == "Владелец Kaliya"


def test_knowledge_graph_relations_keep_evidence_without_duplicates(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    source_id, episode_id, chunk_id = _create_source_episode_chunk(database_path)
    graph = KnowledgeGraphStore(database_path)
    user = graph.upsert_entity(canonical_name="Расул", entity_type="person")
    memory = graph.upsert_entity(canonical_name="Knowledge Graph Memory", entity_type="feature")

    relation = graph.upsert_relation(
        source_entity_id=user.id,
        relation_type="wants",
        target_entity_id=memory.id,
        fact_text="Расул хочет начать память Kaliya с Knowledge Graph.",
        source_id=source_id,
        episode_id=episode_id,
        chunk_id=chunk_id,
        evidence_quote="давай всё ж начнём с Knowledge Graph",
        confidence=0.93,
    )
    duplicate = graph.upsert_relation(
        source_entity_id=user.id,
        relation_type="wants",
        target_entity_id=memory.id,
        fact_text="Расул хочет начать память Kaliya с Knowledge Graph.",
        source_id=source_id,
        episode_id=episode_id,
        chunk_id=chunk_id,
        evidence_quote="давай всё ж начнём с Knowledge Graph",
        confidence=0.8,
    )

    assert duplicate.id == relation.id
    assert duplicate.confidence == 0.93
    evidence = graph.relation_evidence(relation.id)
    assert len(evidence) == 1
    assert evidence[0].quote == "давай всё ж начнём с Knowledge Graph"


def test_knowledge_graph_searches_entities_by_query_and_alias(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    graph = KnowledgeGraphStore(database_path)
    graph.upsert_entity(
        canonical_name="Knowledge Graph Memory",
        entity_type="feature",
        aliases=["KG memory", "граф памяти", "knowledge graph"],
        confidence=0.95,
    )
    graph.upsert_entity(
        canonical_name="SQLite Chat History",
        entity_type="source",
        aliases=["SQL chats", "старые SQL-чаты"],
        confidence=0.9,
    )

    graph_results = graph.search_entities("что помнит knowledge graph", limit=4)
    sql_results = graph.search_entities("старые SQL-чаты", limit=4)

    assert [entity.canonical_name for entity in graph_results] == ["Knowledge Graph Memory"]
    assert [entity.canonical_name for entity in sql_results] == ["SQLite Chat History"]


def test_knowledge_graph_traverses_multi_hop_facts_and_supersedes(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    source_id, episode_id, chunk_id = _create_source_episode_chunk(database_path)
    graph = KnowledgeGraphStore(database_path)
    user = graph.upsert_entity(canonical_name="Расул", entity_type="person")
    kaliya = graph.upsert_entity(canonical_name="Kaliya", entity_type="project")
    memory = graph.upsert_entity(canonical_name="Knowledge Graph Memory", entity_type="feature")

    graph.upsert_relation(
        source_entity_id=user.id,
        relation_type="works_on",
        target_entity_id=kaliya.id,
        fact_text="Расул работает над Kaliya.",
        source_id=source_id,
        episode_id=episode_id,
        chunk_id=chunk_id,
        confidence=0.9,
    )
    relation = graph.upsert_relation(
        source_entity_id=kaliya.id,
        relation_type="needs",
        target_entity_id=memory.id,
        fact_text="Kaliya нужна Knowledge Graph Memory.",
        source_id=source_id,
        episode_id=episode_id,
        chunk_id=chunk_id,
        confidence=0.9,
    )

    facts = graph.facts_near_entity(user.id, hops=2)

    assert [fact.relation.relation_type for fact in facts] == ["works_on", "needs"]
    assert facts[0].depth == 1
    assert facts[1].depth == 2

    graph.supersede_relation(relation.id, valid_to="2026-06-14T00:00:00+00:00")

    active_facts = graph.facts_near_entity(user.id, hops=2)

    assert [fact.relation.relation_type for fact in active_facts] == ["works_on"]


def test_knowledge_graph_marks_relation_rejected(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    source_id, episode_id, chunk_id = _create_source_episode_chunk(database_path)
    graph = KnowledgeGraphStore(database_path)
    user = graph.upsert_entity(canonical_name="Расул", entity_type="person")
    memory = graph.upsert_entity(canonical_name="Knowledge Graph Memory", entity_type="feature")
    relation = graph.upsert_relation(
        source_entity_id=user.id,
        relation_type="wants",
        target_entity_id=memory.id,
        fact_text="Расул хочет Knowledge Graph Memory.",
        source_id=source_id,
        episode_id=episode_id,
        chunk_id=chunk_id,
    )

    changed = graph.mark_relation_status(relation.id, status="rejected")

    assert changed is True
    assert graph.get_relation(relation.id).status == "rejected"
    assert graph.facts_near_entity(user.id, hops=1) == ()


def test_knowledge_graph_lists_relations_by_status(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    source_id, episode_id, chunk_id = _create_source_episode_chunk(database_path)
    graph = KnowledgeGraphStore(database_path)
    user = graph.upsert_entity(canonical_name="Расул", entity_type="person")
    memory = graph.upsert_entity(canonical_name="Knowledge Graph Memory", entity_type="feature")
    relation = graph.upsert_relation(
        source_entity_id=user.id,
        relation_type="wants",
        target_entity_id=memory.id,
        fact_text="Расул возможно хочет Knowledge Graph Memory.",
        source_id=source_id,
        episode_id=episode_id,
        chunk_id=chunk_id,
        status="uncertain",
    )

    uncertain = graph.relations_by_status("uncertain")

    assert [item.id for item in uncertain] == [relation.id]


def test_knowledge_graph_exports_json_and_dot(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    source_id, episode_id, chunk_id = _create_source_episode_chunk(database_path)
    graph = KnowledgeGraphStore(database_path)
    user = graph.upsert_entity(canonical_name="Расул", entity_type="person")
    kaliya = graph.upsert_entity(canonical_name="Kaliya", entity_type="project")
    graph.upsert_relation(
        source_entity_id=user.id,
        relation_type="works_on",
        target_entity_id=kaliya.id,
        fact_text="Расул работает над Kaliya.",
        source_id=source_id,
        episode_id=episode_id,
        chunk_id=chunk_id,
        confidence=0.9,
    )

    exported = graph.export_graph()
    dot = graph.export_dot()

    assert exported["entities"][0]["name"] == "Расул"
    assert exported["relations"] == [
        {
            "id": 1,
            "source": "Расул",
            "type": "works_on",
            "target": "Kaliya",
            "fact": "Расул работает над Kaliya.",
            "confidence": 0.9,
            "status": "active",
        }
    ]
    assert "digraph KaliyaMemory" in dot
    assert 'label="works_on"' in dot


def _create_source_episode_chunk(database_path):
    initialize_memory_schema(database_path)
    with connect_memory_database(database_path) as db:
        source_id = db.execute(
            """
            insert into memory_sources (
                source_type, source_key, title, created_at, updated_at, fingerprint
            )
            values ('sqlite_message', 'message:1', 'Memory talk', 'now', 'now', 'source')
            """
        ).lastrowid
        episode_id = db.execute(
            """
            insert into memory_episodes (
                source_id, episode_type, body, occurred_at, ingested_at
            )
            values (?, 'sqlite_message', 'давай всё ж начнём с Knowledge Graph',
                    'now', 'now')
            """,
            (source_id,),
        ).lastrowid
        chunk_id = db.execute(
            """
            insert into memory_chunks (
                source_id, episode_id, source_type, chunk_type, title, text,
                created_at, updated_at, fingerprint
            )
            values (?, ?, 'sqlite_message', 'message', 'Memory talk',
                    'давай всё ж начнём с Knowledge Graph', 'now', 'now', 'chunk')
            """,
            (source_id, episode_id),
        ).lastrowid
    return int(source_id), int(episode_id), int(chunk_id)
