from __future__ import annotations

from kaliya.knowledge_graph import KnowledgeGraphStore
from kaliya.memory_extractor import (
    ExtractedEntity,
    ExtractedRelation,
    MemoryExtraction,
    RuleBasedMemoryExtractor,
    build_llm_memory_extraction_prompt,
    merge_memory_extractions,
    parse_llm_memory_extraction,
    save_extraction_to_graph,
)
from kaliya.memory_schema import connect_memory_database, initialize_memory_schema
from kaliya.memory_system import KaliyaMemorySystem


def test_rule_based_extractor_extracts_user_name() -> None:
    extraction = RuleBasedMemoryExtractor().extract("меня зовут Расул")

    assert extraction.should_save is True
    assert any(entity.name == "Расул" for entity in extraction.entities)
    assert any(
        relation.relation_type == "has_name"
        and relation.target_name == "Расул"
        and relation.confidence == 0.95
        for relation in extraction.relations
    )


def test_rule_based_extractor_extracts_kg_memory_decisions() -> None:
    text = (
        "давай начнём с Knowledge Graph, память должна читать SQL чаты, "
        "Markdown и локальные векторы, а Калия сама должна сохранять важное"
    )

    extraction = RuleBasedMemoryExtractor().extract(text)
    relation_pairs = {
        (relation.source_name, relation.relation_type, relation.target_name)
        for relation in extraction.relations
    }

    assert ("Kaliya", "uses", "Knowledge Graph Memory") in relation_pairs
    assert ("Memory System", "indexes", "SQLite Chat History") in relation_pairs
    assert ("Memory System", "indexes", "Markdown Memory") in relation_pairs
    assert ("Memory System", "uses", "Local Vector Embeddings") in relation_pairs
    assert ("Kaliya", "should", "Automatic Memory Saving") in relation_pairs


def test_llm_extraction_prompt_requests_strict_json() -> None:
    prompt = build_llm_memory_extraction_prompt(
        "Расул хочет, чтобы Kaliya помнила проекты.",
        assistant_answer="Сделаю.",
        analysis="",
        max_chars=1000,
    )

    assert "Return ONLY valid JSON" in prompt
    assert "evidence_quote" in prompt
    assert "secret value" in prompt
    assert "Расул хочет" in prompt


def test_llm_extraction_prompt_redacts_secret_values() -> None:
    prompt = build_llm_memory_extraction_prompt(
        "запомни: api_key=sk-SECRETSECRETSECRET",
        assistant_answer="Bearer abcdefghijklmnopqrstuvwxyz",
        analysis="token=123456789:abcdefghijklmnopqrstuvwxyzABCDE",
    )

    assert "api_key=<redacted>" in prompt
    assert "Bearer <redacted>" in prompt
    assert "token=<redacted>" in prompt
    assert "sk-SECRET" not in prompt
    assert "abcdefghijklmnopqrstuvwxyzABCDE" not in prompt


def test_parse_llm_memory_extraction_filters_and_normalizes() -> None:
    extraction = parse_llm_memory_extraction(
        """
        ```json
        {
          "should_save": true,
          "reason": "project preference",
          "entities": [
            {"name": "Rasul", "entity_type": "person", "aliases": ["Расул"], "confidence": 0.9},
            {"name": "too weak", "entity_type": "noise", "confidence": 0.2}
          ],
          "relations": [
            {
              "source_name": "Rasul",
              "source_type": "person",
              "relation_type": "Prefers Local",
              "target_name": "Local Vector Memory",
              "target_type": "feature",
              "fact_text": "Rasul prefers local vector memory.",
              "evidence_quote": "локальный векторный",
              "confidence": 0.82,
              "status": "active"
            },
            {
              "source_name": "Rasul",
              "source_type": "person",
              "relation_type": "maybe",
              "target_name": "guess",
              "target_type": "preference",
              "fact_text": "weak guess",
              "evidence_quote": "guess",
              "confidence": 0.4
            }
          ]
        }
        ```
        """,
        min_confidence=0.7,
        uncertain_confidence=0.55,
    )

    assert extraction.should_save is True
    assert any(entity.name == "Rasul" for entity in extraction.entities)
    assert all(entity.name != "too weak" for entity in extraction.entities)
    assert len(extraction.relations) == 1
    assert extraction.relations[0].relation_type == "prefers_local"
    assert extraction.relations[0].status == "active"


def test_parse_llm_memory_extraction_rejects_secret_like_values() -> None:
    extraction = parse_llm_memory_extraction(
        """
        {
          "should_save": true,
          "reason": "secret",
          "entities": [
            {
              "name": "sk-SECRETSECRETSECRET",
              "entity_type": "credential",
              "confidence": 0.99
            }
          ],
          "relations": [
            {
              "source_name": "Rasul",
              "source_type": "person",
              "relation_type": "uses",
              "target_name": "OpenAI API key",
              "target_type": "credential",
              "fact_text": "api_key=sk-SECRETSECRETSECRET",
              "evidence_quote": "api_key=sk-SECRETSECRETSECRET",
              "confidence": 0.99
            },
            {
              "source_name": "Rasul",
              "source_type": "person",
              "relation_type": "uses",
              "target_name": "Telegram token",
              "target_type": "credential",
              "fact_text": "token=123456789:abcdefghijklmnopqrstuvwxyzABCDE",
              "evidence_quote": "token=123456789:abcdefghijklmnopqrstuvwxyzABCDE",
              "confidence": 0.99
            }
          ]
        }
        """,
    )

    assert extraction.relations == ()
    assert all("SECRET" not in entity.name for entity in extraction.entities)


def test_parse_llm_memory_extraction_marks_mid_confidence_uncertain() -> None:
    extraction = parse_llm_memory_extraction(
        """
        {
          "relations": [
            {
              "source_name": "Пользователь",
              "source_type": "person",
              "relation_type": "wants",
              "target_name": "quiet replies",
              "target_type": "preference",
              "fact_text": "Пользователь возможно хочет короткие ответы.",
              "evidence_quote": "коротко",
              "confidence": 0.6
            }
          ]
        }
        """,
    )

    assert extraction.relations[0].status == "uncertain"


def test_rule_based_extractor_rejects_explicit_secret_memory() -> None:
    extraction = RuleBasedMemoryExtractor().extract(
        "запомни: api_key=sk-SECRETSECRETSECRET"
    )

    assert extraction.relations == ()
    assert all("SECRET" not in entity.name for entity in extraction.entities)


def test_merge_memory_extractions_keeps_highest_confidence() -> None:
    first = MemoryExtraction(
        entities=(ExtractedEntity("Kaliya", "project", confidence=0.8),),
        relations=(
            ExtractedRelation(
                source_name="Kaliya",
                source_type="project",
                relation_type="uses",
                target_name="Memory",
                target_type="feature",
                fact_text="Kaliya uses memory.",
                evidence_quote="memory",
                confidence=0.8,
            ),
        ),
        reason="rule",
    )
    second = MemoryExtraction(
        entities=(ExtractedEntity("Kaliya", "project", aliases=("Калия",), confidence=0.9),),
        relations=(
            ExtractedRelation(
                source_name="Kaliya",
                source_type="project",
                relation_type="uses",
                target_name="Memory",
                target_type="feature",
                fact_text="Kaliya uses memory.",
                evidence_quote="memory",
                confidence=0.9,
            ),
        ),
        reason="llm",
    )

    merged = merge_memory_extractions(first, second)

    assert merged.entities[0].confidence == 0.9
    assert merged.entities[0].aliases == ("Калия",)
    assert len(merged.relations) == 1
    assert merged.relations[0].confidence == 0.9
    assert merged.reason == "rule, llm"


def test_save_extraction_to_graph_persists_evidence(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"
    source_id = _insert_source(database_path)
    graph = KnowledgeGraphStore(database_path)
    extraction = RuleBasedMemoryExtractor().extract("меня зовут Расул")

    saved = save_extraction_to_graph(graph, extraction, source_id=source_id)

    assert len(saved.relations) == 1
    evidence = graph.relation_evidence(saved.relations[0].id)
    assert evidence[0].source_id == source_id
    assert evidence[0].quote == "меня зовут Расул"


def test_memory_system_observe_text_autosaves_graph_facts(tmp_path) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    system = KaliyaMemorySystem(data_dir=tmp_path / "data", markdown_dir=memory_dir)

    result = system.observe_text(
        "давай начнём с Knowledge Graph и локальные векторы для памяти Калии",
        chat_id=1,
        user_id=2,
    )
    stats = system.stats()
    context = system.context_for_query("что мы решили про Knowledge Graph")

    assert result.extraction.should_save is True
    assert stats.relations >= 2
    assert result.source_id is not None
    assert result.episode_id is not None
    assert result.chunk_id is not None
    assert "Knowledge Graph Memory" in context
    assert "Knowledge Graph Memory" in system.export_graph_json()
    assert "digraph KaliyaMemory" in system.export_graph_dot()


def _insert_source(database_path) -> int:
    initialize_memory_schema(database_path)
    with connect_memory_database(database_path) as db:
        return int(
            db.execute(
                """
                insert into memory_sources (
                    source_type, source_key, title, created_at, updated_at, fingerprint
                )
                values ('manual_fact', 'source', 'Source', 'now', 'now', 'source')
                """
            ).lastrowid
        )
