from __future__ import annotations

from pathlib import Path

from kaliya.memory_extractor import ExtractedRelation, MemoryExtraction
from kaliya.memory_system import KaliyaMemorySystem
from kaliya.storage import MEMORY_IMPORTANT, MemoryStore
from kaliya.vector_memory import DeterministicEmbeddingBackend


def test_memory_system_rebuild_stats_and_context(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    store.add_message(
        chat_id=1,
        user_id=2,
        role="user",
        content_type="text",
        text="надо сделать graph memory для Калии",
    )
    store.add_memory(
        kind=MEMORY_IMPORTANT,
        title="KG memory",
        body="Калия должна искать старые SQL-чаты и Markdown память.",
        chat_id=1,
        user_id=2,
    )
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)
    backend = DeterministicEmbeddingBackend(dim=32)

    result = system.rebuild(embedding_backend=backend)
    stats = system.stats()
    context = system.context_for_query(
        "graph memory SQL чаты",
        embedding_backend=backend,
        max_chars=2000,
    )

    assert result.index.sources_seen == 9
    assert result.embeddings_created == stats.chunks
    assert stats.sources == 9
    assert stats.chunks == 9
    assert stats.embeddings == stats.chunks
    assert "Relevant memory:" in context
    assert "graph memory" in context.lower()


def test_memory_system_rebuild_without_embedding_backend_does_not_embed(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)

    result = system.rebuild()
    stats = system.stats()

    assert result.embeddings_created == 0
    assert stats.embeddings == 0
    assert stats.chunks == 7


def test_memory_system_embeds_missing_after_observe(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)
    backend = DeterministicEmbeddingBackend(dim=24)

    system.observe_text("Калия должна помнить локальный векторный Knowledge Graph.")
    embedded = system.embed_missing(backend, embedding_batch_size=2)
    embedded_again = system.embed_missing(backend)
    stats = system.stats()

    assert embedded == 1
    assert embedded_again == 0
    assert stats.embeddings == 1


def test_memory_system_observe_sensitive_text_skips_retrievable_chunk(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)

    result = system.observe_text("запомни: api_key=sk-SECRETSECRETSECRET")
    stats = system.stats()
    source_text = system.inspect_item("source", result.source_id or 0)
    episode_text = system.inspect_item("episode", result.episode_id or 0)

    assert result.chunk_id is None
    assert stats.sources == 1
    assert stats.episodes == 1
    assert stats.chunks == 0
    assert system.context_for_query("api_key SECRET") == ""
    assert "contains_sensitive" in source_text
    assert "api_key=<redacted>" in episode_text
    assert "sk-SECRET" not in source_text
    assert "sk-SECRET" not in episode_text


def test_memory_system_graph_context_for_query(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)

    system.observe_text(
        "Калия должна помнить Knowledge Graph, старые SQL-чаты и Markdown memory."
    )
    text = system.graph_context_for_query("Knowledge Graph SQL", hops=3, max_chars=3000)

    assert "Knowledge Graph:" in text
    assert "Entities:" in text
    assert "Relations:" in text
    assert "Knowledge Graph Memory" in text
    assert "SQLite Chat History" in text


def test_memory_system_inspects_graph_items(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)

    observation = system.observe_text("Калия должна помнить Knowledge Graph и SQL чаты.")
    graph_result = system.graph_for_query("Knowledge Graph", hops=2)
    entity_id = graph_result.entities[0].id
    relation_id = graph_result.facts[0].relation.id

    source_text = system.inspect_item("source", observation.source_id or 0)
    episode_text = system.inspect_item("episode", observation.episode_id or 0)
    chunk_text = system.inspect_item("chunk", observation.chunk_id or 0)
    entity_text = system.inspect_item("entity", entity_id)
    relation_text = system.inspect_item("relation", relation_id)

    assert "Memory inspect: source" in source_text
    assert "episodes: 1" in source_text
    assert "Memory inspect: episode" in episode_text
    assert "Memory inspect: chunk" in chunk_text
    assert "Knowledge Graph" in chunk_text
    assert "Memory inspect: entity" in entity_text
    assert "Active relations:" in entity_text
    assert "Memory inspect: relation" in relation_text
    assert "Evidence:" in relation_text


def test_memory_system_inspects_memory_and_redacts_secrets(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    message_id = store.add_message(
        chat_id=1,
        user_id=2,
        role="user",
        content_type="text",
        text="token=123456789:abcdefghijklmnopqrstuvwxyzABCDE",
    )
    memory_id = store.add_memory(
        kind=MEMORY_IMPORTANT,
        title="Secret marker",
        body="api_key=sk-SECRETSECRETSECRET and useful fact",
        chat_id=1,
        user_id=2,
        source_message_id=message_id,
    )
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)

    memory_text = system.inspect_item("memory", memory_id)
    message_text = system.inspect_item("message", message_id)

    assert "Memory inspect: memory" in memory_text
    assert f"source_message_id: {message_id}" in memory_text
    assert "api_key=<redacted>" in memory_text
    assert "sk-SECRET" not in memory_text
    assert "Memory inspect: message" in message_text
    assert "token=<redacted>" in message_text
    assert "abcdefghijklmnopqrstuvwxyz" not in message_text


def test_memory_system_forgets_relation_softly(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)
    system.observe_text("Калия должна помнить Knowledge Graph и SQL чаты.")
    relation_id = system.graph_for_query("Knowledge Graph").facts[0].relation.id

    result = system.forget_item("relation", relation_id)

    assert result.changed is True
    assert "rejected" in result.message
    assert "status: rejected" in system.inspect_item("relation", relation_id)
    graph_text = system.graph_context_for_query("Knowledge Graph")
    assert "Knowledge Graph:" in graph_text
    assert "Relations:" not in graph_text


def test_memory_system_lists_forget_candidates_without_mutating(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)
    system.observe_text("Калия должна помнить Knowledge Graph и SQL чаты.")
    relation_id = system.graph_for_query("Knowledge Graph").facts[0].relation.id

    text = system.forget_candidates_text("Knowledge Graph")

    assert "Forget candidates:" in text
    assert "No changes made" in text
    assert f"relation #{relation_id}" in text
    assert "/memory inspect relation ID" in text
    assert "/memory forget relation ID" in text
    assert "status: active" in system.inspect_item("relation", relation_id)


def test_memory_system_forgets_legacy_memory_softly(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    memory_id = store.add_memory(
        kind=MEMORY_IMPORTANT,
        title="Old fact",
        body="old fact body",
        chat_id=1,
        user_id=2,
    )
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)

    result = system.forget_item("memory", memory_id)

    assert result.changed is True
    assert "rejected" in result.message
    assert "status: rejected" in system.inspect_item("memory", memory_id)
    assert store.list_memories(kind=MEMORY_IMPORTANT) == []


def test_memory_system_reviews_and_confirms_uncertain_relation(tmp_path) -> None:
    memory_dir = _create_memory_files(tmp_path)
    store = MemoryStore(tmp_path / "data")
    system = KaliyaMemorySystem(data_dir=store.data_dir, markdown_dir=memory_dir)
    system.observe_text(
        "коротко",
        extra_extraction=MemoryExtraction(
            relations=(
                ExtractedRelation(
                    source_name="Пользователь",
                    source_type="person",
                    relation_type="wants",
                    target_name="quiet replies",
                    target_type="preference",
                    fact_text="Пользователь возможно хочет короткие ответы.",
                    evidence_quote="коротко",
                    confidence=0.6,
                    status="uncertain",
                ),
            )
        ),
    )
    relation_id = system._graph.relations_by_status("uncertain")[0].id

    review_text = system.review_uncertain_text()
    result = system.confirm_item("relation", relation_id)

    assert f"relation #{relation_id}" in review_text
    assert "/memory confirm relation ID" in review_text
    assert result.changed is True
    assert "active" in result.message
    assert "status: active" in system.inspect_item("relation", relation_id)
    assert "нет uncertain facts" in system.review_uncertain_text()


def _create_memory_files(tmp_path) -> Path:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "persona.md").write_text("# Persona\n\nKaliya style", encoding="utf-8")
    (memory_dir / "user.md").write_text("# User\n\n- Имя владельца: Расул.", encoding="utf-8")
    (memory_dir / "projects.md").write_text(
        "# Projects\n\n## Kaliya\n\nKnowledge Graph Memory",
        encoding="utf-8",
    )
    for name in ("conversation.md", "important.md", "ideas.md"):
        (memory_dir / name).write_text(f"# {Path(name).stem}\n\nempty", encoding="utf-8")
    return memory_dir
