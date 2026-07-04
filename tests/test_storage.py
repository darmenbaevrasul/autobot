from __future__ import annotations

from kaliya.storage import MEMORY_IDEA, MEMORY_IMPORTANT, MemoryStore, classify_memory_text


def test_memory_store_persists_messages_and_memories(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    message_id = store.add_message(
        chat_id=1,
        user_id=123456789,
        role="user",
        content_type="text",
        text="идея: личный помощник",
    )
    memory_id = store.add_memory(
        kind=MEMORY_IDEA,
        title="личный помощник",
        body="идея: личный помощник",
        chat_id=1,
        user_id=123456789,
        source_message_id=message_id,
    )

    entries = store.list_memories(kind=MEMORY_IDEA)
    turns = store.recent_chat_turns(1, limit=5)

    assert memory_id == entries[0].id
    assert entries[0].title == "личный помощник"
    assert turns[0].text == "идея: личный помощник"
    assert "Ideas:" in store.memory_context(limit_per_kind=3)

    store.update_memory_body(memory_id, "updated idea")
    assert store.list_memories(kind=MEMORY_IDEA)[0].body == "updated idea"

    assert store.mark_memory_status(memory_id, "rejected") is True
    assert store.list_memories(kind=MEMORY_IDEA) == []
    assert "Ideas:" not in store.memory_context(limit_per_kind=3)


def test_classify_memory_text() -> None:
    assert classify_memory_text("идея: бот с памятью") == MEMORY_IDEA
    assert classify_memory_text("важно: мой id") == MEMORY_IMPORTANT
    assert classify_memory_text("https://example.com/video") is None
    assert classify_memory_text("обычный вопрос") is None
