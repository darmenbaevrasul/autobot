from __future__ import annotations

from kaliya.memory_schema import (
    KG_SCHEMA_VERSION,
    connect_memory_database,
    initialize_memory_schema,
    memory_graph_schema_version,
)
from kaliya.storage import MemoryStore


def test_initialize_memory_schema_creates_tables_and_fts(tmp_path) -> None:
    database_path = tmp_path / "kaliya.sqlite3"

    initialize_memory_schema(database_path)

    assert memory_graph_schema_version(database_path) == KG_SCHEMA_VERSION
    with connect_memory_database(database_path) as db:
        source_id = db.execute(
            """
            insert into memory_sources (
                source_type, source_key, title, created_at, updated_at, fingerprint
            )
            values ('manual_fact', 'fact:1', 'Test', 'now', 'now', 'abc')
            """
        ).lastrowid
        db.execute(
            """
            insert into memory_chunks (
                source_id, source_type, chunk_type, title, text,
                created_at, updated_at, fingerprint
            )
            values (?, 'manual_fact', 'important', 'Greeting', 'hello graph memory',
                    'now', 'now', 'chunk-1')
            """,
            (source_id,),
        )
        rows = db.execute(
            """
            select rowid
            from memory_chunks_fts
            where memory_chunks_fts match 'graph'
            """
        ).fetchall()

    assert len(rows) == 1


def test_initialize_memory_schema_is_idempotent_and_preserves_old_messages(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    message_id = store.add_message(
        chat_id=100,
        user_id=200,
        role="user",
        content_type="text",
        text="старый разговор должен остаться",
    )

    initialize_memory_schema(store.database_path)
    initialize_memory_schema(store.database_path)

    with connect_memory_database(store.database_path) as db:
        row = db.execute("select text from messages where id = ?", (message_id,)).fetchone()
        meta = db.execute(
            "select value from schema_meta where key = 'memory_graph_schema_version'"
        ).fetchone()

    assert row["text"] == "старый разговор должен остаться"
    assert meta["value"] == str(KG_SCHEMA_VERSION)
