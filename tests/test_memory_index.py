from __future__ import annotations

from pathlib import Path

from kaliya.memory_index import markdown_sections, rebuild_memory_index
from kaliya.memory_schema import connect_memory_database
from kaliya.storage import MEMORY_IDEA, MEMORY_IMPORTANT, MemoryStore


def test_markdown_sections_split_by_headings() -> None:
    sections = markdown_sections(
        "projects.md",
        "# Projects\n\nIntro\n\n## Kaliya\n\nMemory graph plan\n\n## Other\n\nLater",
    )

    assert [section.title for section in sections] == ["Projects", "Kaliya", "Other"]
    assert sections[1].chunk_type == "project"
    assert "Memory graph plan" in sections[1].text


def test_rebuild_memory_index_imports_markdown_sql_messages_and_memories(tmp_path) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "persona.md").write_text("# Persona\n\nKaliya style", encoding="utf-8")
    (memory_dir / "user.md").write_text("# User\n\n- Имя владельца: Расул.", encoding="utf-8")
    (memory_dir / "projects.md").write_text(
        "# Projects\n\n## Kaliya\n\nKnowledge Graph Memory",
        encoding="utf-8",
    )
    for name in ("conversation.md", "important.md", "ideas.md"):
        (memory_dir / name).write_text(f"# {Path(name).stem}\n", encoding="utf-8")

    store = MemoryStore(tmp_path / "data")
    store.add_message(
        chat_id=1,
        user_id=2,
        role="user",
        content_type="text",
        text="ок",
    )
    store.add_message(
        chat_id=1,
        user_id=2,
        role="user",
        content_type="text",
        text="надо сделать Knowledge Graph память для Калии",
    )
    store.add_memory(
        kind=MEMORY_IMPORTANT,
        title="Memory plan",
        body="Калия должна помнить старые SQL-чаты и Markdown память.",
        chat_id=1,
        user_id=2,
    )
    store.add_memory(
        kind=MEMORY_IDEA,
        title="Graph export",
        body="Сделать JSON и DOT экспорт графа памяти.",
        chat_id=1,
        user_id=2,
    )

    first = rebuild_memory_index(data_dir=store.data_dir, markdown_dir=memory_dir)
    second = rebuild_memory_index(data_dir=store.data_dir, markdown_dir=memory_dir)

    assert first.sources_seen == 11
    assert first.chunks_created == 10
    assert first.chunks_skipped == 1
    assert second.sources_indexed == 0
    assert second.chunks_created == 0

    with connect_memory_database(store.database_path) as db:
        source_count = db.execute("select count(*) as count from memory_sources").fetchone()
        chunk_count = db.execute("select count(*) as count from memory_chunks").fetchone()
        fts_rows = db.execute(
            """
            select rowid
            from memory_chunks_fts
            where memory_chunks_fts match 'Knowledge'
            """
        ).fetchall()
        noise_source = db.execute(
            """
            select id
            from memory_sources
            where source_type = 'sqlite_message' and title like 'User: ок%'
            """
        ).fetchone()

    assert source_count["count"] == 11
    assert chunk_count["count"] == 10
    assert len(fts_rows) >= 1
    assert noise_source is not None


def test_rebuild_memory_index_skips_secret_like_chunks(tmp_path) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    store = MemoryStore(tmp_path / "data")
    store.add_message(
        chat_id=1,
        user_id=2,
        role="user",
        content_type="text",
        text="api_key=sk-SECRETSECRETSECRET",
    )
    store.add_memory(
        kind=MEMORY_IMPORTANT,
        title="Secret",
        body="token=123456789:abcdefghijklmnopqrstuvwxyzABCDE",
        chat_id=1,
        user_id=2,
    )

    stats = rebuild_memory_index(
        data_dir=store.data_dir,
        markdown_dir=memory_dir,
        include_markdown=False,
    )

    with connect_memory_database(store.database_path) as db:
        chunk_count = db.execute("select count(*) as count from memory_chunks").fetchone()
        sensitive_sources = db.execute(
            """
            select count(*) as count
            from memory_sources
            where metadata_json like '%contains_sensitive%'
            """
        ).fetchone()
        fts_rows = db.execute(
            """
            select rowid
            from memory_chunks_fts
            where memory_chunks_fts match 'SECRET'
            """
        ).fetchall()

    assert stats.sources_seen == 2
    assert stats.episodes_created == 2
    assert stats.chunks_created == 0
    assert stats.chunks_skipped == 2
    assert chunk_count["count"] == 0
    assert sensitive_sources["count"] == 2
    assert fts_rows == []


def test_rebuild_memory_index_updates_changed_markdown_without_duplicates(tmp_path) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    for name in (
        "persona.md",
        "user.md",
        "projects.md",
        "conversation.md",
        "important.md",
        "ideas.md",
    ):
        (memory_dir / name).write_text(f"# {name}\n\nold", encoding="utf-8")

    store = MemoryStore(tmp_path / "data")
    rebuild_memory_index(
        data_dir=store.data_dir,
        markdown_dir=memory_dir,
        include_sqlite_messages=False,
        include_sqlite_memories=False,
    )
    (memory_dir / "projects.md").write_text("# projects.md\n\nnew graph plan", encoding="utf-8")
    stats = rebuild_memory_index(
        data_dir=store.data_dir,
        markdown_dir=memory_dir,
        include_sqlite_messages=False,
        include_sqlite_memories=False,
    )

    with connect_memory_database(store.database_path) as db:
        chunks = db.execute(
            """
            select text
            from memory_chunks
            where source_type = 'markdown_section' and title = 'projects.md'
            """
        ).fetchall()

    assert stats.sources_indexed == 1
    assert [row["text"] for row in chunks] == ["# projects.md\n\nnew graph plan"]
