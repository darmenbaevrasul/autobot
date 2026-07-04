from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kaliya.markdown_memory import MARKDOWN_MEMORY_ORDER
from kaliya.memory_schema import connect_memory_database, initialize_memory_schema
from kaliya.storage import one_line
from kaliya.text_safety import contains_secret_like_text

NOISE_TEXTS = {
    "да",
    "ага",
    "ок",
    "оке",
    "окей",
    "понял",
    "поняла",
    "спасибо",
    "пасиб",
    "ясно",
}
MIN_MESSAGE_CHARS = 18
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class MemoryIndexStats:
    sources_seen: int = 0
    sources_indexed: int = 0
    episodes_created: int = 0
    chunks_created: int = 0
    chunks_skipped: int = 0
    obsolete_sources_deleted: int = 0

    def __add__(self, other: MemoryIndexStats) -> MemoryIndexStats:
        return MemoryIndexStats(
            sources_seen=self.sources_seen + other.sources_seen,
            sources_indexed=self.sources_indexed + other.sources_indexed,
            episodes_created=self.episodes_created + other.episodes_created,
            chunks_created=self.chunks_created + other.chunks_created,
            chunks_skipped=self.chunks_skipped + other.chunks_skipped,
            obsolete_sources_deleted=self.obsolete_sources_deleted
            + other.obsolete_sources_deleted,
        )


@dataclass(frozen=True)
class MarkdownSection:
    source_key: str
    title: str
    text: str
    chunk_type: str
    fingerprint: str


def rebuild_memory_index(
    *,
    data_dir: Path,
    markdown_dir: Path,
    include_markdown: bool = True,
    include_sqlite_messages: bool = True,
    include_sqlite_memories: bool = True,
) -> MemoryIndexStats:
    database_path = data_dir / "kaliya.sqlite3"
    initialize_memory_schema(database_path)

    stats = MemoryIndexStats()
    if include_markdown:
        stats += index_markdown_memory(database_path=database_path, markdown_dir=markdown_dir)
    if include_sqlite_messages:
        stats += index_sqlite_messages(database_path=database_path)
    if include_sqlite_memories:
        stats += index_sqlite_memories(database_path=database_path)
    return stats


def index_markdown_memory(*, database_path: Path, markdown_dir: Path) -> MemoryIndexStats:
    initialize_memory_schema(database_path)
    stats = MemoryIndexStats()
    current_keys: set[str] = set()
    now = now_iso()

    with connect_memory_database(database_path) as db:
        for filename in MARKDOWN_MEMORY_ORDER:
            path = markdown_dir / filename
            try:
                text = path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            for section in markdown_sections(filename, text):
                contains_sensitive = contains_secret_like_text(section.title, section.text)
                metadata = {"filename": filename, "contains_sensitive": contains_sensitive}
                current_keys.add(section.source_key)
                source_id, changed = _upsert_source(
                    db,
                    source_type="markdown_section",
                    source_key=section.source_key,
                    title=section.title,
                    path=str(path),
                    chat_id=None,
                    message_id=None,
                    memory_id=None,
                    fingerprint=section.fingerprint,
                    metadata=metadata,
                    now=now,
                )
                stats = _increment(stats, sources_seen=1, sources_indexed=int(changed))
                if not changed:
                    continue

                episode_id = _insert_episode(
                    db,
                    source_id=source_id,
                    episode_type="markdown_section",
                    chat_id=None,
                    user_id=None,
                    role=None,
                    body=section.text,
                    occurred_at=now,
                    now=now,
                    importance=_markdown_importance(section.chunk_type),
                    metadata={**metadata, "title": section.title},
                )
                stats = _increment(stats, episodes_created=1)
                if contains_sensitive:
                    stats = _increment(stats, chunks_skipped=1)
                else:
                    _insert_chunk(
                        db,
                        source_id=source_id,
                        episode_id=episode_id,
                        source_type="markdown_section",
                        chunk_type=section.chunk_type,
                        title=section.title,
                        text=section.text,
                        fingerprint=section.fingerprint,
                        now=now,
                        metadata=metadata,
                    )
                    stats = _increment(stats, chunks_created=1)

        deleted = _delete_obsolete_markdown_sources(db, current_keys)
        stats = _increment(stats, obsolete_sources_deleted=deleted)

    return stats


def index_sqlite_messages(*, database_path: Path) -> MemoryIndexStats:
    initialize_memory_schema(database_path)
    stats = MemoryIndexStats()
    now = now_iso()

    with connect_memory_database(database_path) as db:
        if not _table_exists(db, "messages"):
            return stats
        rows = db.execute(
            """
            select id, chat_id, user_id, role, content_type, text, local_path, created_at
            from messages
            order by id
            """
        ).fetchall()
        for row in rows:
            text = str(row["text"] or "").strip()
            contains_sensitive = contains_secret_like_text(text)
            metadata = {
                "content_type": row["content_type"],
                "local_path": row["local_path"],
                "contains_sensitive": contains_sensitive,
            }
            fingerprint = _fingerprint_json(
                {
                    "id": row["id"],
                    "role": row["role"],
                    "text": text,
                    "local_path": row["local_path"],
                    "created_at": row["created_at"],
                }
            )
            source_id, changed = _upsert_source(
                db,
                source_type="sqlite_message",
                source_key=f"message:{row['id']}",
                title=_message_title(row["role"], text),
                path=row["local_path"],
                chat_id=int(row["chat_id"]),
                message_id=int(row["id"]),
                memory_id=None,
                fingerprint=fingerprint,
                metadata=metadata,
                now=now,
            )
            stats = _increment(stats, sources_seen=1, sources_indexed=int(changed))
            if not changed:
                continue

            episode_id = _insert_episode(
                db,
                source_id=source_id,
                episode_type="sqlite_message",
                chat_id=int(row["chat_id"]),
                user_id=row["user_id"],
                role=row["role"],
                body=text,
                occurred_at=row["created_at"],
                now=now,
                importance=_message_importance(row["role"], text),
                metadata=metadata,
            )
            stats = _increment(stats, episodes_created=1)
            if _should_index_message_text(text):
                _insert_chunk(
                    db,
                    source_id=source_id,
                    episode_id=episode_id,
                    source_type="sqlite_message",
                    chunk_type="message",
                    title=_message_title(row["role"], text),
                    text=text,
                    fingerprint=fingerprint,
                    now=now,
                    metadata=metadata,
                )
                stats = _increment(stats, chunks_created=1)
            else:
                stats = _increment(stats, chunks_skipped=1)

    return stats


def index_sqlite_memories(*, database_path: Path) -> MemoryIndexStats:
    initialize_memory_schema(database_path)
    stats = MemoryIndexStats()
    now = now_iso()

    with connect_memory_database(database_path) as db:
        if not _table_exists(db, "memories"):
            return stats
        rows = db.execute(
            """
            select id, kind, title, body, chat_id, user_id, url, local_path, created_at
            from memories
            order by id
            """
        ).fetchall()
        for row in rows:
            body = str(row["body"] or "").strip()
            contains_sensitive = contains_secret_like_text(row["title"], body)
            metadata = {
                "kind": row["kind"],
                "url": row["url"],
                "local_path": row["local_path"],
                "contains_sensitive": contains_sensitive,
            }
            fingerprint = _fingerprint_json(
                {
                    "id": row["id"],
                    "kind": row["kind"],
                    "title": row["title"],
                    "body": body,
                    "created_at": row["created_at"],
                }
            )
            source_id, changed = _upsert_source(
                db,
                source_type="sqlite_memory",
                source_key=f"memory:{row['id']}",
                title=row["title"],
                path=row["local_path"],
                chat_id=int(row["chat_id"]),
                message_id=None,
                memory_id=int(row["id"]),
                fingerprint=fingerprint,
                metadata=metadata,
                now=now,
            )
            stats = _increment(stats, sources_seen=1, sources_indexed=int(changed))
            if not changed:
                continue

            episode_id = _insert_episode(
                db,
                source_id=source_id,
                episode_type="sqlite_memory",
                chat_id=int(row["chat_id"]),
                user_id=row["user_id"],
                role="memory",
                body=body,
                occurred_at=row["created_at"],
                now=now,
                importance=0.95,
                metadata=metadata,
            )
            stats = _increment(stats, episodes_created=1)
            if contains_sensitive:
                stats = _increment(stats, chunks_skipped=1)
            else:
                _insert_chunk(
                    db,
                    source_id=source_id,
                    episode_id=episode_id,
                    source_type="sqlite_memory",
                    chunk_type=str(row["kind"] or "memory"),
                    title=row["title"],
                    text=body,
                    fingerprint=fingerprint,
                    now=now,
                    metadata=metadata,
                )
                stats = _increment(stats, chunks_created=1)

    return stats


def markdown_sections(filename: str, text: str) -> list[MarkdownSection]:
    if not text.strip():
        return []

    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_title = Path(filename).stem
    current_lines: list[str] = []
    section_index = 0

    for line in lines:
        match = HEADING_RE.match(line)
        if match and current_lines:
            sections.append((current_title, current_lines))
            current_title = match.group(2).strip()
            current_lines = [line]
            section_index += 1
        elif match:
            current_title = match.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_title, current_lines))

    result: list[MarkdownSection] = []
    for index, (title, section_lines) in enumerate(sections or [(Path(filename).stem, lines)]):
        body = "\n".join(section_lines).strip()
        if not body:
            continue
        key_title = _slug(title) or f"section-{index}"
        source_key = f"{filename}#{index}:{key_title}"
        chunk_type = _markdown_chunk_type(filename)
        result.append(
            MarkdownSection(
                source_key=source_key,
                title=title,
                text=body,
                chunk_type=chunk_type,
                fingerprint=_fingerprint_text(body),
            )
        )
    return result


def _upsert_source(
    db: sqlite3.Connection,
    *,
    source_type: str,
    source_key: str,
    title: str,
    path: str | None,
    chat_id: int | None,
    message_id: int | None,
    memory_id: int | None,
    fingerprint: str,
    metadata: dict[str, Any],
    now: str,
) -> tuple[int, bool]:
    row = db.execute(
        """
        select id, fingerprint
        from memory_sources
        where source_type = ? and source_key = ?
        """,
        (source_type, source_key),
    ).fetchone()
    metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)

    if row is not None:
        source_id = int(row["id"])
        if str(row["fingerprint"]) == fingerprint:
            return source_id, False
        _delete_source_children(db, source_id)
        db.execute(
            """
            update memory_sources
            set title = ?, path = ?, chat_id = ?, message_id = ?, memory_id = ?,
                updated_at = ?, fingerprint = ?, metadata_json = ?
            where id = ?
            """,
            (
                one_line(str(title), limit=180),
                path,
                chat_id,
                message_id,
                memory_id,
                now,
                fingerprint,
                metadata_json,
                source_id,
            ),
        )
        return source_id, True

    cursor = db.execute(
        """
        insert into memory_sources (
            source_type, source_key, title, path, chat_id, message_id, memory_id,
            created_at, updated_at, fingerprint, metadata_json
        )
        values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source_type,
            source_key,
            one_line(str(title), limit=180),
            path,
            chat_id,
            message_id,
            memory_id,
            now,
            now,
            fingerprint,
            metadata_json,
        ),
    )
    return int(cursor.lastrowid), True


def _delete_source_children(db: sqlite3.Connection, source_id: int) -> None:
    db.execute("delete from memory_chunks where source_id = ?", (source_id,))
    db.execute("delete from memory_episodes where source_id = ?", (source_id,))


def _insert_episode(
    db: sqlite3.Connection,
    *,
    source_id: int,
    episode_type: str,
    chat_id: int | None,
    user_id: int | None,
    role: str | None,
    body: str,
    occurred_at: str,
    now: str,
    importance: float,
    metadata: dict[str, Any],
) -> int:
    cursor = db.execute(
        """
        insert into memory_episodes (
            source_id, episode_type, chat_id, user_id, role, body,
            occurred_at, ingested_at, importance, metadata_json
        )
        values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source_id,
            episode_type,
            chat_id,
            user_id,
            role,
            body,
            occurred_at,
            now,
            importance,
            json.dumps(metadata, ensure_ascii=False, sort_keys=True),
        ),
    )
    return int(cursor.lastrowid)


def _insert_chunk(
    db: sqlite3.Connection,
    *,
    source_id: int,
    episode_id: int,
    source_type: str,
    chunk_type: str,
    title: str,
    text: str,
    fingerprint: str,
    now: str,
    metadata: dict[str, Any],
) -> int:
    cursor = db.execute(
        """
        insert into memory_chunks (
            source_id, episode_id, source_type, chunk_type, title, text,
            token_estimate, created_at, updated_at, fingerprint, metadata_json
        )
        values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source_id,
            episode_id,
            source_type,
            chunk_type,
            one_line(str(title), limit=180),
            text.strip(),
            _estimate_tokens(text),
            now,
            now,
            fingerprint,
            json.dumps(metadata, ensure_ascii=False, sort_keys=True),
        ),
    )
    return int(cursor.lastrowid)


def _delete_obsolete_markdown_sources(db: sqlite3.Connection, current_keys: set[str]) -> int:
    if not current_keys:
        return 0
    rows = db.execute(
        "select id, source_key from memory_sources where source_type = 'markdown_section'"
    ).fetchall()
    deleted = 0
    for row in rows:
        if str(row["source_key"]) in current_keys:
            continue
        db.execute("delete from memory_sources where id = ?", (row["id"],))
        deleted += 1
    return deleted


def _should_index_message_text(text: str) -> bool:
    clean = one_line(text).lower()
    if not clean:
        return False
    if contains_secret_like_text(clean):
        return False
    if clean in NOISE_TEXTS:
        return False
    return len(clean) >= MIN_MESSAGE_CHARS or "http://" in clean or "https://" in clean


def _message_title(role: str, text: str) -> str:
    prefix = "User" if role == "user" else "Assistant"
    return f"{prefix}: {one_line(text, limit=90) or 'empty message'}"


def _message_importance(role: str, text: str) -> float:
    lowered = text.lower()
    if role == "user" and any(word in lowered for word in ("запомни", "важно", "идея")):
        return 0.9
    if role == "user":
        return 0.45
    return 0.3


def _markdown_chunk_type(filename: str) -> str:
    if filename == "user.md":
        return "profile"
    if filename == "persona.md":
        return "persona"
    if filename == "projects.md":
        return "project"
    if filename == "important.md":
        return "important"
    if filename == "ideas.md":
        return "idea"
    return "conversation"


def _markdown_importance(chunk_type: str) -> float:
    if chunk_type in {"profile", "persona"}:
        return 1.0
    if chunk_type in {"important", "project"}:
        return 0.9
    if chunk_type == "idea":
        return 0.75
    return 0.5


def _table_exists(db: sqlite3.Connection, table_name: str) -> bool:
    row = db.execute(
        "select 1 from sqlite_master where type = 'table' and name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _increment(stats: MemoryIndexStats, **values: int) -> MemoryIndexStats:
    return MemoryIndexStats(
        sources_seen=stats.sources_seen + values.get("sources_seen", 0),
        sources_indexed=stats.sources_indexed + values.get("sources_indexed", 0),
        episodes_created=stats.episodes_created + values.get("episodes_created", 0),
        chunks_created=stats.chunks_created + values.get("chunks_created", 0),
        chunks_skipped=stats.chunks_skipped + values.get("chunks_skipped", 0),
        obsolete_sources_deleted=stats.obsolete_sources_deleted
        + values.get("obsolete_sources_deleted", 0),
    )


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _fingerprint_text(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def _fingerprint_json(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return _fingerprint_text(text)


def _slug(text: str) -> str:
    value = text.strip().lower()
    value = re.sub(r"[^\wа-яё-]+", "-", value, flags=re.IGNORECASE).strip("-")
    return value[:64]


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
