from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from kaliya.ai import ChatTurn

MEMORY_IMPORTANT = "important"
MEMORY_IDEA = "idea"
MEMORY_KINDS = {MEMORY_IMPORTANT, MEMORY_IDEA}
URL_RE = re.compile(r"https?://[^\s<>()]+", re.IGNORECASE)


@dataclass(frozen=True)
class StoredMessage:
    id: int
    chat_id: int
    user_id: int | None
    role: str
    content_type: str
    text: str
    file_id: str | None
    file_unique_id: str | None
    local_path: str | None
    created_at: str


@dataclass(frozen=True)
class MemoryEntry:
    id: int
    kind: str
    status: str
    title: str
    body: str
    source_message_id: int | None
    url: str | None
    local_path: str | None
    created_at: str


class MemoryStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.media_dir = data_dir / "media"
        self.database_path = data_dir / "kaliya.sqlite3"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def add_message(
        self,
        *,
        chat_id: int,
        user_id: int | None,
        role: str,
        content_type: str,
        text: str,
        telegram_message_id: int | None = None,
        file_id: str | None = None,
        file_unique_id: str | None = None,
        local_path: str | None = None,
    ) -> int:
        with self._connect() as db:
            cursor = db.execute(
                """
                insert into messages (
                    chat_id, user_id, role, content_type, text, telegram_message_id,
                    file_id, file_unique_id, local_path, created_at
                )
                values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chat_id,
                    user_id,
                    role,
                    content_type,
                    text,
                    telegram_message_id,
                    file_id,
                    file_unique_id,
                    local_path,
                    now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def add_memory(
        self,
        *,
        kind: str,
        title: str,
        body: str,
        chat_id: int,
        user_id: int | None,
        source_message_id: int | None = None,
        url: str | None = None,
        local_path: str | None = None,
    ) -> int:
        if kind not in MEMORY_KINDS:
            raise ValueError(f"Unsupported memory kind: {kind}")

        clean_title = title.strip()[:180] or default_memory_title(kind)
        clean_body = body.strip()
        with self._connect() as db:
            cursor = db.execute(
                """
                insert into memories (
                    kind, title, body, chat_id, user_id, source_message_id,
                    url, local_path, created_at, updated_at
                )
                values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    kind,
                    clean_title,
                    clean_body,
                    chat_id,
                    user_id,
                    source_message_id,
                    url,
                    local_path,
                    now_iso(),
                    now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def update_memory_body(self, memory_id: int, body: str) -> None:
        with self._connect() as db:
            db.execute(
                """
                update memories
                set body = ?, updated_at = ?
                where id = ?
                """,
                (body.strip(), now_iso(), memory_id),
            )

    def mark_memory_status(self, memory_id: int, status: str) -> bool:
        clean_status = status.strip().lower()
        if clean_status not in {"active", "rejected", "superseded", "archived"}:
            raise ValueError("Unsupported memory status")
        with self._connect() as db:
            cursor = db.execute(
                """
                update memories
                set status = ?, updated_at = ?
                where id = ?
                """,
                (clean_status, now_iso(), memory_id),
            )
            return cursor.rowcount > 0

    def list_memories(self, *, kind: str | None = None, limit: int = 20) -> list[MemoryEntry]:
        where = "where status = 'active'"
        params: list[object] = []
        if kind:
            if kind not in MEMORY_KINDS:
                raise ValueError(f"Unsupported memory kind: {kind}")
            where += " and kind = ?"
            params.append(kind)
        params.append(limit)
        with self._connect() as db:
            rows = db.execute(
                f"""
                select id, kind, status, title, body, source_message_id, url,
                       local_path, created_at
                from memories
                {where}
                order by id desc
                limit ?
                """,
                params,
            ).fetchall()
        return [memory_from_row(row) for row in rows]

    def recent_chat_turns(self, chat_id: int, *, limit: int) -> list[ChatTurn]:
        if limit <= 0:
            return []
        with self._connect() as db:
            rows = db.execute(
                """
                select role, text
                from messages
                where chat_id = ? and role in ('user', 'assistant') and text != ''
                order by id desc
                limit ?
                """,
                (chat_id, limit),
            ).fetchall()
        return [ChatTurn(role=row["role"], text=row["text"]) for row in reversed(rows)]

    def memory_context(self, *, limit_per_kind: int) -> str:
        if limit_per_kind <= 0:
            return ""

        sections: list[str] = []
        for kind, label in ((MEMORY_IMPORTANT, "Important things"), (MEMORY_IDEA, "Ideas")):
            entries = list(reversed(self.list_memories(kind=kind, limit=limit_per_kind)))
            if not entries:
                continue
            sections.append(f"{label}:")
            for entry in entries:
                body = one_line(entry.body)
                sections.append(f"- #{entry.id} {entry.title}: {body}")
        return "\n".join(sections)

    def _init_schema(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                create table if not exists messages (
                    id integer primary key autoincrement,
                    chat_id integer not null,
                    user_id integer,
                    role text not null,
                    content_type text not null,
                    text text not null default '',
                    telegram_message_id integer,
                    file_id text,
                    file_unique_id text,
                    local_path text,
                    created_at text not null
                );

                create index if not exists ix_messages_chat_id_id
                    on messages(chat_id, id);

                create table if not exists memories (
                    id integer primary key autoincrement,
                    kind text not null check(kind in ('important', 'idea')),
                    status text not null default 'active',
                    title text not null,
                    body text not null,
                    chat_id integer not null,
                    user_id integer,
                    source_message_id integer,
                    url text,
                    local_path text,
                    created_at text not null,
                    updated_at text not null,
                    foreign key(source_message_id) references messages(id) on delete set null
                );

                create index if not exists ix_memories_kind_id
                    on memories(kind, id);
                """
            )
            _ensure_column(
                db,
                table_name="memories",
                column_name="status",
                definition="status text not null default 'active'",
            )
            db.execute(
                """
                update memories
                set status = 'active'
                where status is null or status = ''
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("pragma foreign_keys = on")
        return connection


def extract_urls(text: str) -> list[str]:
    return [match.group(0).rstrip(".,!?)]}") for match in URL_RE.finditer(text)]


def classify_memory_text(text: str) -> str | None:
    value = text.strip().lower()
    if not value:
        return None
    if value.startswith(("/idea", "идея", "идею:", "idea:")):
        return MEMORY_IDEA
    if value.startswith(("/important", "важно", "запомни", "remember:", "important:")):
        return MEMORY_IMPORTANT
    return None


def memory_title_from_text(text: str, *, fallback: str) -> str:
    clean = re.sub(r"^/(idea|important|remember)\b", "", text.strip(), flags=re.IGNORECASE)
    clean = re.sub(r"^(идея|важно|запомни)\s*[:\-]?\s*", "", clean.strip(), flags=re.IGNORECASE)
    return one_line(clean)[:90] or fallback


def one_line(text: str, *, limit: int = 360) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "..."


def default_memory_title(kind: str) -> str:
    return "Important" if kind == MEMORY_IMPORTANT else "Idea"


def memory_from_row(row: sqlite3.Row) -> MemoryEntry:
    return MemoryEntry(
        id=int(row["id"]),
        kind=str(row["kind"]),
        status=str(row["status"] or "active"),
        title=str(row["title"]),
        body=str(row["body"]),
        source_message_id=row["source_message_id"],
        url=row["url"],
        local_path=row["local_path"],
        created_at=str(row["created_at"]),
    )


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _ensure_column(
    db: sqlite3.Connection,
    *,
    table_name: str,
    column_name: str,
    definition: str,
) -> None:
    columns = {
        str(row["name"])
        for row in db.execute(f"pragma table_info({table_name})").fetchall()
    }
    if column_name not in columns:
        db.execute(f"alter table {table_name} add column {definition}")
