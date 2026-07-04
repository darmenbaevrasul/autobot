from __future__ import annotations

import sqlite3
from pathlib import Path

KG_SCHEMA_VERSION = 1
KG_SCHEMA_META_KEY = "memory_graph_schema_version"


def connect_memory_database(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("pragma foreign_keys = on")
    return connection


def initialize_memory_schema(database_path: Path) -> None:
    with connect_memory_database(database_path) as db:
        db.executescript(KG_SCHEMA_SQL)
        db.execute(
            """
            insert into schema_meta (key, value)
            values (?, ?)
            on conflict(key) do update set value = excluded.value
            """,
            (KG_SCHEMA_META_KEY, str(KG_SCHEMA_VERSION)),
        )


def memory_graph_schema_version(database_path: Path) -> int:
    with connect_memory_database(database_path) as db:
        row = db.execute(
            "select value from schema_meta where key = ?",
            (KG_SCHEMA_META_KEY,),
        ).fetchone()
    return int(row["value"]) if row is not None else 0


KG_SCHEMA_SQL = """
create table if not exists schema_meta (
    key text primary key,
    value text not null
);

create table if not exists memory_sources (
    id integer primary key autoincrement,
    source_type text not null,
    source_key text not null,
    title text not null default '',
    path text,
    chat_id integer,
    message_id integer,
    memory_id integer,
    created_at text not null,
    updated_at text not null,
    fingerprint text not null default '',
    metadata_json text not null default '{}',
    unique(source_type, source_key)
);

create index if not exists ix_memory_sources_type_key
    on memory_sources(source_type, source_key);

create table if not exists memory_episodes (
    id integer primary key autoincrement,
    source_id integer not null,
    episode_type text not null,
    chat_id integer,
    user_id integer,
    role text,
    body text not null,
    occurred_at text not null,
    ingested_at text not null,
    summary text not null default '',
    importance real not null default 0.0,
    metadata_json text not null default '{}',
    foreign key(source_id) references memory_sources(id) on delete cascade
);

create index if not exists ix_memory_episodes_source_id
    on memory_episodes(source_id);

create table if not exists memory_chunks (
    id integer primary key autoincrement,
    source_id integer not null,
    episode_id integer,
    source_type text not null default '',
    chunk_type text not null,
    title text not null default '',
    text text not null,
    token_estimate integer not null default 0,
    created_at text not null,
    updated_at text not null,
    fingerprint text not null,
    metadata_json text not null default '{}',
    foreign key(source_id) references memory_sources(id) on delete cascade,
    foreign key(episode_id) references memory_episodes(id) on delete set null,
    unique(source_id, fingerprint)
);

create index if not exists ix_memory_chunks_source_id
    on memory_chunks(source_id);

create virtual table if not exists memory_chunks_fts using fts5(
    title,
    text,
    source_type,
    content='memory_chunks',
    content_rowid='id'
);

create trigger if not exists memory_chunks_ai
after insert on memory_chunks begin
    insert into memory_chunks_fts(rowid, title, text, source_type)
    values (new.id, new.title, new.text, new.source_type);
end;

create trigger if not exists memory_chunks_ad
after delete on memory_chunks begin
    insert into memory_chunks_fts(memory_chunks_fts, rowid, title, text, source_type)
    values ('delete', old.id, old.title, old.text, old.source_type);
end;

create trigger if not exists memory_chunks_au
after update on memory_chunks begin
    insert into memory_chunks_fts(memory_chunks_fts, rowid, title, text, source_type)
    values ('delete', old.id, old.title, old.text, old.source_type);
    insert into memory_chunks_fts(rowid, title, text, source_type)
    values (new.id, new.title, new.text, new.source_type);
end;

create table if not exists memory_embeddings (
    chunk_id integer primary key,
    model text not null,
    dim integer not null,
    vector_blob blob not null,
    norm real not null,
    created_at text not null,
    foreign key(chunk_id) references memory_chunks(id) on delete cascade
);

create table if not exists memory_entities (
    id integer primary key autoincrement,
    canonical_name text not null,
    entity_type text not null,
    summary text not null default '',
    aliases_json text not null default '[]',
    created_at text not null,
    updated_at text not null,
    confidence real not null default 0.8,
    metadata_json text not null default '{}',
    unique(canonical_name, entity_type)
);

create index if not exists ix_memory_entities_name_type
    on memory_entities(canonical_name, entity_type);

create table if not exists memory_entity_aliases (
    id integer primary key autoincrement,
    entity_id integer not null,
    alias text not null,
    normalized_alias text not null,
    source_id integer,
    created_at text not null,
    unique(entity_id, normalized_alias),
    foreign key(entity_id) references memory_entities(id) on delete cascade,
    foreign key(source_id) references memory_sources(id) on delete set null
);

create index if not exists ix_memory_entity_aliases_normalized
    on memory_entity_aliases(normalized_alias);

create table if not exists memory_relations (
    id integer primary key autoincrement,
    source_entity_id integer not null,
    relation_type text not null,
    target_entity_id integer not null,
    fact_text text not null,
    source_id integer,
    episode_id integer,
    valid_from text,
    valid_to text,
    created_at text not null,
    updated_at text not null,
    confidence real not null default 0.8,
    status text not null default 'active',
    metadata_json text not null default '{}',
    unique(source_entity_id, relation_type, target_entity_id, fact_text),
    foreign key(source_entity_id) references memory_entities(id),
    foreign key(target_entity_id) references memory_entities(id),
    foreign key(source_id) references memory_sources(id) on delete set null,
    foreign key(episode_id) references memory_episodes(id) on delete set null
);

create index if not exists ix_memory_relations_source
    on memory_relations(source_entity_id, relation_type);

create index if not exists ix_memory_relations_target
    on memory_relations(target_entity_id);

create table if not exists memory_entity_mentions (
    id integer primary key autoincrement,
    entity_id integer not null,
    source_id integer not null,
    episode_id integer,
    chunk_id integer,
    mention_text text not null,
    created_at text not null,
    foreign key(entity_id) references memory_entities(id) on delete cascade,
    foreign key(source_id) references memory_sources(id) on delete cascade,
    foreign key(episode_id) references memory_episodes(id) on delete set null,
    foreign key(chunk_id) references memory_chunks(id) on delete set null
);

create table if not exists memory_relation_evidence (
    id integer primary key autoincrement,
    relation_id integer not null,
    source_id integer not null,
    episode_id integer,
    chunk_id integer,
    quote text not null default '',
    created_at text not null,
    foreign key(relation_id) references memory_relations(id) on delete cascade,
    foreign key(source_id) references memory_sources(id) on delete cascade,
    foreign key(episode_id) references memory_episodes(id) on delete set null,
    foreign key(chunk_id) references memory_chunks(id) on delete set null
);

create table if not exists memory_retrieval_log (
    id integer primary key autoincrement,
    chat_id integer,
    query text not null,
    selected_context_json text not null,
    created_at text not null,
    metadata_json text not null default '{}'
);
"""
