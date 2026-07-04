from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from kaliya.knowledge_graph import GraphEntity, GraphFact, KnowledgeGraphStore
from kaliya.memory_extractor import (
    MemoryExtraction,
    RuleBasedMemoryExtractor,
    SavedGraphMemory,
    merge_memory_extractions,
    save_extraction_to_graph,
)
from kaliya.memory_index import MemoryIndexStats, rebuild_memory_index
from kaliya.memory_maintenance import (
    MemoryMaintenanceReport,
    build_memory_maintenance_report,
    format_memory_maintenance_report,
)
from kaliya.memory_retriever import MemoryRetrievalResult, MemoryRetriever, format_retrieved_memory
from kaliya.memory_schema import connect_memory_database, initialize_memory_schema
from kaliya.storage import one_line
from kaliya.text_safety import contains_secret_like_text, redact_sensitive_text
from kaliya.vector_memory import EmbeddingBackend, VectorMemoryStore


@dataclass(frozen=True)
class MemorySystemStats:
    sources: int
    episodes: int
    chunks: int
    embeddings: int
    entities: int
    relations: int
    relation_evidence: int


@dataclass(frozen=True)
class MemoryRebuildResult:
    index: MemoryIndexStats
    embeddings_created: int = 0


@dataclass(frozen=True)
class MemoryObservationResult:
    extraction: MemoryExtraction
    saved: SavedGraphMemory
    source_id: int | None = None
    episode_id: int | None = None
    chunk_id: int | None = None


@dataclass(frozen=True)
class MemoryGraphQueryResult:
    query: str
    entities: tuple[GraphEntity, ...]
    facts: tuple[GraphFact, ...]


@dataclass(frozen=True)
class MemoryForgetResult:
    kind: str
    item_id: int
    changed: bool
    message: str


@dataclass(frozen=True)
class MemoryConfirmResult:
    kind: str
    item_id: int
    changed: bool
    message: str


class KaliyaMemorySystem:
    def __init__(self, *, data_dir: Path, markdown_dir: Path) -> None:
        self.data_dir = data_dir
        self.markdown_dir = markdown_dir
        self.database_path = data_dir / "kaliya.sqlite3"
        initialize_memory_schema(self.database_path)
        self._graph = KnowledgeGraphStore(self.database_path)
        self._retriever = MemoryRetriever(self.database_path)
        self._vectors = VectorMemoryStore(self.database_path)
        self._extractor = RuleBasedMemoryExtractor()

    def rebuild(
        self,
        *,
        include_markdown: bool = True,
        include_sqlite_messages: bool = True,
        include_sqlite_memories: bool = True,
        embedding_backend: EmbeddingBackend | None = None,
        embedding_batch_size: int = 16,
    ) -> MemoryRebuildResult:
        index_stats = rebuild_memory_index(
            data_dir=self.data_dir,
            markdown_dir=self.markdown_dir,
            include_markdown=include_markdown,
            include_sqlite_messages=include_sqlite_messages,
            include_sqlite_memories=include_sqlite_memories,
        )
        embeddings_created = 0
        if embedding_backend is not None:
            embeddings_created = self._vectors.embed_missing_chunks(
                embedding_backend,
                batch_size=embedding_batch_size,
            )
        return MemoryRebuildResult(index=index_stats, embeddings_created=embeddings_created)

    def retrieve(
        self,
        query: str,
        *,
        embedding_backend: EmbeddingBackend | None = None,
        top_k: int = 8,
        graph_hops: int = 2,
    ) -> MemoryRetrievalResult:
        return self._retriever.retrieve(
            query,
            embedding_backend=embedding_backend,
            top_k=top_k,
            graph_hops=graph_hops,
        )

    def context_for_query(
        self,
        query: str,
        *,
        embedding_backend: EmbeddingBackend | None = None,
        top_k: int = 8,
        graph_hops: int = 2,
        max_chars: int = 8000,
    ) -> str:
        result = self.retrieve(
            query,
            embedding_backend=embedding_backend,
            top_k=top_k,
            graph_hops=graph_hops,
        )
        return format_retrieved_memory(result, max_chars=max_chars)

    def embed_missing(
        self,
        embedding_backend: EmbeddingBackend,
        *,
        embedding_batch_size: int = 16,
    ) -> int:
        return self._vectors.embed_missing_chunks(
            embedding_backend,
            batch_size=embedding_batch_size,
        )

    def graph_for_query(
        self,
        query: str,
        *,
        hops: int = 2,
        limit: int = 12,
    ) -> MemoryGraphQueryResult:
        if limit <= 0:
            return MemoryGraphQueryResult(query=query, entities=(), facts=())

        entities = self._graph.search_entities(query, limit=limit)
        facts: list[GraphFact] = []
        seen_relation_ids: set[int] = set()
        for entity in entities:
            for fact in self._graph.facts_near_entity(entity.id, hops=hops, limit=limit):
                if fact.relation.id in seen_relation_ids:
                    continue
                seen_relation_ids.add(fact.relation.id)
                facts.append(fact)
                if len(facts) >= limit:
                    break
            if len(facts) >= limit:
                break
        return MemoryGraphQueryResult(query=query, entities=entities, facts=tuple(facts))

    def graph_context_for_query(
        self,
        query: str,
        *,
        hops: int = 2,
        limit: int = 12,
        max_chars: int = 8000,
    ) -> str:
        result = self.graph_for_query(query, hops=hops, limit=limit)
        return format_memory_graph(result, max_chars=max_chars)

    def inspect_item(self, kind: str, item_id: int, *, max_chars: int = 8000) -> str:
        if item_id <= 0:
            return ""
        normalized_kind = normalize_inspect_kind(kind)
        if normalized_kind is None:
            return ""

        if normalized_kind == "entity":
            text = self._inspect_entity(item_id)
        elif normalized_kind == "relation":
            text = self._inspect_relation(item_id)
        elif normalized_kind == "source":
            text = self._inspect_source(item_id)
        elif normalized_kind == "episode":
            text = self._inspect_episode(item_id)
        elif normalized_kind == "chunk":
            text = self._inspect_chunk(item_id)
        elif normalized_kind == "memory":
            text = self._inspect_memory(item_id)
        elif normalized_kind == "message":
            text = self._inspect_message(item_id)
        else:
            return ""

        if len(text) <= max_chars:
            return text
        return text[: max_chars - 1].rstrip() + "..."

    def forget_item(self, kind: str, item_id: int) -> MemoryForgetResult:
        normalized_kind = normalize_inspect_kind(kind)
        if item_id <= 0 or normalized_kind is None:
            return MemoryForgetResult(
                kind=kind,
                item_id=item_id,
                changed=False,
                message="Не поняла, что забыть.",
            )

        if normalized_kind == "relation":
            changed = self._graph.mark_relation_status(
                item_id,
                status="rejected",
                valid_to=datetime.now(UTC).isoformat(timespec="seconds"),
            )
            return MemoryForgetResult(
                kind=normalized_kind,
                item_id=item_id,
                changed=changed,
                message=(
                    f"Relation #{item_id} помечена как rejected."
                    if changed
                    else f"Relation #{item_id} не найдена."
                ),
            )

        if normalized_kind == "memory":
            changed = self._mark_legacy_memory_status(item_id, "rejected")
            return MemoryForgetResult(
                kind=normalized_kind,
                item_id=item_id,
                changed=changed,
                message=(
                    f"Memory #{item_id} помечена как rejected."
                    if changed
                    else f"Memory #{item_id} не найдена."
                ),
            )

        return MemoryForgetResult(
            kind=normalized_kind,
            item_id=item_id,
            changed=False,
            message=(
                f"Soft forget для {normalized_kind} #{item_id} пока не поддержан. "
                "Используй relation id или legacy memory id."
            ),
        )

    def forget_candidates_text(
        self,
        query: str,
        *,
        hops: int = 2,
        limit: int = 10,
    ) -> str:
        result = self.graph_for_query(query, hops=hops, limit=limit)
        if not result.facts:
            return (
                "Forget candidates:\n"
                "- не нашла active relation candidates по этой теме.\n"
                "Подсказка: попробуй /memory search текст или /memory graph текст."
            )

        lines = [
            "Forget candidates:",
            "No changes made. Inspect candidates first, then forget by id.",
            "",
            "Relations:",
        ]
        for fact in result.facts:
            relation = fact.relation
            evidence = fact.evidence[0].quote if fact.evidence else ""
            line = (
                f"- relation #{relation.id} ({relation.confidence:.2f}): "
                f"{relation.source_name} --{relation.relation_type}-> "
                f"{relation.target_name}: {relation.fact_text}"
            )
            if evidence:
                line += f" Evidence: {evidence}"
            lines.append(line)
        lines.extend(
            [
                "",
                "Actions:",
                "- /memory inspect relation ID",
                "- /memory forget relation ID",
            ]
        )
        return "\n".join(lines)

    def confirm_item(self, kind: str, item_id: int) -> MemoryConfirmResult:
        normalized_kind = normalize_inspect_kind(kind)
        if item_id <= 0 or normalized_kind != "relation":
            return MemoryConfirmResult(
                kind=kind,
                item_id=item_id,
                changed=False,
                message="Confirm пока поддерживает только relation id.",
            )

        changed = self._graph.mark_relation_status(item_id, status="active")
        return MemoryConfirmResult(
            kind="relation",
            item_id=item_id,
            changed=changed,
            message=(
                f"Relation #{item_id} подтверждена и помечена active."
                if changed
                else f"Relation #{item_id} не найдена."
            ),
        )

    def review_uncertain_text(self, *, limit: int = 10) -> str:
        relations = self._graph.relations_by_status("uncertain", limit=limit)
        if not relations:
            return "Uncertain memory review:\n- нет uncertain facts."

        lines = ["Uncertain memory review:"]
        for relation in relations:
            evidence = self._graph.relation_evidence(relation.id)
            quote = f" Evidence: {evidence[0].quote}" if evidence and evidence[0].quote else ""
            lines.append(
                f"- relation #{relation.id} ({relation.confidence:.2f}): "
                f"{relation.source_name} --{relation.relation_type}-> "
                f"{relation.target_name}: {relation.fact_text}{quote}"
            )
        lines.extend(
            [
                "",
                "Actions:",
                "- /memory confirm relation ID",
                "- /memory forget relation ID",
                "- /memory inspect relation ID",
            ]
        )
        return "\n".join(lines)

    def stats(self) -> MemorySystemStats:
        with connect_memory_database(self.database_path) as db:
            return MemorySystemStats(
                sources=_count(db, "memory_sources"),
                episodes=_count(db, "memory_episodes"),
                chunks=_count(db, "memory_chunks"),
                embeddings=_count(db, "memory_embeddings"),
                entities=_count(db, "memory_entities"),
                relations=_count(db, "memory_relations"),
                relation_evidence=_count(db, "memory_relation_evidence"),
            )

    def maintenance_report(self) -> MemoryMaintenanceReport:
        return build_memory_maintenance_report(self.database_path)

    def maintenance_report_text(self, *, max_issues: int = 20) -> str:
        return format_memory_maintenance_report(
            self.maintenance_report(),
            max_issues=max_issues,
        )

    def export_graph_json(self) -> str:
        return json.dumps(self._graph.export_graph(), ensure_ascii=False, indent=2)

    def export_graph_dot(self) -> str:
        return self._graph.export_dot()

    def observe_text(
        self,
        text: str,
        *,
        source_type: str = "autosave_observation",
        source_key: str | None = None,
        chat_id: int | None = None,
        user_id: int | None = None,
        role: str = "user",
        assistant_answer: str = "",
        analysis: str = "",
        extra_extraction: MemoryExtraction | None = None,
    ) -> MemoryObservationResult:
        clean_text = text.strip()
        if not clean_text:
            empty = MemoryExtraction()
            return MemoryObservationResult(
                extraction=empty,
                saved=SavedGraphMemory(),
            )

        source_id, episode_id, chunk_id = self._record_observation(
            text=clean_text,
            source_type=source_type,
            source_key=source_key,
            chat_id=chat_id,
            user_id=user_id,
            role=role,
            metadata={"analysis": bool(analysis), "assistant_answer": bool(assistant_answer)},
        )
        rule_extraction = self._extractor.extract(
            clean_text,
            assistant_answer=assistant_answer,
            analysis=analysis,
        )
        extraction = merge_memory_extractions(rule_extraction, extra_extraction)
        saved = save_extraction_to_graph(
            self._graph,
            extraction,
            source_id=source_id,
            episode_id=episode_id,
            chunk_id=chunk_id,
        )
        return MemoryObservationResult(
            extraction=extraction,
            saved=saved,
            source_id=source_id,
            episode_id=episode_id,
            chunk_id=chunk_id,
        )

    def _inspect_entity(self, entity_id: int) -> str:
        try:
            entity = self._graph.get_entity(entity_id)
        except KeyError:
            return ""

        lines = [
            f"Memory inspect: entity #{entity.id}",
            f"- name: {entity.canonical_name}",
            f"- type: {entity.entity_type}",
            f"- confidence: {entity.confidence:.2f}",
        ]
        if entity.aliases:
            lines.append(f"- aliases: {', '.join(entity.aliases)}")
        if entity.summary:
            lines.append(f"- summary: {_safe_excerpt(entity.summary)}")

        relations = self._graph.relations_for_entity(entity.id, direction="both", limit=12)
        if relations:
            lines.extend(["", "Active relations:"])
            for relation in relations:
                lines.append(
                    f"- relation #{relation.id}: {relation.source_name} "
                    f"--{relation.relation_type}-> {relation.target_name} "
                    f"({relation.confidence:.2f})"
                )
        return "\n".join(lines)

    def _inspect_relation(self, relation_id: int) -> str:
        try:
            relation = self._graph.get_relation(relation_id)
        except KeyError:
            return ""

        lines = [
            f"Memory inspect: relation #{relation.id}",
            f"- status: {relation.status}",
            f"- confidence: {relation.confidence:.2f}",
            f"- source entity: #{relation.source_entity_id} {relation.source_name}",
            f"- relation: {relation.relation_type}",
            f"- target entity: #{relation.target_entity_id} {relation.target_name}",
            f"- fact: {_safe_excerpt(relation.fact_text, limit=700)}",
        ]
        evidence = self._graph.relation_evidence(relation.id)
        if evidence:
            lines.extend(["", "Evidence:"])
            for item in evidence[:12]:
                lines.append(
                    f"- evidence #{item.id}: source #{item.source_id}, "
                    f"episode #{item.episode_id or '-'}, chunk #{item.chunk_id or '-'}"
                )
                if item.quote:
                    lines.append(f"  quote: {_safe_excerpt(item.quote, limit=500)}")
        return "\n".join(lines)

    def _inspect_source(self, source_id: int) -> str:
        with connect_memory_database(self.database_path) as db:
            row = db.execute(
                """
                select id, source_type, source_key, title, path, chat_id, message_id,
                       memory_id, created_at, updated_at, fingerprint, metadata_json
                from memory_sources
                where id = ?
                """,
                (source_id,),
            ).fetchone()
            if row is None:
                return ""
            episodes = _count_where(db, "memory_episodes", "source_id", source_id)
            chunks = _count_where(db, "memory_chunks", "source_id", source_id)
            evidence = _count_where(db, "memory_relation_evidence", "source_id", source_id)

        lines = [
            f"Memory inspect: source #{row['id']}",
            f"- type: {row['source_type']}",
            f"- key: {_safe_excerpt(row['source_key'], limit=260)}",
            f"- title: {_safe_excerpt(row['title'], limit=260)}",
            f"- chat_id: {row['chat_id'] or '-'}",
            f"- message_id: {row['message_id'] or '-'}",
            f"- memory_id: {row['memory_id'] or '-'}",
            f"- created: {row['created_at']}",
            f"- updated: {row['updated_at']}",
            f"- fingerprint: {str(row['fingerprint'])[:16]}",
            f"- episodes: {episodes}",
            f"- chunks: {chunks}",
            f"- evidence refs: {evidence}",
        ]
        if row["path"]:
            lines.append(f"- path: {_safe_excerpt(row['path'], limit=320)}")
        metadata = _safe_json_excerpt(row["metadata_json"])
        if metadata:
            lines.append(f"- metadata: {metadata}")
        return "\n".join(lines)

    def _inspect_episode(self, episode_id: int) -> str:
        with connect_memory_database(self.database_path) as db:
            row = db.execute(
                """
                select id, source_id, episode_type, chat_id, user_id, role, body,
                       occurred_at, ingested_at, summary, importance, metadata_json
                from memory_episodes
                where id = ?
                """,
                (episode_id,),
            ).fetchone()
        if row is None:
            return ""

        lines = [
            f"Memory inspect: episode #{row['id']}",
            f"- source_id: {row['source_id']}",
            f"- type: {row['episode_type']}",
            f"- chat_id: {row['chat_id'] or '-'}",
            f"- user_id: {row['user_id'] or '-'}",
            f"- role: {row['role'] or '-'}",
            f"- occurred: {row['occurred_at']}",
            f"- ingested: {row['ingested_at']}",
            f"- importance: {float(row['importance']):.2f}",
            f"- body: {_safe_excerpt(row['body'], limit=900)}",
        ]
        if row["summary"]:
            lines.append(f"- summary: {_safe_excerpt(row['summary'], limit=500)}")
        metadata = _safe_json_excerpt(row["metadata_json"])
        if metadata:
            lines.append(f"- metadata: {metadata}")
        return "\n".join(lines)

    def _inspect_chunk(self, chunk_id: int) -> str:
        with connect_memory_database(self.database_path) as db:
            row = db.execute(
                """
                select id, source_id, episode_id, source_type, chunk_type, title, text,
                       token_estimate, created_at, updated_at, fingerprint, metadata_json
                from memory_chunks
                where id = ?
                """,
                (chunk_id,),
            ).fetchone()
            if row is None:
                return ""
            embedding_rows = db.execute(
                """
                select model, dim, created_at
                from memory_embeddings
                where chunk_id = ?
                order by created_at desc
                """,
                (chunk_id,),
            ).fetchall()

        lines = [
            f"Memory inspect: chunk #{row['id']}",
            f"- source_id: {row['source_id']}",
            f"- episode_id: {row['episode_id'] or '-'}",
            f"- source_type: {row['source_type']}",
            f"- chunk_type: {row['chunk_type']}",
            f"- title: {_safe_excerpt(row['title'], limit=260)}",
            f"- token_estimate: {row['token_estimate']}",
            f"- created: {row['created_at']}",
            f"- updated: {row['updated_at']}",
            f"- fingerprint: {str(row['fingerprint'])[:16]}",
            f"- text: {_safe_excerpt(row['text'], limit=1000)}",
        ]
        if embedding_rows:
            lines.extend(["", "Embeddings:"])
            for embedding in embedding_rows:
                lines.append(
                    f"- {embedding['model']} dim={embedding['dim']} "
                    f"created={embedding['created_at']}"
                )
        metadata = _safe_json_excerpt(row["metadata_json"])
        if metadata:
            lines.append(f"- metadata: {metadata}")
        return "\n".join(lines)

    def _inspect_memory(self, memory_id: int) -> str:
        with connect_memory_database(self.database_path) as db:
            try:
                row = db.execute(
                    """
                    select id, kind, status, title, body, chat_id, user_id,
                           source_message_id, url, local_path, created_at, updated_at
                    from memories
                    where id = ?
                    """,
                    (memory_id,),
                ).fetchone()
            except sqlite3.OperationalError:
                return ""
            if row is None:
                return ""

        lines = [
            f"Memory inspect: memory #{row['id']}",
            f"- kind: {row['kind']}",
            f"- status: {row['status']}",
            f"- title: {_safe_excerpt(row['title'], limit=260)}",
            f"- chat_id: {row['chat_id']}",
            f"- user_id: {row['user_id'] or '-'}",
            f"- source_message_id: {row['source_message_id'] or '-'}",
            f"- created: {row['created_at']}",
            f"- updated: {row['updated_at']}",
            f"- body: {_safe_excerpt(row['body'], limit=1000)}",
        ]
        if row["url"]:
            lines.append(f"- url: {_safe_excerpt(row['url'], limit=320)}")
        if row["local_path"]:
            lines.append(f"- local_path: {_safe_excerpt(row['local_path'], limit=320)}")
        return "\n".join(lines)

    def _mark_legacy_memory_status(self, memory_id: int, status: str) -> bool:
        with connect_memory_database(self.database_path) as db:
            try:
                _ensure_column(
                    db,
                    table_name="memories",
                    column_name="status",
                    definition="status text not null default 'active'",
                )
                cursor = db.execute(
                    """
                    update memories
                    set status = ?, updated_at = ?
                    where id = ?
                    """,
                    (status, datetime.now(UTC).isoformat(timespec="seconds"), memory_id),
                )
            except sqlite3.OperationalError:
                return False
            return cursor.rowcount > 0

    def _inspect_message(self, message_id: int) -> str:
        with connect_memory_database(self.database_path) as db:
            try:
                row = db.execute(
                    """
                    select id, chat_id, user_id, role, content_type, text,
                           telegram_message_id, local_path, created_at
                    from messages
                    where id = ?
                    """,
                    (message_id,),
                ).fetchone()
            except sqlite3.OperationalError:
                return ""
        if row is None:
            return ""

        lines = [
            f"Memory inspect: message #{row['id']}",
            f"- chat_id: {row['chat_id']}",
            f"- user_id: {row['user_id'] or '-'}",
            f"- role: {row['role']}",
            f"- content_type: {row['content_type']}",
            f"- telegram_message_id: {row['telegram_message_id'] or '-'}",
            f"- created: {row['created_at']}",
            f"- text: {_safe_excerpt(row['text'], limit=1000)}",
        ]
        if row["local_path"]:
            lines.append(f"- local_path: {_safe_excerpt(row['local_path'], limit=320)}")
        return "\n".join(lines)

    def _record_observation(
        self,
        *,
        text: str,
        source_type: str,
        source_key: str | None,
        chat_id: int | None,
        user_id: int | None,
        role: str,
        metadata: dict[str, object],
    ) -> tuple[int, int, int | None]:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        fingerprint = _fingerprint_text(text)
        key = source_key or f"{source_type}:{fingerprint}"
        metadata = dict(metadata)
        contains_sensitive = contains_secret_like_text(text)
        if contains_sensitive:
            metadata["contains_sensitive"] = True
        metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)

        with connect_memory_database(self.database_path) as db:
            db.execute(
                """
                insert into memory_sources (
                    source_type, source_key, title, chat_id, created_at, updated_at,
                    fingerprint, metadata_json
                )
                values (?, ?, ?, ?, ?, ?, ?, ?)
                on conflict(source_type, source_key) do update set
                    title = excluded.title,
                    chat_id = excluded.chat_id,
                    updated_at = excluded.updated_at,
                    fingerprint = excluded.fingerprint,
                    metadata_json = excluded.metadata_json
                """,
                (
                    source_type,
                    key,
                    text[:180],
                    chat_id,
                    now,
                    now,
                    fingerprint,
                    metadata_json,
                ),
            )
            row = db.execute(
                """
                select id
                from memory_sources
                where source_type = ? and source_key = ?
                """,
                (source_type, key),
            ).fetchone()
            source_id = int(row["id"])
            db.execute("delete from memory_chunks where source_id = ?", (source_id,))
            db.execute("delete from memory_episodes where source_id = ?", (source_id,))

            episode_id = int(
                db.execute(
                    """
                    insert into memory_episodes (
                        source_id, episode_type, chat_id, user_id, role, body,
                        occurred_at, ingested_at, importance, metadata_json
                    )
                    values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source_id,
                        source_type,
                        chat_id,
                        user_id,
                        role,
                        text,
                        now,
                        now,
                        0.7,
                        metadata_json,
                    ),
                ).lastrowid
            )
            chunk_id: int | None = None
            if not contains_sensitive:
                chunk_id = int(
                    db.execute(
                        """
                        insert into memory_chunks (
                            source_id, episode_id, source_type, chunk_type, title, text,
                            token_estimate, created_at, updated_at, fingerprint, metadata_json
                        )
                        values (?, ?, ?, 'autosave', ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            source_id,
                            episode_id,
                            source_type,
                            text[:180],
                            text,
                            max(1, len(text.split())),
                            now,
                            now,
                            fingerprint,
                            metadata_json,
                        ),
                    ).lastrowid
                )
        return source_id, episode_id, chunk_id


def _count(db: sqlite3.Connection, table_name: str) -> int:
    row = db.execute(f"select count(*) as count from {table_name}").fetchone()
    return int(row["count"])


def _count_where(
    db: sqlite3.Connection,
    table_name: str,
    column_name: str,
    value: int,
) -> int:
    row = db.execute(
        f"select count(*) as count from {table_name} where {column_name} = ?",
        (value,),
    ).fetchone()
    return int(row["count"])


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


def format_memory_graph(result: MemoryGraphQueryResult, *, max_chars: int = 8000) -> str:
    if max_chars <= 0 or (not result.entities and not result.facts):
        return ""

    lines = ["Knowledge Graph:"]
    if result.entities:
        lines.extend(["", "Entities:"])
        for entity in result.entities:
            alias_text = f" aliases={', '.join(entity.aliases[:4])}" if entity.aliases else ""
            lines.append(
                f"- [entity #{entity.id}, {entity.entity_type}, "
                f"confidence={entity.confidence:.2f}] {entity.canonical_name}{alias_text}"
            )

    if result.facts:
        lines.extend(["", "Relations:"])
        for fact in result.facts:
            relation = fact.relation
            evidence = fact.evidence[0].quote if fact.evidence else ""
            line = (
                f"- [relation #{relation.id}, depth={fact.depth}, "
                f"confidence={relation.confidence:.2f}] "
                f"{relation.source_name} --{relation.relation_type}-> "
                f"{relation.target_name}: {relation.fact_text}"
            )
            if evidence:
                line += f" Evidence: {evidence}"
            lines.append(line)

    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "..."


def normalize_inspect_kind(value: str) -> str | None:
    normalized = value.strip().lower()
    aliases = {
        "mem": "memory",
        "memorie": "memory",
        "memories": "memory",
        "memory": "memory",
        "память": "memory",
        "message": "message",
        "messages": "message",
        "msg": "message",
        "source": "source",
        "sources": "source",
        "src": "source",
        "episode": "episode",
        "episodes": "episode",
        "ep": "episode",
        "chunk": "chunk",
        "chunks": "chunk",
        "entity": "entity",
        "entities": "entity",
        "ent": "entity",
        "relation": "relation",
        "relations": "relation",
        "rel": "relation",
        "fact": "relation",
        "facts": "relation",
    }
    return aliases.get(normalized)


def _safe_json_excerpt(value: str | None, *, limit: int = 500) -> str:
    if not value:
        return ""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return _safe_excerpt(value, limit=limit)
    if parsed in ({}, [], None):
        return ""
    return _safe_excerpt(json.dumps(parsed, ensure_ascii=False, sort_keys=True), limit=limit)


def _safe_excerpt(value: object, *, limit: int = 500) -> str:
    return redact_sensitive_text(one_line(str(value or ""), limit=limit))


def _fingerprint_text(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()
