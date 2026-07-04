from __future__ import annotations

import json
import re
import sqlite3
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kaliya.memory_schema import connect_memory_database, initialize_memory_schema
from kaliya.storage import one_line


@dataclass(frozen=True)
class GraphEntity:
    id: int
    canonical_name: str
    entity_type: str
    summary: str
    aliases: tuple[str, ...]
    confidence: float


@dataclass(frozen=True)
class GraphRelation:
    id: int
    source_entity_id: int
    source_name: str
    relation_type: str
    target_entity_id: int
    target_name: str
    fact_text: str
    confidence: float
    status: str


@dataclass(frozen=True)
class RelationEvidence:
    id: int
    relation_id: int
    source_id: int
    episode_id: int | None
    chunk_id: int | None
    quote: str


@dataclass(frozen=True)
class GraphFact:
    relation: GraphRelation
    evidence: tuple[RelationEvidence, ...]
    depth: int = 0


class KnowledgeGraphStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize_memory_schema(database_path)

    def upsert_entity(
        self,
        *,
        canonical_name: str,
        entity_type: str,
        summary: str = "",
        aliases: list[str] | None = None,
        source_id: int | None = None,
        confidence: float = 0.8,
        metadata: dict[str, Any] | None = None,
    ) -> GraphEntity:
        clean_name = _clean_name(canonical_name)
        clean_type = _clean_type(entity_type)
        clean_aliases = _unique_aliases([clean_name, *(aliases or [])])
        now = now_iso()
        metadata_json = _json(metadata or {})

        with connect_memory_database(self.database_path) as db:
            existing_id = self._find_entity_id(db, clean_name, clean_type, clean_aliases)
            if existing_id is None:
                cursor = db.execute(
                    """
                    insert into memory_entities (
                        canonical_name, entity_type, summary, aliases_json,
                        created_at, updated_at, confidence, metadata_json
                    )
                    values (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_name,
                        clean_type,
                        summary.strip(),
                        _json(clean_aliases),
                        now,
                        now,
                        confidence,
                        metadata_json,
                    ),
                )
                entity_id = int(cursor.lastrowid)
            else:
                entity_id = existing_id
                row = db.execute(
                    """
                    select aliases_json, summary, confidence
                    from memory_entities
                    where id = ?
                    """,
                    (entity_id,),
                ).fetchone()
                merged_aliases = _unique_aliases(
                    [*_load_aliases(row["aliases_json"]), *clean_aliases]
                )
                merged_summary = summary.strip() or str(row["summary"] or "")
                merged_confidence = max(float(row["confidence"] or 0.0), confidence)
                db.execute(
                    """
                    update memory_entities
                    set summary = ?, aliases_json = ?, updated_at = ?,
                        confidence = ?, metadata_json = ?
                    where id = ?
                    """,
                    (
                        merged_summary,
                        _json(merged_aliases),
                        now,
                        merged_confidence,
                        metadata_json,
                        entity_id,
                    ),
                )
                clean_aliases = merged_aliases

            for alias in clean_aliases:
                db.execute(
                    """
                    insert into memory_entity_aliases (
                        entity_id, alias, normalized_alias, source_id, created_at
                    )
                    values (?, ?, ?, ?, ?)
                    on conflict(entity_id, normalized_alias) do nothing
                    """,
                    (entity_id, alias, normalize_name(alias), source_id, now),
                )

        return self.get_entity(entity_id)

    def get_entity(self, entity_id: int) -> GraphEntity:
        with connect_memory_database(self.database_path) as db:
            row = db.execute(
                """
                select id, canonical_name, entity_type, summary, aliases_json, confidence
                from memory_entities
                where id = ?
                """,
                (entity_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown graph entity id: {entity_id}")
        return _entity_from_row(row)

    def find_entity(self, name: str, *, entity_type: str | None = None) -> GraphEntity | None:
        normalized = normalize_name(name)
        with connect_memory_database(self.database_path) as db:
            params: list[object] = [normalized]
            type_clause = ""
            if entity_type:
                type_clause = "and e.entity_type = ?"
                params.append(_clean_type(entity_type))
            row = db.execute(
                f"""
                select e.id, e.canonical_name, e.entity_type, e.summary,
                       e.aliases_json, e.confidence
                from memory_entities e
                left join memory_entity_aliases a on a.entity_id = e.id
                where (
                    lower(e.canonical_name) = ?
                    or a.normalized_alias = ?
                )
                {type_clause}
                order by e.confidence desc, e.id
                limit 1
                """,
                [name.strip().lower(), normalized, *params[1:]],
            ).fetchone()
        return _entity_from_row(row) if row is not None else None

    def search_entities(self, query: str, *, limit: int = 8) -> tuple[GraphEntity, ...]:
        if limit <= 0:
            return ()
        normalized_query = normalize_name(query)
        if not normalized_query:
            return ()

        with connect_memory_database(self.database_path) as db:
            rows = db.execute(
                """
                select e.id, e.canonical_name, e.entity_type, e.summary,
                       e.aliases_json, e.confidence, a.alias
                from memory_entities e
                left join memory_entity_aliases a on a.entity_id = e.id
                order by e.confidence desc, e.id
                """
            ).fetchall()

        matches: dict[int, tuple[GraphEntity, float]] = {}
        for row in rows:
            entity = _entity_from_row(row)
            candidates = [entity.canonical_name]
            if row["alias"]:
                candidates.append(str(row["alias"]))
            candidates.extend(entity.aliases)
            score = max(
                _entity_query_score(candidate, normalized_query)
                for candidate in candidates
            )
            if score <= 0:
                continue

            existing = matches.get(entity.id)
            if existing is None or score > existing[1]:
                matches[entity.id] = (entity, score)

        ranked = sorted(
            matches.values(),
            key=lambda item: (item[1], item[0].confidence, len(item[0].canonical_name)),
            reverse=True,
        )
        return tuple(entity for entity, _score in ranked[:limit])

    def upsert_relation(
        self,
        *,
        source_entity_id: int,
        relation_type: str,
        target_entity_id: int,
        fact_text: str,
        source_id: int | None = None,
        episode_id: int | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
        confidence: float = 0.8,
        status: str = "active",
        metadata: dict[str, Any] | None = None,
        evidence_quote: str = "",
        chunk_id: int | None = None,
    ) -> GraphRelation:
        if not fact_text.strip():
            raise ValueError("fact_text is required")
        clean_relation = _clean_relation_type(relation_type)
        clean_status = _clean_status(status)
        now = now_iso()

        with connect_memory_database(self.database_path) as db:
            cursor = db.execute(
                """
                insert into memory_relations (
                    source_entity_id, relation_type, target_entity_id, fact_text,
                    source_id, episode_id, valid_from, valid_to, created_at, updated_at,
                    confidence, status, metadata_json
                )
                values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                on conflict(source_entity_id, relation_type, target_entity_id, fact_text)
                do update set
                    source_id = coalesce(excluded.source_id, memory_relations.source_id),
                    episode_id = coalesce(excluded.episode_id, memory_relations.episode_id),
                    valid_from = coalesce(excluded.valid_from, memory_relations.valid_from),
                    valid_to = excluded.valid_to,
                    updated_at = excluded.updated_at,
                    confidence = max(memory_relations.confidence, excluded.confidence),
                    status = excluded.status,
                    metadata_json = excluded.metadata_json
                """,
                (
                    source_entity_id,
                    clean_relation,
                    target_entity_id,
                    fact_text.strip(),
                    source_id,
                    episode_id,
                    valid_from,
                    valid_to,
                    now,
                    now,
                    confidence,
                    clean_status,
                    _json(metadata or {}),
                ),
            )
            relation_id = int(cursor.lastrowid)
            if relation_id == 0:
                relation_row = db.execute(
                    """
                    select id
                    from memory_relations
                    where source_entity_id = ?
                      and relation_type = ?
                      and target_entity_id = ?
                      and fact_text = ?
                    """,
                    (source_entity_id, clean_relation, target_entity_id, fact_text.strip()),
                ).fetchone()
                relation_id = int(relation_row["id"])
            if source_id is not None:
                self._add_relation_evidence(
                    db,
                    relation_id=relation_id,
                    source_id=source_id,
                    episode_id=episode_id,
                    chunk_id=chunk_id,
                    quote=evidence_quote,
                    now=now,
                )

        return self.get_relation(relation_id)

    def get_relation(self, relation_id: int) -> GraphRelation:
        with connect_memory_database(self.database_path) as db:
            row = db.execute(
                RELATION_SELECT_SQL + " where r.id = ?",
                (relation_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown graph relation id: {relation_id}")
        return _relation_from_row(row)

    def relation_evidence(self, relation_id: int) -> tuple[RelationEvidence, ...]:
        with connect_memory_database(self.database_path) as db:
            rows = db.execute(
                """
                select id, relation_id, source_id, episode_id, chunk_id, quote
                from memory_relation_evidence
                where relation_id = ?
                order by id
                """,
                (relation_id,),
            ).fetchall()
        return tuple(_evidence_from_row(row) for row in rows)

    def relations_for_entity(
        self,
        entity_id: int,
        *,
        direction: str = "both",
        status: str = "active",
        limit: int = 50,
    ) -> tuple[GraphRelation, ...]:
        if direction not in {"out", "in", "both"}:
            raise ValueError("direction must be out, in, or both")
        clauses: list[str] = []
        params: list[object] = []
        if direction in {"out", "both"}:
            clauses.append("r.source_entity_id = ?")
            params.append(entity_id)
        if direction in {"in", "both"}:
            clauses.append("r.target_entity_id = ?")
            params.append(entity_id)
        params.append(status)
        params.append(limit)
        where = " or ".join(clauses)
        with connect_memory_database(self.database_path) as db:
            rows = db.execute(
                RELATION_SELECT_SQL
                + f"""
                where ({where}) and r.status = ?
                order by r.confidence desc, r.updated_at desc, r.id desc
                limit ?
                """,
                params,
            ).fetchall()
        return tuple(_relation_from_row(row) for row in rows)

    def relations_by_status(
        self,
        status: str,
        *,
        limit: int = 20,
    ) -> tuple[GraphRelation, ...]:
        clean_status = _clean_status(status)
        with connect_memory_database(self.database_path) as db:
            rows = db.execute(
                RELATION_SELECT_SQL
                + """
                where r.status = ?
                order by r.updated_at desc, r.id desc
                limit ?
                """,
                (clean_status, limit),
            ).fetchall()
        return tuple(_relation_from_row(row) for row in rows)

    def facts_near_entity(
        self,
        entity_id: int,
        *,
        hops: int = 1,
        status: str = "active",
        limit: int = 25,
    ) -> tuple[GraphFact, ...]:
        if hops < 0:
            raise ValueError("hops must be >= 0")

        visited_entities = {entity_id}
        visited_relations: set[int] = set()
        queue: deque[tuple[int, int]] = deque([(entity_id, 0)])
        facts: list[GraphFact] = []

        while queue and len(facts) < limit:
            current_id, depth = queue.popleft()
            if depth >= hops:
                continue
            for relation in self.relations_for_entity(
                current_id,
                direction="both",
                status=status,
                limit=limit,
            ):
                if relation.id in visited_relations:
                    continue
                visited_relations.add(relation.id)
                facts.append(
                    GraphFact(
                        relation=relation,
                        evidence=self.relation_evidence(relation.id),
                        depth=depth + 1,
                    )
                )
                next_id = (
                    relation.target_entity_id
                    if relation.source_entity_id == current_id
                    else relation.source_entity_id
                )
                if next_id not in visited_entities:
                    visited_entities.add(next_id)
                    queue.append((next_id, depth + 1))
                if len(facts) >= limit:
                    break

        return tuple(facts)

    def supersede_relation(self, relation_id: int, *, valid_to: str | None = None) -> None:
        with connect_memory_database(self.database_path) as db:
            db.execute(
                """
                update memory_relations
                set status = 'superseded', valid_to = ?, updated_at = ?
                where id = ?
                """,
                (valid_to or now_iso(), now_iso(), relation_id),
            )

    def mark_relation_status(
        self,
        relation_id: int,
        *,
        status: str,
        valid_to: str | None = None,
    ) -> bool:
        clean_status = _clean_status(status)
        with connect_memory_database(self.database_path) as db:
            cursor = db.execute(
                """
                update memory_relations
                set status = ?, valid_to = coalesce(?, valid_to), updated_at = ?
                where id = ?
                """,
                (clean_status, valid_to, now_iso(), relation_id),
            )
            return cursor.rowcount > 0

    def export_graph(self, *, status: str = "active") -> dict[str, Any]:
        with connect_memory_database(self.database_path) as db:
            entities = [
                {
                    "id": int(row["id"]),
                    "name": row["canonical_name"],
                    "type": row["entity_type"],
                    "summary": row["summary"],
                    "aliases": _load_aliases(row["aliases_json"]),
                    "confidence": float(row["confidence"]),
                }
                for row in db.execute(
                    """
                    select id, canonical_name, entity_type, summary, aliases_json, confidence
                    from memory_entities
                    order by id
                    """
                ).fetchall()
            ]
            relations = [
                {
                    "id": relation.id,
                    "source": relation.source_name,
                    "type": relation.relation_type,
                    "target": relation.target_name,
                    "fact": relation.fact_text,
                    "confidence": relation.confidence,
                    "status": relation.status,
                }
                for relation in self._all_relations(status=status)
            ]
        return {"entities": entities, "relations": relations}

    def export_dot(self, *, status: str = "active") -> str:
        graph = self.export_graph(status=status)
        lines = ["digraph KaliyaMemory {", "  rankdir=LR;"]
        for entity in graph["entities"]:
            label = _dot_escape(f"{entity['name']}\\n({entity['type']})")
            lines.append(f"  e{entity['id']} [label=\"{label}\"];")
        id_by_name = {entity["name"]: entity["id"] for entity in graph["entities"]}
        for relation in graph["relations"]:
            source_id = id_by_name.get(relation["source"])
            target_id = id_by_name.get(relation["target"])
            if source_id is None or target_id is None:
                continue
            label = _dot_escape(relation["type"])
            lines.append(f"  e{source_id} -> e{target_id} [label=\"{label}\"];")
        lines.append("}")
        return "\n".join(lines)

    def _all_relations(self, *, status: str) -> tuple[GraphRelation, ...]:
        with connect_memory_database(self.database_path) as db:
            rows = db.execute(
                RELATION_SELECT_SQL
                + """
                where r.status = ?
                order by r.id
                """,
                (status,),
            ).fetchall()
        return tuple(_relation_from_row(row) for row in rows)

    def _find_entity_id(
        self,
        db: sqlite3.Connection,
        canonical_name: str,
        entity_type: str,
        aliases: list[str],
    ) -> int | None:
        normalized_aliases = [normalize_name(alias) for alias in aliases]
        row = db.execute(
            """
            select id
            from memory_entities
            where canonical_name = ? and entity_type = ?
            """,
            (canonical_name, entity_type),
        ).fetchone()
        if row is not None:
            return int(row["id"])

        for normalized in normalized_aliases:
            row = db.execute(
                """
                select e.id
                from memory_entities e
                join memory_entity_aliases a on a.entity_id = e.id
                where a.normalized_alias = ? and e.entity_type = ?
                order by e.confidence desc, e.id
                limit 1
                """,
                (normalized, entity_type),
            ).fetchone()
            if row is not None:
                return int(row["id"])
        return None

    def _add_relation_evidence(
        self,
        db: sqlite3.Connection,
        *,
        relation_id: int,
        source_id: int,
        episode_id: int | None,
        chunk_id: int | None,
        quote: str,
        now: str,
    ) -> None:
        clean_quote = one_line(quote, limit=500)
        row = db.execute(
            """
            select id
            from memory_relation_evidence
            where relation_id = ?
              and source_id = ?
              and coalesce(episode_id, 0) = coalesce(?, 0)
              and coalesce(chunk_id, 0) = coalesce(?, 0)
              and quote = ?
            """,
            (relation_id, source_id, episode_id, chunk_id, clean_quote),
        ).fetchone()
        if row is not None:
            return
        db.execute(
            """
            insert into memory_relation_evidence (
                relation_id, source_id, episode_id, chunk_id, quote, created_at
            )
            values (?, ?, ?, ?, ?, ?)
            """,
            (relation_id, source_id, episode_id, chunk_id, clean_quote, now),
        )


RELATION_SELECT_SQL = """
select
    r.id,
    r.source_entity_id,
    source.canonical_name as source_name,
    r.relation_type,
    r.target_entity_id,
    target.canonical_name as target_name,
    r.fact_text,
    r.confidence,
    r.status
from memory_relations r
join memory_entities source on source.id = r.source_entity_id
join memory_entities target on target.id = r.target_entity_id
"""


def normalize_name(name: str) -> str:
    clean = _clean_name(name).lower()
    return re.sub(r"\s+", " ", clean)


def _entity_query_score(candidate: str, normalized_query: str) -> float:
    normalized_candidate = normalize_name(candidate)
    if len(normalized_candidate) < 3:
        return 0.0
    if normalized_candidate == normalized_query:
        return 4.0
    if normalized_candidate in normalized_query:
        return 3.0
    if normalized_query in normalized_candidate:
        return 2.0

    query_tokens = set(normalized_query.split())
    candidate_tokens = set(normalized_candidate.split())
    if not query_tokens or not candidate_tokens:
        return 0.0
    overlap = query_tokens & candidate_tokens
    if len(overlap) >= 2:
        return 1.0 + (len(overlap) / max(len(candidate_tokens), 1))
    return 0.0


def _entity_from_row(row: sqlite3.Row) -> GraphEntity:
    return GraphEntity(
        id=int(row["id"]),
        canonical_name=str(row["canonical_name"]),
        entity_type=str(row["entity_type"]),
        summary=str(row["summary"] or ""),
        aliases=tuple(_load_aliases(row["aliases_json"])),
        confidence=float(row["confidence"] or 0.0),
    )


def _relation_from_row(row: sqlite3.Row) -> GraphRelation:
    return GraphRelation(
        id=int(row["id"]),
        source_entity_id=int(row["source_entity_id"]),
        source_name=str(row["source_name"]),
        relation_type=str(row["relation_type"]),
        target_entity_id=int(row["target_entity_id"]),
        target_name=str(row["target_name"]),
        fact_text=str(row["fact_text"]),
        confidence=float(row["confidence"] or 0.0),
        status=str(row["status"]),
    )


def _evidence_from_row(row: sqlite3.Row) -> RelationEvidence:
    return RelationEvidence(
        id=int(row["id"]),
        relation_id=int(row["relation_id"]),
        source_id=int(row["source_id"]),
        episode_id=row["episode_id"],
        chunk_id=row["chunk_id"],
        quote=str(row["quote"] or ""),
    )


def _load_aliases(value: str) -> list[str]:
    try:
        aliases = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    return [str(alias) for alias in aliases if str(alias).strip()]


def _unique_aliases(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        clean = _clean_name(value)
        if not clean:
            continue
        normalized = normalize_name(clean)
        if normalized in seen:
            continue
        seen.add(normalized)
        result.append(clean)
    return result


def _clean_name(value: str) -> str:
    return " ".join(value.strip().strip(".,!?;:()[]{}'\"").split())[:120]


def _clean_type(value: str) -> str:
    clean = value.strip().lower().replace("-", "_")
    if not re.fullmatch(r"[a-z0-9_]{1,64}", clean):
        return "unknown"
    return clean


def _clean_relation_type(value: str) -> str:
    clean = value.strip().lower().replace("-", "_")
    if not re.fullmatch(r"[a-z0-9_]{1,64}", clean):
        raise ValueError("relation_type must contain only letters, numbers, and underscores")
    return clean


def _clean_status(value: str) -> str:
    clean = value.strip().lower()
    if clean not in {"active", "superseded", "rejected", "uncertain"}:
        raise ValueError("Unsupported relation status")
    return clean


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _dot_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
