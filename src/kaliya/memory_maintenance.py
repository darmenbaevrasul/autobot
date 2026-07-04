from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from kaliya.memory_schema import connect_memory_database, initialize_memory_schema
from kaliya.storage import one_line


@dataclass(frozen=True)
class MemoryMaintenanceIssue:
    code: str
    severity: str
    count: int
    detail: str


@dataclass(frozen=True)
class MemoryMaintenanceReport:
    stats: dict[str, int]
    issues: tuple[MemoryMaintenanceIssue, ...]


def build_memory_maintenance_report(database_path: Path) -> MemoryMaintenanceReport:
    initialize_memory_schema(database_path)
    with connect_memory_database(database_path) as db:
        stats = {
            "sources": _count(db, "memory_sources"),
            "episodes": _count(db, "memory_episodes"),
            "chunks": _count(db, "memory_chunks"),
            "embeddings": _count(db, "memory_embeddings"),
            "entities": _count(db, "memory_entities"),
            "relations": _count(db, "memory_relations"),
            "active_relations": _count_where(db, "memory_relations", "status = 'active'"),
            "uncertain_relations": _count_where(
                db,
                "memory_relations",
                "status = 'uncertain'",
            ),
            "rejected_relations": _count_where(
                db,
                "memory_relations",
                "status = 'rejected'",
            ),
            "superseded_relations": _count_where(
                db,
                "memory_relations",
                "status = 'superseded'",
            ),
            "relation_evidence": _count(db, "memory_relation_evidence"),
            "legacy_memories": _optional_count(db, "memories"),
            "legacy_rejected_memories": _optional_memory_status_count(db, "rejected"),
        }
        issues = [
            *_relation_evidence_issues(db),
            *_duplicate_alias_issues(db),
            *_duplicate_relation_group_issues(db),
            *_embedding_issues(db),
            *_source_chunk_issues(db),
            *_uncertain_relation_issues(db),
        ]
    return MemoryMaintenanceReport(stats=stats, issues=tuple(issues))


def format_memory_maintenance_report(
    report: MemoryMaintenanceReport,
    *,
    max_issues: int = 20,
) -> str:
    lines = ["KG maintenance report:", "", "Stats:"]
    for key, value in report.stats.items():
        lines.append(f"- {key}: {value}")

    if not report.issues:
        lines.extend(["", "Issues:", "- none"])
        return "\n".join(lines)

    lines.extend(["", "Issues:"])
    for issue in report.issues[:max_issues]:
        detail = one_line(issue.detail, limit=420)
        lines.append(
            f"- [{issue.severity}] {issue.code}: {issue.count} - {detail}"
        )
    if len(report.issues) > max_issues:
        lines.append(f"- ... {len(report.issues) - max_issues} more")
    return "\n".join(lines)


def _relation_evidence_issues(db: sqlite3.Connection) -> list[MemoryMaintenanceIssue]:
    count = _scalar(
        db,
        """
        select count(*)
        from memory_relations r
        left join memory_relation_evidence e on e.relation_id = r.id
        where r.status in ('active', 'uncertain') and e.id is null
        """,
    )
    if count == 0:
        return []
    sample = db.execute(
        """
        select r.id, r.fact_text
        from memory_relations r
        left join memory_relation_evidence e on e.relation_id = r.id
        where r.status in ('active', 'uncertain') and e.id is null
        order by r.id
        limit 3
        """
    ).fetchall()
    details = "; ".join(f"relation #{row['id']}: {row['fact_text']}" for row in sample)
    return [
        MemoryMaintenanceIssue(
            code="relations_without_evidence",
            severity="high",
            count=count,
            detail=f"Active/uncertain relations without evidence. {details}",
        )
    ]


def _duplicate_alias_issues(db: sqlite3.Connection) -> list[MemoryMaintenanceIssue]:
    rows = db.execute(
        """
        select normalized_alias, count(distinct entity_id) as entity_count
        from memory_entity_aliases
        group by normalized_alias
        having entity_count > 1
        order by entity_count desc, normalized_alias
        limit 5
        """
    ).fetchall()
    if not rows:
        return []
    total = _scalar(
        db,
        """
        select count(*)
        from (
            select normalized_alias
            from memory_entity_aliases
            group by normalized_alias
            having count(distinct entity_id) > 1
        )
        """,
    )
    detail = "; ".join(
        f"{row['normalized_alias']} -> {row['entity_count']} entities" for row in rows
    )
    return [
        MemoryMaintenanceIssue(
            code="duplicate_entity_aliases",
            severity="medium",
            count=total,
            detail=detail,
        )
    ]


def _duplicate_relation_group_issues(db: sqlite3.Connection) -> list[MemoryMaintenanceIssue]:
    rows = db.execute(
        """
        select source_entity_id, relation_type, target_entity_id, count(*) as relation_count
        from memory_relations
        where status in ('active', 'uncertain')
        group by source_entity_id, relation_type, target_entity_id
        having relation_count > 1
        order by relation_count desc
        limit 5
        """
    ).fetchall()
    if not rows:
        return []
    total = _scalar(
        db,
        """
        select count(*)
        from (
            select source_entity_id, relation_type, target_entity_id
            from memory_relations
            where status in ('active', 'uncertain')
            group by source_entity_id, relation_type, target_entity_id
            having count(*) > 1
        )
        """,
    )
    detail = "; ".join(
        f"{row['relation_type']} group {row['source_entity_id']}->{row['target_entity_id']} "
        f"has {row['relation_count']} facts"
        for row in rows
    )
    return [
        MemoryMaintenanceIssue(
            code="duplicate_relation_groups",
            severity="medium",
            count=total,
            detail=detail,
        )
    ]


def _embedding_issues(db: sqlite3.Connection) -> list[MemoryMaintenanceIssue]:
    chunks = _count(db, "memory_chunks")
    embedded = _scalar(db, "select count(distinct chunk_id) from memory_embeddings")
    missing = max(0, chunks - embedded)
    if missing == 0:
        return []
    return [
        MemoryMaintenanceIssue(
            code="chunks_without_embeddings",
            severity="low",
            count=missing,
            detail="Run /memory rebuild embeddings after enabling local embeddings.",
        )
    ]


def _source_chunk_issues(db: sqlite3.Connection) -> list[MemoryMaintenanceIssue]:
    count = _scalar(
        db,
        """
        select count(*)
        from memory_sources s
        left join memory_chunks c on c.source_id = s.id
        where c.id is null
        """,
    )
    if count == 0:
        return []
    return [
        MemoryMaintenanceIssue(
            code="sources_without_chunks",
            severity="low",
            count=count,
            detail="Some sources were ingested as metadata/noise and have no searchable chunks.",
        )
    ]


def _uncertain_relation_issues(db: sqlite3.Connection) -> list[MemoryMaintenanceIssue]:
    count = _count_where(db, "memory_relations", "status = 'uncertain'")
    if count == 0:
        return []
    return [
        MemoryMaintenanceIssue(
            code="uncertain_relations_need_review",
            severity="low",
            count=count,
            detail="Review with /memory inspect relation id, then forget or keep later.",
        )
    ]


def _optional_memory_status_count(db: sqlite3.Connection, status: str) -> int:
    if not _table_exists(db, "memories") or not _column_exists(db, "memories", "status"):
        return 0
    return _scalar(db, "select count(*) from memories where status = ?", (status,))


def _optional_count(db: sqlite3.Connection, table_name: str) -> int:
    if not _table_exists(db, table_name):
        return 0
    return _count(db, table_name)


def _count(db: sqlite3.Connection, table_name: str) -> int:
    return _scalar(db, f"select count(*) from {table_name}")


def _count_where(db: sqlite3.Connection, table_name: str, where_sql: str) -> int:
    return _scalar(db, f"select count(*) from {table_name} where {where_sql}")


def _scalar(
    db: sqlite3.Connection,
    sql: str,
    params: tuple[object, ...] = (),
) -> int:
    row = db.execute(sql, params).fetchone()
    return int(row[0] or 0)


def _table_exists(db: sqlite3.Connection, table_name: str) -> bool:
    row = db.execute(
        "select 1 from sqlite_master where type = 'table' and name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _column_exists(db: sqlite3.Connection, table_name: str, column_name: str) -> bool:
    return any(
        row["name"] == column_name
        for row in db.execute(f"pragma table_info({table_name})").fetchall()
    )
