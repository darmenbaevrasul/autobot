from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from kaliya.knowledge_graph import GraphFact, KnowledgeGraphStore, normalize_name
from kaliya.memory_schema import connect_memory_database, initialize_memory_schema
from kaliya.storage import one_line
from kaliya.text_safety import redact_sensitive_text
from kaliya.vector_memory import EmbeddingBackend, VectorMemoryStore


@dataclass(frozen=True)
class RetrievedMemoryChunk:
    chunk_id: int
    score: float
    title: str
    text: str
    source_type: str
    chunk_type: str
    channels: tuple[str, ...]


@dataclass(frozen=True)
class MemoryRetrievalResult:
    query: str
    chunks: tuple[RetrievedMemoryChunk, ...]
    graph_facts: tuple[GraphFact, ...]


class MemoryRetriever:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize_memory_schema(database_path)
        self._graph = KnowledgeGraphStore(database_path)
        self._vectors = VectorMemoryStore(database_path)

    def retrieve(
        self,
        query: str,
        *,
        embedding_backend: EmbeddingBackend | None = None,
        top_k: int = 8,
        graph_hops: int = 2,
    ) -> MemoryRetrievalResult:
        if top_k <= 0:
            return MemoryRetrievalResult(query=query, chunks=(), graph_facts=())

        chunks_by_id: dict[int, RetrievedMemoryChunk] = {}
        for chunk in self._fts_search(query, limit=top_k):
            chunks_by_id[chunk.chunk_id] = chunk

        if embedding_backend is not None:
            for vector_result in self._vectors.search(query, embedding_backend, limit=top_k):
                existing = chunks_by_id.get(vector_result.chunk_id)
                if existing is None:
                    chunks_by_id[vector_result.chunk_id] = RetrievedMemoryChunk(
                        chunk_id=vector_result.chunk_id,
                        score=vector_result.score,
                        title=vector_result.title,
                        text=vector_result.text,
                        source_type=vector_result.source_type,
                        chunk_type=vector_result.chunk_type,
                        channels=("vector",),
                    )
                else:
                    chunks_by_id[vector_result.chunk_id] = RetrievedMemoryChunk(
                        chunk_id=existing.chunk_id,
                        score=max(existing.score, vector_result.score) + 0.15,
                        title=existing.title,
                        text=existing.text,
                        source_type=existing.source_type,
                        chunk_type=existing.chunk_type,
                        channels=tuple(sorted({*existing.channels, "vector"})),
                    )

        chunks = tuple(
            sorted(chunks_by_id.values(), key=lambda item: item.score, reverse=True)[:top_k]
        )
        graph_facts = self._graph_facts_for_query(query, hops=graph_hops, limit=top_k)
        return MemoryRetrievalResult(query=query, chunks=chunks, graph_facts=graph_facts)

    def _fts_search(self, query: str, *, limit: int) -> tuple[RetrievedMemoryChunk, ...]:
        fts_query = fts_query_from_text(query)
        if not fts_query:
            return ()
        with connect_memory_database(self.database_path) as db:
            try:
                rows = db.execute(
                    """
                    select c.id, c.title, c.text, c.source_type, c.chunk_type,
                           bm25(memory_chunks_fts) as rank
                    from memory_chunks_fts
                    join memory_chunks c on c.id = memory_chunks_fts.rowid
                    where memory_chunks_fts match ?
                    order by rank
                    limit ?
                    """,
                    (fts_query, limit),
                ).fetchall()
            except Exception:
                return ()

        results: list[RetrievedMemoryChunk] = []
        for index, row in enumerate(rows):
            results.append(
                RetrievedMemoryChunk(
                    chunk_id=int(row["id"]),
                    score=1.0 / (index + 1),
                    title=str(row["title"]),
                    text=str(row["text"]),
                    source_type=str(row["source_type"]),
                    chunk_type=str(row["chunk_type"]),
                    channels=("fts",),
                )
            )
        return tuple(results)

    def _graph_facts_for_query(
        self,
        query: str,
        *,
        hops: int,
        limit: int,
    ) -> tuple[GraphFact, ...]:
        entity_ids = self._matching_entity_ids(query)
        facts: list[GraphFact] = []
        seen_relations: set[int] = set()
        for entity_id in entity_ids:
            for fact in self._graph.facts_near_entity(entity_id, hops=hops, limit=limit):
                if fact.relation.id in seen_relations:
                    continue
                seen_relations.add(fact.relation.id)
                facts.append(fact)
                if len(facts) >= limit:
                    return tuple(facts)
        return tuple(facts)

    def _matching_entity_ids(self, query: str) -> list[int]:
        normalized_query = normalize_name(query)
        if not normalized_query:
            return []
        with connect_memory_database(self.database_path) as db:
            rows = db.execute(
                """
                select e.id, e.canonical_name, a.alias
                from memory_entities e
                left join memory_entity_aliases a on a.entity_id = e.id
                order by length(coalesce(a.alias, e.canonical_name)) desc, e.confidence desc
                """
            ).fetchall()

        result: list[int] = []
        seen: set[int] = set()
        for row in rows:
            candidates = [str(row["canonical_name"])]
            if row["alias"]:
                candidates.append(str(row["alias"]))
            for candidate in candidates:
                normalized = normalize_name(candidate)
                if len(normalized) < 3:
                    continue
                if normalized in normalized_query and int(row["id"]) not in seen:
                    seen.add(int(row["id"]))
                    result.append(int(row["id"]))
                    break
        return result


def format_retrieved_memory(
    result: MemoryRetrievalResult,
    *,
    max_chars: int = 8000,
) -> str:
    if not result.chunks and not result.graph_facts:
        return ""

    lines = ["Relevant memory:"]
    if result.graph_facts:
        lines.extend(["", "Graph facts:"])
        for fact in result.graph_facts:
            relation = fact.relation
            fact_text = redact_sensitive_text(relation.fact_text)
            evidence = redact_sensitive_text(fact.evidence[0].quote) if fact.evidence else ""
            line = (
                f"- [relation #{relation.id}, depth={fact.depth}, "
                f"confidence={relation.confidence:.2f}] "
                f"{relation.source_name} --{relation.relation_type}-> "
                f"{relation.target_name}: {fact_text}"
            )
            if evidence:
                line += f" Evidence: {evidence}"
            lines.append(line)

    if result.chunks:
        lines.extend(["", "Memory chunks:"])
        for chunk in result.chunks:
            channels = "+".join(chunk.channels)
            title = redact_sensitive_text(chunk.title)
            text = redact_sensitive_text(chunk.text)
            lines.append(
                f"- [chunk #{chunk.chunk_id}, {channels}, score={chunk.score:.2f}, "
                f"{chunk.source_type}/{chunk.chunk_type}] "
                f"{title}: {one_line(text, limit=420)}"
            )

    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "..."


def fts_query_from_text(text: str) -> str:
    tokens = re.findall(r"[\wа-яёА-ЯЁ]{2,}", text.lower())
    tokens = [token for token in tokens if token not in FTS_STOP_WORDS]
    if not tokens:
        return ""
    unique: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        unique.append(token)
    return " OR ".join(f'"{token}"' for token in unique[:12])


FTS_STOP_WORDS = {
    "что",
    "как",
    "где",
    "это",
    "там",
    "тут",
    "для",
    "про",
    "мне",
    "тебе",
    "the",
    "and",
    "for",
    "with",
}
