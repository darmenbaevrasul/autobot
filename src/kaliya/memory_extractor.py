from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from kaliya.knowledge_graph import GraphEntity, GraphRelation, KnowledgeGraphStore
from kaliya.markdown_memory import extract_user_name
from kaliya.memory_decider import explicit_memory_decision
from kaliya.storage import one_line
from kaliya.text_safety import contains_secret_like_text, redact_sensitive_text


@dataclass(frozen=True)
class ExtractedEntity:
    name: str
    entity_type: str
    aliases: tuple[str, ...] = ()
    summary: str = ""
    confidence: float = 0.8


@dataclass(frozen=True)
class ExtractedRelation:
    source_name: str
    source_type: str
    relation_type: str
    target_name: str
    target_type: str
    fact_text: str
    evidence_quote: str
    confidence: float = 0.8
    status: str = "active"


@dataclass(frozen=True)
class MemoryExtraction:
    entities: tuple[ExtractedEntity, ...] = ()
    relations: tuple[ExtractedRelation, ...] = ()
    should_save: bool = False
    reason: str = ""


@dataclass(frozen=True)
class SavedGraphMemory:
    entities: tuple[GraphEntity, ...] = ()
    relations: tuple[GraphRelation, ...] = ()


def build_llm_memory_extraction_prompt(
    text: str,
    *,
    assistant_answer: str = "",
    analysis: str = "",
    max_chars: int = 6000,
) -> str:
    user_text = one_line(redact_sensitive_text(text), limit=max_chars)
    answer_text = (
        one_line(redact_sensitive_text(assistant_answer), limit=max_chars // 2)
        if assistant_answer
        else ""
    )
    analysis_text = (
        one_line(redact_sensitive_text(analysis), limit=max_chars // 2) if analysis else ""
    )
    parts = [
        "Extract durable memory facts for Kaliya's local Knowledge Graph.",
        "Return ONLY valid JSON, no markdown, no comments.",
        "",
        "Rules:",
        (
            "- Extract only stable facts, user preferences, project decisions, tasks, "
            "names, tools, and relationships worth remembering long-term."
        ),
        (
            "- Ignore casual chatter, praise, temporary mood, one-off wording, secrets, "
            "tokens, passwords, cookies, private keys, and full credentials."
        ),
        "- If text contains a secret value, do not extract that value or facts based on it.",
        "- Every relation must have a short evidence_quote copied from the user text or analysis.",
        (
            "- Use concise entity names. Use entity_type values like person, project, "
            "feature, source, technology, preference, task, file, tool."
        ),
        (
            "- Use relation_type in lowercase snake_case, for example wants, prefers, "
            "works_on, uses, needs, indexes, decided, dislikes, should."
        ),
        (
            "- confidence must be between 0 and 1. Use status active for clear facts "
            "and uncertain for weak guesses."
        ),
        "",
        "JSON schema:",
        "{",
        '  "should_save": true,',
        '  "reason": "short reason",',
        '  "entities": [',
        (
            '    {"name": "Kaliya", "entity_type": "project", '
            '"aliases": ["Калия"], "summary": "", "confidence": 0.9}'
        ),
        "  ],",
        '  "relations": [',
        (
            '    {"source_name": "Kaliya", "source_type": "project", '
            '"relation_type": "uses", "target_name": "Knowledge Graph Memory", '
            '"target_type": "feature", "fact_text": "Kaliya uses Knowledge Graph Memory.", '
            '"evidence_quote": "Knowledge Graph", "confidence": 0.9, "status": "active"}'
        ),
        "  ]",
        "}",
        "",
        "User text:",
        user_text,
    ]
    if analysis_text:
        parts.extend(["", "Analysis/context:", analysis_text])
    if answer_text:
        parts.extend(["", "Assistant answer:", answer_text])
    return "\n".join(parts)


def parse_llm_memory_extraction(
    text: str,
    *,
    min_confidence: float = 0.7,
    uncertain_confidence: float = 0.55,
) -> MemoryExtraction:
    payload = _json_object_from_text(text)
    if not isinstance(payload, dict):
        return MemoryExtraction(reason="invalid_json")

    entities: dict[tuple[str, str], ExtractedEntity] = {}
    for raw_entity in _as_list(payload.get("entities")):
        entity = _parse_extracted_entity(raw_entity, min_confidence=uncertain_confidence)
        if entity is None:
            continue
        key = (entity.name, entity.entity_type)
        existing = entities.get(key)
        if existing is None or entity.confidence >= existing.confidence:
            entities[key] = entity

    relations: dict[tuple[str, str, str, str], ExtractedRelation] = {}
    for raw_relation in _as_list(payload.get("relations")):
        relation = _parse_extracted_relation(
            raw_relation,
            min_confidence=min_confidence,
            uncertain_confidence=uncertain_confidence,
        )
        if relation is None:
            continue
        relations[
            (
                relation.source_name,
                relation.relation_type,
                relation.target_name,
                relation.fact_text,
            )
        ] = relation
        for entity in (
            ExtractedEntity(
                name=relation.source_name,
                entity_type=relation.source_type,
                confidence=relation.confidence,
            ),
            ExtractedEntity(
                name=relation.target_name,
                entity_type=relation.target_type,
                confidence=relation.confidence,
            ),
        ):
            key = (entity.name, entity.entity_type)
            existing = entities.get(key)
            if existing is None or entity.confidence > existing.confidence:
                entities[key] = entity

    should_save = bool(payload.get("should_save")) or bool(relations)
    reason = one_line(str(payload.get("reason") or "llm_extraction"), limit=160)
    return MemoryExtraction(
        entities=tuple(entities.values()),
        relations=tuple(relations.values()),
        should_save=should_save,
        reason=reason,
    )


def merge_memory_extractions(*extractions: MemoryExtraction | None) -> MemoryExtraction:
    entities: dict[tuple[str, str], ExtractedEntity] = {}
    relations: dict[tuple[str, str, str, str], ExtractedRelation] = {}
    reasons: list[str] = []

    for extraction in extractions:
        if extraction is None:
            continue
        if extraction.reason:
            reasons.append(extraction.reason)
        for entity in extraction.entities:
            key = (entity.name, entity.entity_type)
            current = entities.get(key)
            if current is None or entity.confidence >= current.confidence:
                aliases = tuple(
                    dict.fromkeys([*(current.aliases if current else ()), *entity.aliases])
                )
                entities[key] = ExtractedEntity(
                    name=entity.name,
                    entity_type=entity.entity_type,
                    aliases=aliases,
                    summary=entity.summary or (current.summary if current else ""),
                    confidence=entity.confidence,
                )
        for relation in extraction.relations:
            key = (
                relation.source_name,
                relation.relation_type,
                relation.target_name,
                relation.fact_text,
            )
            current = relations.get(key)
            if current is None or relation.confidence >= current.confidence:
                relations[key] = relation

    return MemoryExtraction(
        entities=tuple(entities.values()),
        relations=tuple(relations.values()),
        should_save=bool(relations),
        reason=", ".join(dict.fromkeys(reason for reason in reasons if reason)),
    )


class RuleBasedMemoryExtractor:
    def extract(
        self,
        text: str,
        *,
        assistant_answer: str = "",
        analysis: str = "",
    ) -> MemoryExtraction:
        del assistant_answer, analysis
        clean_text = text.strip()
        if not clean_text:
            return MemoryExtraction()

        collector = _ExtractionCollector(clean_text)
        collector.add_entity(
            "Пользователь",
            "person",
            aliases=("владелец", "owner", "user"),
            confidence=0.9,
        )
        collector.add_entity("Kaliya", "project", aliases=("Калия",), confidence=0.95)

        self._extract_name(clean_text, collector)
        self._extract_explicit_memory(clean_text, collector)
        self._extract_project_memory_decisions(clean_text, collector)
        self._extract_preferences(clean_text, collector)

        return collector.to_extraction()

    def _extract_name(self, text: str, collector: _ExtractionCollector) -> None:
        name = extract_user_name(text)
        if not name:
            return
        collector.add_entity(name, "person", aliases=(name,), confidence=0.95)
        collector.add_relation(
            source_name="Пользователь",
            source_type="person",
            relation_type="has_name",
            target_name=name,
            target_type="person",
            fact_text=f"Пользователь представился как {name}.",
            evidence_quote=text,
            confidence=0.95,
        )

    def _extract_explicit_memory(self, text: str, collector: _ExtractionCollector) -> None:
        decision = explicit_memory_decision(text)
        if decision is None or not decision.save:
            return
        title = decision.title or one_line(decision.body, limit=80) or "Memory"
        entity_type = "idea" if decision.kind == "idea" else "important"
        collector.add_entity(title, entity_type, confidence=0.9)
        collector.add_relation(
            source_name="Пользователь",
            source_type="person",
            relation_type="mentioned",
            target_name=title,
            target_type=entity_type,
            fact_text=decision.body,
            evidence_quote=text,
            confidence=0.9,
        )

    def _extract_project_memory_decisions(
        self,
        text: str,
        collector: _ExtractionCollector,
    ) -> None:
        lowered = text.lower()
        if not _mentions_memory_system(lowered):
            return

        collector.add_entity(
            "Knowledge Graph Memory",
            "feature",
            aliases=("KG memory", "граф памяти", "knowledge graph"),
            confidence=0.95,
        )
        collector.add_entity(
            "Memory System",
            "feature",
            aliases=("память Калии", "memory"),
            confidence=0.9,
        )
        collector.add_relation(
            source_name="Kaliya",
            source_type="project",
            relation_type="needs",
            target_name="Memory System",
            target_type="feature",
            fact_text="Kaliya получает новую систему долговременной памяти.",
            evidence_quote=text,
            confidence=0.85,
        )

        if "knowledge graph" in lowered or "граф" in lowered:
            collector.add_relation(
                source_name="Kaliya",
                source_type="project",
                relation_type="uses",
                target_name="Knowledge Graph Memory",
                target_type="feature",
                fact_text="Kaliya memory upgrade starts with Knowledge Graph.",
                evidence_quote=text,
                confidence=0.9,
            )

        if _has_any(lowered, ("sql", "sqlite", "старые разговор", "старые чат")):
            collector.add_entity(
                "SQLite Chat History",
                "source",
                aliases=("SQL chats", "старые SQL-чаты", "старые разговоры"),
                confidence=0.9,
            )
            collector.add_relation(
                source_name="Memory System",
                source_type="feature",
                relation_type="indexes",
                target_name="SQLite Chat History",
                target_type="source",
                fact_text="Memory System должен индексировать старые SQLite-чаты.",
                evidence_quote=text,
                confidence=0.9,
            )

        if _has_any(lowered, ("markdown", "memory/*.md", "мемори")):
            collector.add_entity(
                "Markdown Memory",
                "source",
                aliases=("memory/*.md", "Markdown"),
                confidence=0.9,
            )
            collector.add_relation(
                source_name="Memory System",
                source_type="feature",
                relation_type="indexes",
                target_name="Markdown Memory",
                target_type="source",
                fact_text="Memory System должен индексировать Markdown memory files.",
                evidence_quote=text,
                confidence=0.86,
            )

        if _has_any(lowered, ("локал", "локальн", "вектор", "embedding", "embeddings")):
            collector.add_entity(
                "Local Vector Embeddings",
                "technology",
                aliases=("локальные векторы", "local embeddings", "embeddings"),
                confidence=0.9,
            )
            collector.add_relation(
                source_name="Memory System",
                source_type="feature",
                relation_type="uses",
                target_name="Local Vector Embeddings",
                target_type="technology",
                fact_text="Memory System должен использовать локальные векторы.",
                evidence_quote=text,
                confidence=0.9,
            )

        if _has_any(lowered, ("сама", "авто", "autosave", "автосохран")):
            collector.add_entity(
                "Automatic Memory Saving",
                "feature",
                aliases=("autosave", "автосохранение"),
                confidence=0.9,
            )
            collector.add_relation(
                source_name="Kaliya",
                source_type="project",
                relation_type="should",
                target_name="Automatic Memory Saving",
                target_type="feature",
                fact_text="Kaliya должна сама сохранять важные факты в память.",
                evidence_quote=text,
                confidence=0.88,
            )

    def _extract_preferences(self, text: str, collector: _ExtractionCollector) -> None:
        lowered = text.lower()
        positive_match = re.search(r"\b(?:я\s+)?хочу\s+(.+)", text, flags=re.IGNORECASE)
        negative_match = re.search(
            r"\b(?:не\s+хочу|не\s+надо|не\s+делай)\s+(.+)",
            text,
            flags=re.IGNORECASE,
        )

        if negative_match:
            target = one_line(negative_match.group(1), limit=90)
            collector.add_entity(target, "preference", confidence=0.75)
            collector.add_relation(
                source_name="Пользователь",
                source_type="person",
                relation_type="dislikes",
                target_name=target,
                target_type="preference",
                fact_text=f"Пользователь не хочет: {target}.",
                evidence_quote=text,
                confidence=0.75,
            )
            return

        if positive_match and not _mentions_memory_system(lowered):
            target = one_line(positive_match.group(1), limit=90)
            collector.add_entity(target, "preference", confidence=0.72)
            collector.add_relation(
                source_name="Пользователь",
                source_type="person",
                relation_type="wants",
                target_name=target,
                target_type="preference",
                fact_text=f"Пользователь хочет: {target}.",
                evidence_quote=text,
                confidence=0.72,
                status="uncertain",
            )


def save_extraction_to_graph(
    graph: KnowledgeGraphStore,
    extraction: MemoryExtraction,
    *,
    source_id: int | None = None,
    episode_id: int | None = None,
    chunk_id: int | None = None,
) -> SavedGraphMemory:
    saved_entities: dict[tuple[str, str], GraphEntity] = {}
    for entity in extraction.entities:
        saved = graph.upsert_entity(
            canonical_name=entity.name,
            entity_type=entity.entity_type,
            aliases=list(entity.aliases),
            summary=entity.summary,
            source_id=source_id,
            confidence=entity.confidence,
        )
        saved_entities[(entity.name, entity.entity_type)] = saved

    saved_relations: list[GraphRelation] = []
    for relation in extraction.relations:
        source = saved_entities.get((relation.source_name, relation.source_type))
        if source is None:
            source = graph.upsert_entity(
                canonical_name=relation.source_name,
                entity_type=relation.source_type,
                source_id=source_id,
                confidence=relation.confidence,
            )
            saved_entities[(relation.source_name, relation.source_type)] = source
        target = saved_entities.get((relation.target_name, relation.target_type))
        if target is None:
            target = graph.upsert_entity(
                canonical_name=relation.target_name,
                entity_type=relation.target_type,
                source_id=source_id,
                confidence=relation.confidence,
            )
            saved_entities[(relation.target_name, relation.target_type)] = target

        saved_relations.append(
            graph.upsert_relation(
                source_entity_id=source.id,
                relation_type=relation.relation_type,
                target_entity_id=target.id,
                fact_text=relation.fact_text,
                source_id=source_id,
                episode_id=episode_id,
                chunk_id=chunk_id,
                confidence=relation.confidence,
                status=relation.status,
                evidence_quote=relation.evidence_quote,
            )
        )

    return SavedGraphMemory(
        entities=tuple(saved_entities.values()),
        relations=tuple(saved_relations),
    )


@dataclass
class _ExtractionCollector:
    text: str
    entities: dict[tuple[str, str], ExtractedEntity] = field(default_factory=dict)
    relations: dict[tuple[str, str, str, str], ExtractedRelation] = field(default_factory=dict)
    reasons: set[str] = field(default_factory=set)

    def add_entity(
        self,
        name: str,
        entity_type: str,
        *,
        aliases: tuple[str, ...] = (),
        summary: str = "",
        confidence: float = 0.8,
    ) -> None:
        if contains_secret_like_text(name, summary, *aliases):
            return

        key = (name, entity_type)
        current = self.entities.get(key)
        if current is None or confidence >= current.confidence:
            merged_aliases = tuple(dict.fromkeys([*(current.aliases if current else ()), *aliases]))
            self.entities[key] = ExtractedEntity(
                name=name,
                entity_type=entity_type,
                aliases=merged_aliases,
                summary=summary or (current.summary if current else ""),
                confidence=confidence,
            )

    def add_relation(
        self,
        *,
        source_name: str,
        source_type: str,
        relation_type: str,
        target_name: str,
        target_type: str,
        fact_text: str,
        evidence_quote: str,
        confidence: float,
        status: str = "active",
    ) -> None:
        if contains_secret_like_text(
            source_name,
            target_name,
            fact_text,
            evidence_quote,
        ):
            return

        self.add_entity(source_name, source_type, confidence=confidence)
        self.add_entity(target_name, target_type, confidence=confidence)
        key = (source_name, relation_type, target_name, fact_text)
        self.relations[key] = ExtractedRelation(
            source_name=source_name,
            source_type=source_type,
            relation_type=relation_type,
            target_name=target_name,
            target_type=target_type,
            fact_text=fact_text,
            evidence_quote=evidence_quote,
            confidence=confidence,
            status=status,
        )
        self.reasons.add(relation_type)

    def to_extraction(self) -> MemoryExtraction:
        return MemoryExtraction(
            entities=tuple(self.entities.values()),
            relations=tuple(self.relations.values()),
            should_save=bool(self.relations),
            reason=", ".join(sorted(self.reasons)),
        )


def _mentions_memory_system(lowered: str) -> bool:
    return _has_any(
        lowered,
        (
            "памят",
            "memory",
            "rag",
            "knowledge graph",
            "граф",
            "вектор",
            "embedding",
            "sql",
            "sqlite",
            "markdown",
        ),
    )


def _has_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


def _json_object_from_text(text: str) -> dict[str, Any] | None:
    clean = text.strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\s*```$", "", clean)
    try:
        parsed = json.loads(clean)
    except json.JSONDecodeError:
        start = clean.find("{")
        end = clean.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(clean[start : end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _parse_extracted_entity(
    value: object,
    *,
    min_confidence: float,
) -> ExtractedEntity | None:
    if not isinstance(value, dict):
        return None
    name = _clean_entity_name(value.get("name"))
    entity_type = _clean_entity_type(value.get("entity_type") or value.get("type"))
    confidence = _confidence(value.get("confidence"), default=0.7)
    if not name or confidence < min_confidence:
        return None
    aliases = tuple(
        alias
        for alias in (_clean_entity_name(item) for item in _as_list(value.get("aliases")))
        if alias and alias != name
    )
    summary = one_line(str(value.get("summary") or ""), limit=240)
    if contains_secret_like_text(name, summary, *aliases):
        return None
    return ExtractedEntity(
        name=name,
        entity_type=entity_type,
        aliases=aliases,
        summary=summary,
        confidence=confidence,
    )


def _parse_extracted_relation(
    value: object,
    *,
    min_confidence: float,
    uncertain_confidence: float,
) -> ExtractedRelation | None:
    if not isinstance(value, dict):
        return None
    confidence = _confidence(value.get("confidence"), default=0.65)
    if confidence < uncertain_confidence:
        return None

    source_name = _clean_entity_name(value.get("source_name"))
    source_type = _clean_entity_type(value.get("source_type"))
    relation_type = _clean_relation_type(value.get("relation_type") or value.get("type"))
    target_name = _clean_entity_name(value.get("target_name"))
    target_type = _clean_entity_type(value.get("target_type"))
    fact_text = one_line(str(value.get("fact_text") or ""), limit=360)
    evidence_quote = one_line(str(value.get("evidence_quote") or ""), limit=360)
    if not all((source_name, relation_type, target_name, fact_text, evidence_quote)):
        return None
    if contains_secret_like_text(source_name, target_name, fact_text, evidence_quote):
        return None

    raw_status = str(value.get("status") or "").strip().lower()
    status = "active" if confidence >= min_confidence else "uncertain"
    if raw_status == "uncertain":
        status = "uncertain"
    if raw_status in {"rejected", "superseded"}:
        return None

    return ExtractedRelation(
        source_name=source_name,
        source_type=source_type,
        relation_type=relation_type,
        target_name=target_name,
        target_type=target_type,
        fact_text=fact_text,
        evidence_quote=evidence_quote,
        confidence=confidence,
        status=status,
    )


def _as_list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _clean_entity_name(value: object) -> str:
    return one_line(str(value or "").strip().strip(".,!?;:()[]{}'\""), limit=120)


def _clean_entity_type(value: object) -> str:
    clean = str(value or "unknown").strip().lower().replace("-", "_").replace(" ", "_")
    clean = re.sub(r"[^a-z0-9_]", "", clean)
    return clean[:64] or "unknown"


def _clean_relation_type(value: object) -> str:
    clean = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    clean = re.sub(r"[^a-z0-9_]", "", clean)
    return clean[:64]


def _confidence(value: object, *, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return max(0.0, min(1.0, parsed))
