from __future__ import annotations

from kaliya.memory_decider import explicit_memory_decision, parse_memory_decision
from kaliya.storage import MEMORY_IDEA, MEMORY_IMPORTANT


def test_explicit_memory_decision_for_idea_and_important() -> None:
    idea = explicit_memory_decision("идея: сделать видео анализ")
    important = explicit_memory_decision("важно: отвечать кратко")

    assert idea is not None
    assert idea.kind == MEMORY_IDEA
    assert idea.body == "сделать видео анализ"
    assert important is not None
    assert important.kind == MEMORY_IMPORTANT


def test_parse_memory_decision_json() -> None:
    decision = parse_memory_decision(
        '{"save": true, "kind": "important", "title": "pref", "body": "short answers"}'
    )

    assert decision.save is True
    assert decision.kind == MEMORY_IMPORTANT
    assert decision.title == "pref"
