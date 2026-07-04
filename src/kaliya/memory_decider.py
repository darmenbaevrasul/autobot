from __future__ import annotations

import json
import re
from dataclasses import dataclass

from kaliya.storage import MEMORY_IDEA, MEMORY_IMPORTANT, MEMORY_KINDS, memory_title_from_text


@dataclass(frozen=True)
class MemoryDecision:
    save: bool
    kind: str = MEMORY_IDEA
    title: str = ""
    body: str = ""


def explicit_memory_decision(text: str) -> MemoryDecision | None:
    value = text.strip()
    lower = value.lower()
    if lower.startswith(("/idea", "идея", "идею:", "idea:")):
        return MemoryDecision(
            save=True,
            kind=MEMORY_IDEA,
            title=memory_title_from_text(value, fallback="Idea"),
            body=_strip_marker(value),
        )
    if lower.startswith(("/important", "важно", "запомни", "remember:", "important:")):
        return MemoryDecision(
            save=True,
            kind=MEMORY_IMPORTANT,
            title=memory_title_from_text(value, fallback="Important"),
            body=_strip_marker(value),
        )
    return None


def build_memory_decision_prompt(
    *,
    user_text: str,
    assistant_answer: str,
    analysis: str = "",
) -> str:
    return (
        "Реши, нужно ли сохранить что-то в постоянную память личного помощника.\n"
        "Сохраняй только реально полезные идеи, планы, предпочтения, факты о пользователе, "
        "ссылки с ценным смыслом или важные выводы из видео/аудио.\n"
        "Не сохраняй обычный разговор, приветствия, случайные вопросы и мусор.\n"
        "Верни только JSON без пояснений:\n"
        '{"save": true|false, "kind": "idea|important", "title": "...", "body": "..."}\n\n'
        f"Сообщение пользователя:\n{user_text}\n\n"
        f"Анализ/контекст медиа:\n{analysis or '-'}\n\n"
        f"Ответ помощника:\n{assistant_answer}\n"
    )


def parse_memory_decision(text: str) -> MemoryDecision:
    payload = _extract_json(text)
    if not isinstance(payload, dict):
        return MemoryDecision(save=False)

    save = bool(payload.get("save"))
    kind = str(payload.get("kind") or MEMORY_IDEA).strip().lower()
    if kind not in MEMORY_KINDS:
        kind = MEMORY_IDEA
    title = str(payload.get("title") or "").strip()[:180]
    body = str(payload.get("body") or "").strip()
    if save and not body:
        save = False
    return MemoryDecision(save=save, kind=kind, title=title, body=body)


def _extract_json(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def _strip_marker(text: str) -> str:
    clean = re.sub(
        r"^/(idea|important|remember)\b\s*",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    clean = re.sub(
        r"^(идея|идею|важно|запомни|idea|important|remember)\s*[:\-]?\s*",
        "",
        clean.strip(),
        flags=re.IGNORECASE,
    )
    return clean.strip() or text.strip()
