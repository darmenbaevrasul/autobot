from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AutopostQueueItem:
    url: str | None = None
    caption: str = ""
    prompt: str = ""
    kind: str = "manual"
    holiday_key: str | None = None

    @property
    def has_content(self) -> bool:
        return bool((self.url or "").strip() or self.caption.strip() or self.prompt.strip())

    def to_payload(self) -> dict[str, str]:
        payload: dict[str, str] = {}
        if self.url:
            payload["url"] = self.url
        if self.caption:
            payload["caption"] = self.caption
        if self.prompt:
            payload["prompt"] = self.prompt
        if self.kind and self.kind != "manual":
            payload["kind"] = self.kind
        if self.holiday_key:
            payload["holiday_key"] = self.holiday_key
        return payload


def load_autopost_queue(path: Path) -> list[AutopostQueueItem]:
    payload = _read_json(path, default=[])
    raw_items: object
    if isinstance(payload, dict):
        raw_items = payload.get("queue", [])
    else:
        raw_items = payload

    if not isinstance(raw_items, list):
        return []

    items: list[AutopostQueueItem] = []
    for raw_item in raw_items:
        item = _parse_queue_item(raw_item)
        if item and item.has_content:
            items.append(item)
    return items


def save_autopost_queue(path: Path, items: list[AutopostQueueItem]) -> None:
    _write_json(path, [item.to_payload() for item in items])


def append_autopost_queue_item(path: Path, item: AutopostQueueItem) -> int:
    items = load_autopost_queue(path)
    items.append(item)
    save_autopost_queue(path, items)
    return len(items)


def remove_autopost_queue_item(path: Path, item: AutopostQueueItem) -> int:
    items = load_autopost_queue(path)
    for index, existing in enumerate(items):
        if existing == item:
            del items[index]
            save_autopost_queue(path, items)
            break
    return len(load_autopost_queue(path))


def load_autopost_state(path: Path) -> dict[str, Any]:
    payload = _read_json(path, default={})
    return payload if isinstance(payload, dict) else {}


def save_autopost_state(path: Path, state: dict[str, Any]) -> None:
    _write_json(path, state)


def append_autopost_history(path: Path, entry: dict[str, Any], *, limit: int = 300) -> None:
    payload = _read_json(path, default=[])
    history = payload if isinstance(payload, list) else []
    history.append(entry)
    if limit > 0:
        history = history[-limit:]
    _write_json(path, history)


def seconds_until_next_autopost(
    state: dict[str, Any],
    *,
    interval_seconds: int,
    now: datetime | None = None,
) -> int:
    last_run_at = parse_datetime(state.get("last_attempt_at")) or parse_datetime(
        state.get("last_post_at")
    )
    if last_run_at is None:
        return 0

    current = now or datetime.now(UTC)
    elapsed = int((current - last_run_at).total_seconds())
    return max(0, interval_seconds - elapsed)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def parse_datetime(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _parse_queue_item(raw_item: object) -> AutopostQueueItem | None:
    if isinstance(raw_item, str):
        return AutopostQueueItem(caption=raw_item.strip())
    if not isinstance(raw_item, dict):
        return None

    url = _clean_optional_string(raw_item.get("url"))
    caption = _clean_optional_string(raw_item.get("caption"))
    text = _clean_optional_string(raw_item.get("text"))
    prompt = _clean_optional_string(raw_item.get("prompt"))
    kind = _clean_optional_string(raw_item.get("kind")) or "manual"
    holiday_key = _clean_optional_string(raw_item.get("holiday_key"))
    return AutopostQueueItem(
        url=url,
        caption=caption or text or "",
        prompt=prompt or "",
        kind=kind[:32],
        holiday_key=holiday_key,
    )


def _read_json(path: Path, *, default: object) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, json.JSONDecodeError):
        return default


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temp_path.replace(path)


def _clean_optional_string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None
