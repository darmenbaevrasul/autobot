from __future__ import annotations

import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

DELETE_CONFIRMATIONS = {"да", "да удалить"}
DELETE_VERBS = (
    "удали",
    "удалить",
    "сотри",
    "стереть",
    "убери",
    "delete",
    "remove",
)
PROTECTED_ROOT_NAMES = {".git", ".venv", "data", "logs"}
PROTECTED_SECRET_NAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    "id_rsa",
    "id_ed25519",
    "known_hosts",
}
PROTECTED_SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".crt", ".cert", ".cer")
PATH_TOKEN_RE = re.compile(r"[^\s]+", re.UNICODE)
QUOTED_PATH_RE = re.compile(r"[`'\"]([^`'\"]+)[`'\"]")


@dataclass(frozen=True)
class DeletePlan:
    targets: list[Path]
    blocked: list[str]
    missing: list[str]


@dataclass(frozen=True)
class PendingDeleteRequest:
    targets: list[Path]
    created_at: float


@dataclass(frozen=True)
class DeleteResult:
    deleted: list[Path]
    blocked: list[str]
    missing: list[str]
    errors: list[str]


class PendingDeleteManager:
    def __init__(
        self,
        workspace_root: Path,
        *,
        ttl_seconds: int = 0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._workspace_root = workspace_root.resolve()
        self._ttl_seconds = ttl_seconds
        self._clock = clock or time.monotonic
        self._pending: dict[int, PendingDeleteRequest] = {}

    def get(self, chat_id: int) -> PendingDeleteRequest | None:
        pending = self._pending.get(chat_id)
        if pending is not None and self.is_expired(pending):
            self._pending.pop(chat_id, None)
            return None
        return pending

    def create(self, chat_id: int, targets: list[Path]) -> PendingDeleteRequest:
        pending = PendingDeleteRequest(targets=targets, created_at=float(self._clock()))
        self._pending[chat_id] = pending
        return pending

    def cancel(self, chat_id: int) -> None:
        self._pending.pop(chat_id, None)

    def confirm(self, chat_id: int) -> DeleteResult:
        pending = self._pending.pop(chat_id)
        return delete_paths(pending.targets, self._workspace_root)

    def is_expired(self, pending: PendingDeleteRequest) -> bool:
        if self._ttl_seconds <= 0:
            return False
        return float(self._clock()) - pending.created_at > self._ttl_seconds


def is_delete_request(text: str) -> bool:
    lowered = text.lower()
    return any(verb in lowered for verb in DELETE_VERBS)


def is_delete_confirmation(text: str) -> bool:
    return text.strip().lower() in DELETE_CONFIRMATIONS


def build_delete_plan(text: str, workspace_root: Path) -> DeletePlan:
    root = workspace_root.resolve()
    targets: list[Path] = []
    blocked: list[str] = []
    missing: list[str] = []
    seen: set[Path] = set()

    candidates = _extract_delete_candidates(text)
    if not candidates:
        return DeletePlan(
            targets=[],
            blocked=[],
            missing=["укажи путь к файлу или папке внутри workspace"],
        )

    for candidate in candidates:
        resolved = _resolve_candidate(root, candidate)
        if not _is_inside(root, resolved):
            blocked.append(f"{candidate}: вне workspace")
            continue
        if _is_protected_delete_path(root, resolved):
            blocked.append(f"{_relative_or_name(root, resolved)}: защищённый путь")
            continue
        if not resolved.exists():
            missing.append(f"{_relative_or_name(root, resolved)}: не найдено")
            continue
        if resolved not in seen:
            seen.add(resolved)
            targets.append(resolved)

    return DeletePlan(targets=targets, blocked=blocked, missing=missing)


def delete_paths(paths: list[Path], workspace_root: Path) -> DeleteResult:
    root = workspace_root.resolve()
    deleted: list[Path] = []
    blocked: list[str] = []
    missing: list[str] = []
    errors: list[str] = []
    unique = sorted(set(paths), key=lambda path: len(path.parts), reverse=True)

    for path in unique:
        resolved = path.resolve()
        if not _is_inside(root, resolved):
            blocked.append(f"{path}: вне workspace")
            continue
        if _is_protected_delete_path(root, resolved):
            blocked.append(f"{_relative_or_name(root, resolved)}: защищённый путь")
            continue
        if not resolved.exists():
            missing.append(f"{_relative_or_name(root, resolved)}: не найдено")
            continue

        try:
            if resolved.is_dir() and not resolved.is_symlink():
                shutil.rmtree(resolved)
            else:
                resolved.unlink()
            deleted.append(resolved)
        except OSError as exc:
            errors.append(f"{_relative_or_name(root, resolved)}: {exc}")

    return DeleteResult(deleted=deleted, blocked=blocked, missing=missing, errors=errors)


def format_delete_plan(plan: DeletePlan, workspace_root: Path, *, ttl_seconds: int) -> str:
    parts: list[str] = []
    if plan.targets:
        parts.append("Удаление требует подтверждения.")
        parts.append("Будет удалено:")
        parts.extend(f"- {_relative_or_name(workspace_root, path)}" for path in plan.targets)
        parts.append("")
        if ttl_seconds > 0:
            minutes = max(1, ttl_seconds // 60)
            parts.append(f"Напиши `да` или `да удалить` в течение {minutes} минут.")
        else:
            parts.append(
                "Напиши `да` или `да удалить` следующим сообщением, когда будешь готов."
            )
    if plan.blocked:
        parts.append("")
        parts.append("Заблокировано:")
        parts.extend(f"- {item}" for item in plan.blocked)
    if plan.missing:
        parts.append("")
        parts.append("Не найдено или не понял путь:")
        parts.extend(f"- {item}" for item in plan.missing)
    return "\n".join(part for part in parts if part != "")


def format_delete_result(result: DeleteResult, workspace_root: Path) -> str:
    parts: list[str] = []
    if result.deleted:
        parts.append("Удалено:")
        parts.extend(f"- {_relative_or_name(workspace_root, path)}" for path in result.deleted)
    if result.blocked:
        parts.append("")
        parts.append("Заблокировано:")
        parts.extend(f"- {item}" for item in result.blocked)
    if result.missing:
        parts.append("")
        parts.append("Уже не найдено:")
        parts.extend(f"- {item}" for item in result.missing)
    if result.errors:
        parts.append("")
        parts.append("Ошибки удаления:")
        parts.extend(f"- {item}" for item in result.errors)
    return "\n".join(part for part in parts if part != "") or "Нечего удалять."


def _extract_delete_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    quoted_spans: list[tuple[int, int]] = []
    for match in QUOTED_PATH_RE.finditer(text):
        value = _clean_candidate(match.group(1))
        if value:
            candidates.append(value)
            quoted_spans.append(match.span())

    def inside_quoted(index: int) -> bool:
        return any(start <= index < end for start, end in quoted_spans)

    lowered_verbs = set(DELETE_VERBS)
    for match in PATH_TOKEN_RE.finditer(text):
        if inside_quoted(match.start()):
            continue
        token = _clean_candidate(match.group(0))
        lowered = token.lower()
        if not token or lowered in lowered_verbs:
            continue
        if _looks_like_path_token(token):
            candidates.append(token)

    result: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            result.append(candidate)
    return result


def _looks_like_path_token(token: str) -> bool:
    lowered = token.lower()
    if "/" in token or "\\" in token:
        return True
    if lowered in PROTECTED_ROOT_NAMES:
        return True
    if lowered.startswith(".env") or lowered in {".git", ".venv"}:
        return True
    return "." in token


def _clean_candidate(value: str) -> str:
    cleaned = value.strip().strip(",;:!?()[]{}<>")
    while len(cleaned) > 1 and cleaned.endswith("."):
        cleaned = cleaned[:-1]
    return cleaned


def _resolve_candidate(root: Path, candidate: str) -> Path:
    path = Path(candidate)
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _is_protected_delete_path(root: Path, path: Path) -> bool:
    if path == root:
        return True

    try:
        relative = path.relative_to(root)
    except ValueError:
        return True

    lower_parts = [part.lower() for part in relative.parts]
    if not lower_parts:
        return True
    if lower_parts[0] in PROTECTED_ROOT_NAMES:
        return True
    if any(part.startswith(".env") for part in lower_parts):
        return True

    name = path.name.lower()
    return (
        name in PROTECTED_SECRET_NAMES
        or name.startswith(".env")
        or name.endswith(PROTECTED_SECRET_SUFFIXES)
    )


def _relative_or_name(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name or str(path)


def _is_inside(root: Path, path: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True
