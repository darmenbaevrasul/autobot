from __future__ import annotations

import hashlib
import os
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path

EDIT_VERBS = (
    "создай",
    "сделай",
    "измени",
    "поменяй",
    "исправь",
    "добавь",
    "обнови",
    "настрой",
    "запиши",
    "перепиши",
    "скачай",
    "сохрани",
    "подготовь",
    "собери",
    "упакуй",
    "конвертируй",
    "преобразуй",
    "отправь",
    "пришли",
    "скинь",
    "сгенерируй",
    "генерируй",
    "нарисуй",
)

PROJECT_HINTS = (
    "файл",
    "файлик",
    "проект",
    "папк",
    "код",
    "документ",
    "док",
    "word",
    "readme",
    "generated",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".md",
    ".json",
    ".css",
    ".html",
    ".htm",
    ".env",
    ".doc",
    ".docx",
    ".pdf",
    ".rtf",
    ".txt",
    ".csv",
    ".xlsx",
    ".xls",
    ".pptx",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".zip",
    "docx",
    "pdf",
    "txt",
    "csv",
    "xlsx",
    "png",
    "jpg",
    "jpeg",
    "zip",
    "html",
    "скач",
    "конверт",
    "/",
)

MEMORY_HINTS = (
    "меня зовут",
    "меня завут",
    "меня завуть",
    "зови меня",
    "можешь меня звать",
    "обращайся ко мне",
    "знакомит",
    "обо мне",
    "про меня",
    "запомни",
    "характер",
    "манер",
    "цундер",
    "официальн",
    "persona.md",
    "personal.md",
    "user.md",
    "projects.md",
    "conversation.md",
)

EXCLUDED_DIRS = {
    ".git",
    ".kaliya_input",
    ".venv",
    ".cache",
    ".cargo",
    ".rustup",
    ".npm",
    ".bun",
    ".gradle",
    ".android",
    ".pub-cache",
    ".wine",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".next",
    "dist",
    "build",
}

EXCLUDED_PREFIXES = {
    "data",
    "logs",
    ".local/flutter",
    ".local/share/Steam",
    ".local/share/Trash",
    ".local/share/TelegramDesktop/tdata",
    ".local/share/PrismLauncher/assets",
    ".local/share/PrismLauncher/java",
    ".local/share/PrismLauncher/libraries",
    ".local/share/PrismLauncher/meta",
    ".local/share/flatpak",
    ".local/state",
    ".var",
    ".mozilla",
    ".config/BraveSoftware",
    ".config/Code/Cache",
    ".config/Code/CachedData",
    ".config/Cursor/Cache",
    ".config/Cursor/CachedData",
    ".config/VSCodium/Cache",
    ".config/VSCodium/CachedData",
    ".config/VSCodium/User/workspaceStorage",
    ".config/chromium",
    ".config/google-chrome",
}


@dataclass(frozen=True)
class FileFingerprint:
    size: int
    digest: str


@dataclass(frozen=True)
class WorkspaceSyncResult:
    changed: list[str]
    ignored_deletions: list[str]
    skipped: list[str]


def is_direct_workspace_request(text: str) -> bool:
    lowered = text.lower()
    if any(hint in lowered for hint in MEMORY_HINTS):
        return True
    return any(verb in lowered for verb in EDIT_VERBS) and any(
        hint in lowered for hint in PROJECT_HINTS
    )


def prepare_workspace_mirror(
    source_root: Path,
    mirror_root: Path,
    *,
    max_file_bytes: int,
) -> dict[str, FileFingerprint]:
    source_root = source_root.resolve()
    mirror_root.mkdir(parents=True, exist_ok=True)
    skipped: set[str] = set()

    for dirpath, dirnames, filenames in os.walk(source_root):
        current = Path(dirpath)
        relative_dir = current.relative_to(source_root)
        dirnames[:] = [
            name
            for name in dirnames
            if not _is_excluded(relative_dir / name) and name not in EXCLUDED_DIRS
        ]

        target_dir = mirror_root / relative_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        for filename in filenames:
            source = current / filename
            relative = relative_dir / filename
            if _is_excluded(relative):
                continue
            try:
                source_stat = source.stat()
            except OSError:
                skipped.add(str(relative))
                continue
            if not stat.S_ISREG(source_stat.st_mode):
                skipped.add(str(relative))
                continue
            size = source_stat.st_size
            if size > max_file_bytes:
                skipped.add(str(relative))
                continue
            target = mirror_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(source, target)
            except OSError:
                skipped.add(str(relative))
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass

    snapshot = snapshot_workspace(mirror_root)
    for item in skipped:
        snapshot[f"__skipped__/{item}"] = FileFingerprint(size=0, digest="")
    return snapshot


def snapshot_workspace(root: Path) -> dict[str, FileFingerprint]:
    result: dict[str, FileFingerprint] = {}
    root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        relative_dir = current.relative_to(root)
        dirnames[:] = [
            name
            for name in dirnames
            if not _is_excluded(relative_dir / name) and name not in EXCLUDED_DIRS
        ]
        for filename in filenames:
            path = current / filename
            relative = relative_dir / filename
            if _is_excluded(relative):
                continue
            try:
                result[str(relative)] = _fingerprint(path)
            except OSError:
                continue
    return result


def sync_workspace_changes(
    *,
    mirror_root: Path,
    target_root: Path,
    before: dict[str, FileFingerprint],
    max_file_bytes: int,
) -> WorkspaceSyncResult:
    mirror_root = mirror_root.resolve()
    target_root = target_root.resolve()
    after = snapshot_workspace(mirror_root)
    skipped = sorted(
        path.removeprefix("__skipped__/")
        for path in before
        if path.startswith("__skipped__/")
    )
    before_real = {
        path: value
        for path, value in before.items()
        if not path.startswith("__skipped__/")
    }

    changed: list[str] = []
    for relative, fingerprint in sorted(after.items()):
        if relative not in before_real or before_real[relative] != fingerprint:
            source = mirror_root / relative
            if fingerprint.size > max_file_bytes:
                skipped.append(relative)
                continue
            target = target_root / relative
            _ensure_inside(target_root, target)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            changed.append(relative)

    ignored_deletions = sorted(relative for relative in before_real if relative not in after)
    return WorkspaceSyncResult(
        changed=changed,
        ignored_deletions=ignored_deletions,
        skipped=skipped,
    )


def format_sync_result(result: WorkspaceSyncResult) -> str:
    lines: list[str] = []
    if result.changed:
        lines.append("Файлы, которые реально перенесла:")
        lines.extend(f"- {path}" for path in result.changed[:20])
        if len(result.changed) > 20:
            lines.append(f"- ...и ещё {len(result.changed) - 20}")
    if result.ignored_deletions:
        lines.append("Удаления проигнорировала:")
        lines.extend(f"- {path}" for path in result.ignored_deletions[:20])
        if len(result.ignored_deletions) > 20:
            lines.append(f"- ...и ещё {len(result.ignored_deletions) - 20}")
    if result.skipped:
        lines.append("Пропущены большие/служебные файлы:")
        lines.extend(f"- {path}" for path in result.skipped[:12])
        if len(result.skipped) > 12:
            lines.append(f"- ...и ещё {len(result.skipped) - 12}")
    return "\n".join(lines)


def _fingerprint(path: Path) -> FileFingerprint:
    digest = hashlib.blake2b(digest_size=16)
    size = 0
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return FileFingerprint(size=size, digest=digest.hexdigest())


def _is_excluded(relative: Path) -> bool:
    parts = relative.parts
    if any(part in EXCLUDED_DIRS for part in parts):
        return True
    text = relative.as_posix()
    return any(text == prefix or text.startswith(f"{prefix}/") for prefix in EXCLUDED_PREFIXES)


def _ensure_inside(root: Path, target: Path) -> None:
    root_text = str(root.resolve())
    target_text = str(target.resolve())
    if target_text != root_text and not target_text.startswith(root_text + os.sep):
        raise ValueError(f"{target} is outside {root}")
