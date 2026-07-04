from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI, RateLimitError

from kaliya.config import AI_PROVIDER_CODEX_CLI, AI_PROVIDER_OPENAI_API, Settings


@dataclass(frozen=True)
class ChatTurn:
    role: str
    text: str


class AIBackend(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    async def reply(
        self,
        history: list[ChatTurn],
        user_text: str,
        *,
        memory_context: str = "",
        image_paths: list[Path] | None = None,
    ) -> str: ...

    async def direct_workspace_reply(
        self,
        history: list[ChatTurn],
        user_text: str,
        *,
        workspace_root: Path,
        memory_context: str = "",
    ) -> str: ...


class ChatMemory:
    def __init__(self, max_messages: int) -> None:
        self._max_messages = max_messages
        self._history: defaultdict[int, deque[ChatTurn]] = defaultdict(
            lambda: deque(maxlen=max_messages)
        )

    def get(self, chat_id: int) -> list[ChatTurn]:
        if self._max_messages == 0:
            return []
        return list(self._history[chat_id])

    def append(self, chat_id: int, role: str, text: str) -> None:
        if self._max_messages == 0:
            return
        self._history[chat_id].append(ChatTurn(role=role, text=text))

    def reset(self, chat_id: int) -> None:
        self._history.pop(chat_id, None)


class KaliyaAI:
    def __init__(self, settings: Settings) -> None:
        self._memory = ChatMemory(settings.max_history_messages)
        self._backend = create_backend(settings)

    @property
    def provider(self) -> str:
        return self._backend.name

    @property
    def model(self) -> str:
        return self._backend.model

    def reset(self, chat_id: int) -> None:
        self._memory.reset(chat_id)

    async def reply(
        self,
        chat_id: int,
        user_text: str,
        *,
        memory_context: str = "",
        image_paths: list[Path] | None = None,
        history: list[ChatTurn] | None = None,
    ) -> str:
        turns = self._memory.get(chat_id) if history is None else history
        assistant_text = await self._backend.reply(
            turns,
            user_text,
            memory_context=memory_context,
            image_paths=image_paths,
        )
        self._memory.append(chat_id, "user", user_text)
        self._memory.append(chat_id, "assistant", assistant_text)
        return assistant_text

    async def generate(
        self,
        user_text: str,
        *,
        memory_context: str = "",
        image_paths: list[Path] | None = None,
        history: list[ChatTurn] | None = None,
    ) -> str:
        return await self._backend.reply(
            history or [],
            user_text,
            memory_context=memory_context,
            image_paths=image_paths,
        )

    async def direct_workspace_reply(
        self,
        chat_id: int,
        user_text: str,
        *,
        workspace_root: Path,
        memory_context: str = "",
        history: list[ChatTurn] | None = None,
    ) -> str:
        turns = self._memory.get(chat_id) if history is None else history
        assistant_text = await self._backend.direct_workspace_reply(
            turns,
            user_text,
            workspace_root=workspace_root,
            memory_context=memory_context,
        )
        self._memory.append(chat_id, "user", user_text)
        self._memory.append(chat_id, "assistant", assistant_text)
        return assistant_text


class OpenAIResponsesBackend:
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for openai-api provider")
        self._settings = settings
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    @property
    def name(self) -> str:
        return AI_PROVIDER_OPENAI_API

    @property
    def model(self) -> str:
        return self._settings.openai_model

    async def reply(
        self,
        history: list[ChatTurn],
        user_text: str,
        *,
        memory_context: str = "",
        image_paths: list[Path] | None = None,
    ) -> str:
        del image_paths
        response = await self._client.responses.create(
            model=self._settings.openai_model,
            instructions=self._settings.system_prompt,
            input=_format_input(history, user_text, memory_context=memory_context),
            max_output_tokens=2048,
        )
        return _extract_output_text(response)

    async def direct_workspace_reply(
        self,
        history: list[ChatTurn],
        user_text: str,
        *,
        workspace_root: Path,
        memory_context: str = "",
    ) -> str:
        del history, user_text, workspace_root, memory_context
        raise RuntimeError("Direct workspace editing requires codex-cli provider")


class CodexCLIBackend:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def name(self) -> str:
        return AI_PROVIDER_CODEX_CLI

    @property
    def model(self) -> str:
        return self._settings.codex_model or "config default"

    async def reply(
        self,
        history: list[ChatTurn],
        user_text: str,
        *,
        memory_context: str = "",
        image_paths: list[Path] | None = None,
    ) -> str:
        prompt = _format_codex_prompt(
            self._settings.system_prompt,
            history,
            user_text,
            memory_context=memory_context,
            has_images=bool(image_paths),
        )

        return await self._run_codex(
            prompt,
            sandbox="read-only",
            cwd=Path.cwd(),
            image_paths=image_paths,
        )

    async def direct_workspace_reply(
        self,
        history: list[ChatTurn],
        user_text: str,
        *,
        workspace_root: Path,
        memory_context: str = "",
    ) -> str:
        prompt = _format_direct_workspace_prompt(
            self._settings.system_prompt,
            history,
            user_text,
            workspace_root=workspace_root,
            memory_context=memory_context,
        )
        return await self._run_codex(prompt, sandbox="workspace-write", cwd=workspace_root)

    async def _run_codex(
        self,
        prompt: str,
        *,
        sandbox: str,
        cwd: Path,
        image_paths: list[Path] | None = None,
    ) -> str:
        with tempfile.TemporaryDirectory(prefix="kaliya-codex-") as temp_dir:
            output_file = Path(temp_dir) / "last-message.txt"
            command = _build_codex_exec_command(
                sandbox=sandbox,
                cwd=cwd,
                output_file=output_file,
                search_enabled=self._settings.codex_search_enabled,
                model=self._settings.codex_model,
                image_paths=image_paths or [],
            )

            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=_codex_environment(),
            )

            try:
                timeout = self._settings.codex_timeout_seconds or None
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(prompt.encode("utf-8")),
                    timeout=timeout,
                )
            except TimeoutError:
                process.kill()
                await process.communicate()
                raise RuntimeError("Codex CLI timed out") from None

            if process.returncode != 0:
                detail = stderr.decode("utf-8", errors="replace").strip()
                if not detail:
                    detail = stdout.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"Codex CLI failed: {detail[:1000]}")

            if output_file.exists():
                answer = output_file.read_text(encoding="utf-8").strip()
                if answer:
                    return answer

            return stdout.decode("utf-8", errors="replace").strip() or "Codex returned no text."


def _build_codex_exec_command(
    *,
    sandbox: str,
    cwd: Path,
    output_file: Path,
    search_enabled: bool,
    model: str | None,
    image_paths: Iterable[Path],
) -> list[str]:
    command = ["codex", "-a", "never"]
    if search_enabled:
        command.append("--search")
    command.append("exec")
    for image_path in image_paths:
        command.extend(["--image", str(image_path)])
    command.extend(
        [
            "--skip-git-repo-check",
            "--ephemeral",
            "--cd",
            str(cwd),
            "--output-last-message",
            str(output_file),
            "-s",
            sandbox,
        ]
    )
    if model:
        command.extend(["--model", model])
    command.append("-")
    return command


def create_backend(settings: Settings) -> AIBackend:
    if settings.ai_provider == AI_PROVIDER_OPENAI_API:
        return OpenAIResponsesBackend(settings)
    if settings.ai_provider == AI_PROVIDER_CODEX_CLI:
        return CodexCLIBackend(settings)
    raise RuntimeError(f"Unsupported AI provider: {settings.ai_provider}")


def _format_input(history: Iterable[ChatTurn], user_text: str, *, memory_context: str = "") -> str:
    turns = list(history)
    if not turns and not memory_context:
        return user_text

    lines: list[str] = []
    if memory_context:
        lines.extend(["Permanent memory:", memory_context, ""])
    if turns:
        lines.append("Earlier messages in this Telegram chat:")
        for turn in turns:
            label = "User" if turn.role == "user" else "Assistant"
            lines.append(f"{label}: {turn.text}")
        lines.append("")
    lines.append(f"Current user message: {user_text}")
    return "\n".join(lines)


def _format_codex_prompt(
    system_prompt: str,
    history: list[ChatTurn],
    user_text: str,
    *,
    memory_context: str = "",
    has_images: bool = False,
) -> str:
    lines = [
        system_prompt,
        "",
        "You are answering a Telegram user. Return only the message that should be sent back.",
        "Do not modify files. Do not reveal credentials, tokens, or local auth details.",
        "Use commands only for harmless read-only checks when they are truly useful.",
        "Use the permanent memory when it helps, but do not repeat it unless relevant.",
    ]
    lines.append("")
    if memory_context:
        lines.append("Permanent memory:")
        lines.append(memory_context)
        lines.append("")
    if history:
        lines.append("Earlier messages in this Telegram chat:")
        for turn in history:
            label = "User" if turn.role == "user" else "Assistant"
            lines.append(f"{label}: {turn.text}")
        lines.append("")
    if has_images:
        lines.append(
            "The user also attached image file(s). Analyze the attached image(s) if relevant."
        )
        lines.append("")
    lines.append(f"Current user message: {user_text}")
    return "\n".join(lines)


def _format_direct_workspace_prompt(
    system_prompt: str,
    history: list[ChatTurn],
    user_text: str,
    *,
    workspace_root: Path,
    memory_context: str = "",
) -> str:
    lines = [
        system_prompt,
        "",
        "You are answering a Telegram user and may directly inspect, create, download,",
        "and modify files in the current workspace.",
        f"Current workspace mirror: {workspace_root}",
        "",
        "Hard rule: never delete files or directories.",
        "Do not run rm, rmdir, unlink, shred, git reset, git clean, or destructive cleanup.",
        "If you need to change a file, edit or overwrite it in place.",
        "Keep changes relevant to the user's request.",
        "You may update memory/*.md yourself when the user gives profile facts,",
        "style preferences, project notes, or asks you to remember something.",
        "If no memory update is needed, leave memory files unchanged.",
        "Do not print full secrets, tokens, passwords, private keys, or cookies in Telegram.",
        "Return only the message that should be sent back after your work.",
    ]
    lines.append("")
    if memory_context:
        lines.append("Permanent memory:")
        lines.append(memory_context)
        lines.append("")
    if history:
        lines.append("Earlier messages in this Telegram chat:")
        for turn in history:
            label = "User" if turn.role == "user" else "Assistant"
            lines.append(f"{label}: {turn.text}")
        lines.append("")
    lines.append(f"Current user message: {user_text}")
    return "\n".join(lines)


def _codex_environment() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path=/run/user/{os.getuid()}/bus")
    manager_env = _systemd_user_environment()
    for key in (
        "DESKTOP_SESSION",
        "DISPLAY",
        "MOZ_ENABLE_WAYLAND",
        "WAYLAND_DISPLAY",
        "XDG_CURRENT_DESKTOP",
        "XDG_SESSION_DESKTOP",
        "XDG_SESSION_TYPE",
    ):
        if key not in env and key in manager_env:
            env[key] = manager_env[key]
    return env


def _systemd_user_environment() -> dict[str, str]:
    try:
        output = subprocess.check_output(
            ["systemctl", "--user", "show-environment"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except Exception:
        return {}

    result: dict[str, str] = {}
    for line in output.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key] = value
    return result


def _extract_output_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    parts: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if isinstance(text, str) and text:
                parts.append(text)
    text = "\n".join(parts).strip()
    if text:
        return text
    return "I could not read the model response."


OPENAI_USER_ERROR_TYPES = (
    APIConnectionError,
    APIError,
    APITimeoutError,
    RateLimitError,
)
