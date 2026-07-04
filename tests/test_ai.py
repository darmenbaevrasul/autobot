from __future__ import annotations

from pathlib import Path

from kaliya.ai import ChatTurn, _build_codex_exec_command, _format_codex_prompt


def test_format_codex_prompt_includes_history_and_current_message() -> None:
    prompt = _format_codex_prompt(
        "system",
        [ChatTurn(role="user", text="old question"), ChatTurn(role="assistant", text="old answer")],
        "new question",
    )

    assert "system" in prompt
    assert "old question" in prompt
    assert "old answer" in prompt
    assert "new question" in prompt


def test_format_codex_prompt_includes_copyable_text_style_rule() -> None:
    from kaliya.config import DEFAULT_SYSTEM_PROMPT

    prompt = _format_codex_prompt(
        DEFAULT_SYSTEM_PROMPT,
        [],
        "исправь фразу",
    )

    assert "at most one short lead-in" in prompt
    assert "no extra outro" in prompt
    assert "copyable block" in prompt


def test_build_codex_exec_command_puts_images_after_exec() -> None:
    command = _build_codex_exec_command(
        sandbox="read-only",
        cwd=Path("/tmp/work"),
        output_file=Path("/tmp/out.txt"),
        search_enabled=True,
        model="gpt-test",
        image_paths=[Path("/tmp/image.png")],
    )

    assert command[:5] == ["codex", "-a", "never", "--search", "exec"]
    assert command.index("--image") > command.index("exec")
    assert command.index("--skip-git-repo-check") > command.index("exec")
    assert command[-1] == "-"
