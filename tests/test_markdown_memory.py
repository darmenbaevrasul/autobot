from __future__ import annotations

from kaliya.markdown_memory import MarkdownMemory, extract_user_name


def test_markdown_memory_creates_default_files_and_appends(tmp_path) -> None:
    memory = MarkdownMemory(tmp_path / "memory", max_chars=10_000)

    assert (tmp_path / "memory" / "persona.md").exists()
    assert (tmp_path / "memory" / "important.md").exists()

    memory.append_entry(
        kind="idea",
        memory_id=7,
        title="личный помощник",
        body="Сделать Kaliya помощником с markdown-памятью.",
        url="https://example.com/video",
    )

    ideas = (tmp_path / "memory" / "ideas.md").read_text(encoding="utf-8")
    context = memory.context()

    assert "## #7 личный помощник" in ideas
    assert "https://example.com/video" in ideas
    assert "Markdown memory files:" in context
    assert "Сделать Kaliya помощником" in context


def test_markdown_memory_context_can_be_disabled(tmp_path) -> None:
    memory = MarkdownMemory(tmp_path / "memory", max_chars=10_000, enabled=False)

    assert memory.context() == ""
    assert not (tmp_path / "memory").exists()


def test_markdown_memory_updates_user_name_in_memory_files(tmp_path) -> None:
    memory = MarkdownMemory(tmp_path / "memory", max_chars=10_000)

    updates = memory.apply_conversation_updates("меня зовут Rasul")

    user_text = (tmp_path / "memory" / "user.md").read_text(encoding="utf-8")
    persona_text = (tmp_path / "memory" / "persona.md").read_text(encoding="utf-8")

    assert updates == ["имя пользователя: Rasul"]
    assert "- Имя владельца: Rasul." in user_text
    assert "- Имя пользователя: Rasul." in persona_text
    assert "не проси имя снова" in persona_text


def test_markdown_memory_applies_explicit_directives(tmp_path) -> None:
    memory = MarkdownMemory(tmp_path / "memory", max_chars=10_000)

    updates = memory.apply_conversation_updates("добавь в user.md: любит web UI")

    user_text = (tmp_path / "memory" / "user.md").read_text(encoding="utf-8")

    assert updates == ["user.md: добавлена заметка"]
    assert "## Правки от пользователя" in user_text
    assert "- любит web UI" in user_text


def test_extract_user_name_ignores_regular_sentence() -> None:
    assert extract_user_name("меня завуть Расул") == "Расул"
    assert extract_user_name("Давай знакомитса меня завут Дарменбаев Расул") == "Дарменбаев"
    assert extract_user_name("можешь меня звать просто Расул") == "Расул"
    assert extract_user_name("я хочу сделать сайт") is None
