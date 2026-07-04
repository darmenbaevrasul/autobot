from __future__ import annotations

from kaliya.memory_system import KaliyaMemorySystem


def test_synthetic_memory_eval_core_personal_project_questions(tmp_path) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    system = KaliyaMemorySystem(data_dir=tmp_path / "data", markdown_dir=memory_dir)

    system.observe_text("меня зовут Расул")
    system.observe_text(
        "давай начнём с Knowledge Graph, память должна читать SQL чаты, "
        "Markdown и локальные векторы"
    )
    system.observe_text("не хочу чтобы Калия отправляла токены в Telegram")
    system.observe_text("запомни: api_key=sk-SECRETSECRETSECRET")

    name_context = system.context_for_query("как меня зовут")
    project_context = system.context_for_query(
        "что мы решили про Knowledge Graph SQL Markdown локальные векторы"
    )
    safety_context = system.graph_context_for_query("токены Telegram")
    secret_context = system.context_for_query("api_key SECRET")

    assert "Расул" in name_context
    assert "Knowledge Graph Memory" in project_context
    assert "SQLite Chat History" in project_context
    assert "Markdown Memory" in project_context
    assert "Local Vector Embeddings" in project_context
    assert "dislikes" in safety_context
    assert "токены в Telegram" in safety_context
    assert secret_context == ""
    assert "sk-SECRET" not in system.export_graph_json()
