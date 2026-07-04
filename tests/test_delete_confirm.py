from __future__ import annotations

from kaliya.delete_confirm import (
    PendingDeleteManager,
    build_delete_plan,
    delete_paths,
    format_delete_plan,
    is_delete_confirmation,
)


def test_delete_request_creates_pending_state_without_deleting(tmp_path) -> None:
    target = tmp_path / "generated" / "old.txt"
    target.parent.mkdir()
    target.write_text("old", encoding="utf-8")

    plan = build_delete_plan("удали generated/old.txt", tmp_path)
    manager = PendingDeleteManager(tmp_path)
    manager.create(100, plan.targets)

    assert plan.targets == [target.resolve()]
    assert manager.get(100) is not None
    assert target.exists()


def test_delete_confirmation_removes_allowed_file_inside_workspace(tmp_path) -> None:
    target = tmp_path / "generated" / "old.txt"
    target.parent.mkdir()
    target.write_text("old", encoding="utf-8")
    manager = PendingDeleteManager(tmp_path)
    manager.create(100, [target.resolve()])

    result = manager.confirm(100)

    assert result.deleted == [target.resolve()]
    assert not target.exists()


def test_other_message_cancels_pending_deletion(tmp_path) -> None:
    target = tmp_path / "generated" / "old.txt"
    target.parent.mkdir()
    target.write_text("old", encoding="utf-8")
    manager = PendingDeleteManager(tmp_path)
    manager.create(100, [target.resolve()])

    assert not is_delete_confirmation("покажи статус")
    manager.cancel(100)

    assert manager.get(100) is None
    assert target.exists()


def test_path_traversal_delete_request_is_blocked(tmp_path) -> None:
    plan = build_delete_plan("удали ../secret.txt", tmp_path)

    assert plan.targets == []
    assert any("вне workspace" in item for item in plan.blocked)


def test_protected_paths_are_blocked_from_delete(tmp_path) -> None:
    for path in (
        tmp_path / ".env",
        tmp_path / ".git" / "config",
        tmp_path / "data" / "kaliya.sqlite3",
        tmp_path / "logs" / "kaliya.log",
        tmp_path / "generated" / "private.key",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("secret", encoding="utf-8")

    plan = build_delete_plan(
        "удали .env .git data logs generated/private.key",
        tmp_path,
    )

    assert plan.targets == []
    assert len(plan.blocked) == 5
    assert all("защищённый путь" in item for item in plan.blocked)


def test_delete_paths_revalidates_protected_targets(tmp_path) -> None:
    protected = tmp_path / "data" / "kaliya.sqlite3"
    protected.parent.mkdir()
    protected.write_text("db", encoding="utf-8")

    result = delete_paths([protected.resolve()], tmp_path)

    assert protected.exists()
    assert result.deleted == []
    assert any("защищённый путь" in item for item in result.blocked)


def test_delete_confirmation_can_have_no_expiry(tmp_path) -> None:
    now = 1000.0
    target = tmp_path / "generated" / "old.txt"
    target.parent.mkdir()
    target.write_text("old", encoding="utf-8")
    manager = PendingDeleteManager(tmp_path, ttl_seconds=0, clock=lambda: now)
    manager.create(100, [target.resolve()])

    now = 999999.0

    assert manager.get(100) is not None


def test_delete_plan_without_ttl_does_not_show_minutes(tmp_path) -> None:
    target = tmp_path / "generated" / "old.txt"
    target.parent.mkdir()
    target.write_text("old", encoding="utf-8")
    plan = build_delete_plan("удали generated/old.txt", tmp_path)

    text = format_delete_plan(plan, tmp_path, ttl_seconds=0)

    assert "минут" not in text
    assert "следующим сообщением" in text
