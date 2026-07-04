from __future__ import annotations

from pathlib import Path

from kaliya.direct_workspace import (
    format_sync_result,
    is_direct_workspace_request,
    prepare_workspace_mirror,
    sync_workspace_changes,
)


def test_direct_workspace_syncs_changes_without_deletions(tmp_path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "keep.txt").write_text("old", encoding="utf-8")
    (source / "delete-me.txt").write_text("still here", encoding="utf-8")

    mirror = tmp_path / "mirror"
    before = prepare_workspace_mirror(source, mirror, max_file_bytes=4096)

    (mirror / "keep.txt").write_text("new", encoding="utf-8")
    (mirror / "created.txt").write_text("created", encoding="utf-8")
    (mirror / "delete-me.txt").unlink()

    result = sync_workspace_changes(
        mirror_root=mirror,
        target_root=source,
        before=before,
        max_file_bytes=4096,
    )

    assert (source / "keep.txt").read_text(encoding="utf-8") == "new"
    assert (source / "created.txt").read_text(encoding="utf-8") == "created"
    assert (source / "delete-me.txt").read_text(encoding="utf-8") == "still here"
    assert result.changed == ["created.txt", "keep.txt"]
    assert result.ignored_deletions == ["delete-me.txt"]
    assert "Удаления проигнорировала" in format_sync_result(result)


def test_direct_workspace_skips_large_files(tmp_path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "big.bin").write_bytes(b"x" * 10)

    mirror = tmp_path / "mirror"
    before = prepare_workspace_mirror(source, mirror, max_file_bytes=4)

    assert not (mirror / "big.bin").exists()
    assert "__skipped__/big.bin" in before


def test_direct_workspace_excludes_runtime_data_from_mirror_and_sync(tmp_path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "data" / "analysis").mkdir(parents=True)
    (source / "data" / "analysis" / "audio.wav").write_bytes(b"private audio")
    (source / "data" / "media").mkdir()
    (source / "data" / "media" / "photo.jpg").write_bytes(b"private photo")
    (source / "logs").mkdir()
    (source / "logs" / "gifrs-ai-bot.log").write_text("private log", encoding="utf-8")
    (source / "keep.txt").write_text("old", encoding="utf-8")

    mirror = tmp_path / "mirror"
    before = prepare_workspace_mirror(source, mirror, max_file_bytes=4096)

    assert not (mirror / "data").exists()
    assert not (mirror / "logs").exists()
    assert (mirror / "keep.txt").exists()

    (mirror / "keep.txt").write_text("new", encoding="utf-8")
    (mirror / "data" / "analysis").mkdir(parents=True)
    (mirror / "data" / "analysis" / "leak.txt").write_text("nope", encoding="utf-8")

    result = sync_workspace_changes(
        mirror_root=mirror,
        target_root=source,
        before=before,
        max_file_bytes=4096,
    )

    assert (source / "keep.txt").read_text(encoding="utf-8") == "new"
    assert not (source / "data" / "analysis" / "leak.txt").exists()
    assert result.changed == ["keep.txt"]


def test_direct_workspace_skips_copy_errors(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "good.txt").write_text("ok", encoding="utf-8")
    (source / "broken.txt").write_text("boom", encoding="utf-8")

    from kaliya import direct_workspace

    original_copy2 = direct_workspace.shutil.copy2

    def copy2_with_error(src, dst, *args, **kwargs):
        if Path(src).name == "broken.txt":
            raise OSError("disk quota exceeded")
        return original_copy2(src, dst, *args, **kwargs)

    monkeypatch.setattr(direct_workspace.shutil, "copy2", copy2_with_error)

    mirror = tmp_path / "mirror"
    before = prepare_workspace_mirror(source, mirror, max_file_bytes=4096)

    assert (mirror / "good.txt").read_text(encoding="utf-8") == "ok"
    assert not (mirror / "broken.txt").exists()
    assert "__skipped__/broken.txt" in before


def test_direct_workspace_request_detection() -> None:
    assert is_direct_workspace_request("создай файл test.md в проекте")
    assert is_direct_workspace_request("меня завуть Расул")
    assert is_direct_workspace_request("поменяй persona.md")
    assert is_direct_workspace_request("создай docx документ и отправь")
    assert is_direct_workspace_request("сделай pdf в generated/")
    assert is_direct_workspace_request("подготовь png картинку")
    assert is_direct_workspace_request("создай jpg файл")
    assert is_direct_workspace_request("собери zip архив")
    assert is_direct_workspace_request("конвертируй html в pdf")
    assert is_direct_workspace_request("отправь csv файл")
    assert not is_direct_workspace_request("открой телеграм на ноуте")
    assert not is_direct_workspace_request("открой мне призма лаунчер пж")
    assert not is_direct_workspace_request("что такое docker compose")
