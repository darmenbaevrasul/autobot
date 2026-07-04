from __future__ import annotations

from datetime import UTC, datetime

from kaliya.autopost import (
    AutopostQueueItem,
    append_autopost_queue_item,
    load_autopost_queue,
    remove_autopost_queue_item,
    save_autopost_queue,
    seconds_until_next_autopost,
)


def test_autopost_queue_roundtrip_and_remove(tmp_path) -> None:
    path = tmp_path / "autopost_queue.json"

    first_position = append_autopost_queue_item(
        path,
        AutopostQueueItem(url="https://demo.gifrs.uz/", caption="caption"),
    )
    second_position = append_autopost_queue_item(
        path,
        AutopostQueueItem(caption="text only"),
    )

    assert first_position == 1
    assert second_position == 2
    assert load_autopost_queue(path) == [
        AutopostQueueItem(url="https://demo.gifrs.uz/", caption="caption"),
        AutopostQueueItem(caption="text only"),
    ]

    remaining = remove_autopost_queue_item(
        path,
        AutopostQueueItem(url="https://demo.gifrs.uz/", caption="caption"),
    )

    assert remaining == 1
    assert load_autopost_queue(path) == [AutopostQueueItem(caption="text only")]


def test_autopost_queue_loads_object_payload(tmp_path) -> None:
    path = tmp_path / "autopost_queue.json"
    path.write_text(
        """
        {
          "queue": [
            {"url": "https://demo.gifrs.uz/", "text": "post"},
            "plain post"
          ]
        }
        """,
        encoding="utf-8",
    )

    assert load_autopost_queue(path) == [
        AutopostQueueItem(url="https://demo.gifrs.uz/", caption="post"),
        AutopostQueueItem(caption="plain post"),
    ]


def test_seconds_until_next_autopost_uses_last_attempt() -> None:
    now = datetime(2026, 6, 26, 12, 0, tzinfo=UTC)
    state = {"last_attempt_at": "2026-06-26T10:00:00+00:00"}

    assert seconds_until_next_autopost(state, interval_seconds=10_800, now=now) == 3600
    assert seconds_until_next_autopost({}, interval_seconds=10_800, now=now) == 0


def test_save_autopost_queue_skips_empty_items(tmp_path) -> None:
    path = tmp_path / "autopost_queue.json"

    save_autopost_queue(
        path,
        [
            AutopostQueueItem(),
            AutopostQueueItem(caption="ready"),
        ],
    )

    assert load_autopost_queue(path) == [AutopostQueueItem(caption="ready")]
