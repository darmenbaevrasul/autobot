from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pytest
from telegram.constants import ChatAction, ParseMode
from telegram.error import TimedOut

from kaliya.autopost import AutopostQueueItem, append_autopost_queue_item, load_autopost_queue
from kaliya.config import Settings
from kaliya.gifrs_api import GifrsAdvancedAiJob
from kaliya.memory_extractor import ExtractedRelation, MemoryExtraction
from kaliya.memory_index import MemoryIndexStats
from kaliya.memory_system import MemoryRebuildResult, MemorySystemStats
from kaliya.telegram_bot import (
    TelegramKaliyaBot,
    PendingChannelPost,
    _clean_generated_post_caption,
    _format_memory_rebuild_result,
    _format_memory_system_stats,
    _generated_image_answer,
    _image_reference_paths,
    _is_post_cancel,
    _is_post_publish_confirmation,
    _load_pending_channel_posts,
    _looks_like_site_post_preview_request,
    _media_prompt,
    _memory_rebuild_requests_embeddings,
    _parse_autopost_add_text,
    _parse_memory_inspect_args,
    _parse_post_site_command,
    _prompt_with_video_share_mode,
    _save_pending_channel_posts,
    _send_channel_site_post,
    _send_channel_text_post,
    _send_output_files,
    _send_preview_site_post,
    _telegram_media_call,
    _typing_indicator,
    split_telegram_text,
)
from kaliya.vector_memory import DeterministicEmbeddingBackend


def test_split_telegram_text_keeps_chunks_under_limit() -> None:
    chunks = list(split_telegram_text("word " * 1000, limit=100))

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_split_telegram_text_rejects_invalid_limit() -> None:
    with pytest.raises(ValueError):
        list(split_telegram_text("hello", limit=5000))


def test_telegram_media_call_retries_timeouts() -> None:
    calls = 0

    async def operation() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimedOut("slow telegram")
        return "ok"

    result = asyncio.run(
        _telegram_media_call(operation, "test", attempts=2, delay_seconds=0)
    )

    assert result == "ok"
    assert calls == 2


def test_telegram_media_call_reports_timeout_after_retries() -> None:
    async def operation() -> str:
        raise TimedOut("slow telegram")

    with pytest.raises(RuntimeError, match="Попробуй отправить файл"):
        asyncio.run(_telegram_media_call(operation, "test", attempts=2, delay_seconds=0))


def test_typing_indicator_refreshes_until_context_exits() -> None:
    class FakeBot:
        def __init__(self) -> None:
            self.actions: list[tuple[int, str]] = []

        async def send_chat_action(self, *, chat_id: int, action: str) -> None:
            self.actions.append((chat_id, action))

    async def scenario() -> int:
        bot = FakeBot()
        async with _typing_indicator(bot, 123, refresh_seconds=0.001):
            await asyncio.sleep(0.01)
        count_after_exit = len(bot.actions)
        await asyncio.sleep(0.01)

        assert bot.actions
        assert len(bot.actions) == count_after_exit
        assert all(action == ChatAction.TYPING for _, action in bot.actions)
        return len(bot.actions)

    assert asyncio.run(scenario()) > 1


def test_send_output_files_sends_any_extension_and_skips_secrets(tmp_path) -> None:
    regular = tmp_path / "answer.anything"
    regular.write_bytes(b"ready")
    secret = tmp_path / ".env"
    secret.write_text("TOKEN=secret", encoding="utf-8")

    class FakeMessage:
        def __init__(self) -> None:
            self.documents: list[tuple[str, bytes]] = []

        async def reply_document(self, *, document, filename: str):
            self.documents.append((filename, document.read()))

    async def scenario() -> tuple[list[str], list[str], list[tuple[str, bytes]]]:
        message = FakeMessage()
        sent, skipped = await _send_output_files(message, [regular, secret])
        return [path.name for path in sent], skipped, message.documents

    sent_names, skipped, documents = asyncio.run(scenario())

    assert sent_names == ["answer.anything"]
    assert documents == [("answer.anything", b"ready")]
    assert any(".env" in item for item in skipped)


def test_send_answer_uses_telegram_html_formatting() -> None:
    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[tuple[str, str | None]] = []

        async def reply_text(self, text: str, *, parse_mode: str | None = None):
            self.texts.append((text, parse_mode))

    async def scenario() -> list[tuple[str, str | None]]:
        message = FakeMessage()
        bot = object.__new__(TelegramKaliyaBot)
        await bot._send_answer(message, "```text\ncopy me\n```")
        return message.texts

    texts = asyncio.run(scenario())

    assert texts == [("<pre>copy me</pre>", ParseMode.HTML)]


def test_authorization_uses_whitelist_or_explicit_allow_all() -> None:
    class FakeUser:
        def __init__(self, user_id: int) -> None:
            self.id = user_id

    class FakeUpdate:
        def __init__(self, user_id: int) -> None:
            self.effective_user = FakeUser(user_id)

    bot = object.__new__(TelegramKaliyaBot)
    bot._settings = Settings(
        telegram_bot_token="123:abc",
        allowed_user_ids=frozenset({42}),
    )

    assert bot._is_authorized(FakeUpdate(42))
    assert not bot._is_authorized(FakeUpdate(7))

    bot._settings = Settings(
        telegram_bot_token="123:abc",
        allow_all_users=True,
    )

    assert bot._is_authorized(FakeUpdate(7))


def test_parse_post_site_command_accepts_caption_separator() -> None:
    request = _parse_post_site_command(
        "/post_site https://demo.gifrs.uz/ | Пост для канала ✨"
    )

    assert request is not None
    assert request.url == "https://demo.gifrs.uz/"
    assert request.caption == "Пост для канала ✨"


def test_parse_post_site_command_uses_url_as_fallback_caption() -> None:
    request = _parse_post_site_command("/post_site https://demo.gifrs.uz/")

    assert request is not None
    assert request.caption == "https://demo.gifrs.uz/"


def test_parse_autopost_add_text_accepts_site_caption_and_text_only() -> None:
    site_item = _parse_autopost_add_text("https://demo.gifrs.uz/ | Пост для канала")
    text_item = _parse_autopost_add_text("Текстовый пост без картинки")

    assert site_item == AutopostQueueItem(
        url="https://demo.gifrs.uz/",
        caption="Пост для канала",
    )
    assert text_item == AutopostQueueItem(caption="Текстовый пост без картинки")
    assert _parse_autopost_add_text("") is None


def test_site_post_preview_request_detection() -> None:
    assert _looks_like_site_post_preview_request(
        "сделай пост https://demo.gifrs.uz/ для канала"
    )
    assert _looks_like_site_post_preview_request("давай 1 пость https://demo.gifrs.uz/")
    assert _looks_like_site_post_preview_request("https://demo.gifrs.uz/ для этого")
    assert _looks_like_site_post_preview_request("https://demo.gifrs.uz/")
    assert _looks_like_site_post_preview_request(
        "https://demo.gifrs.uz/ напиши текст для тг"
    )
    assert not _looks_like_site_post_preview_request("посмотри https://demo.gifrs.uz/")


def test_clean_generated_post_caption_removes_wrapper() -> None:
    assert (
        _clean_generated_post_caption("Вот готовый пост:\n```text\ncaption ✨\n```")
        == "caption ✨"
    )


def test_post_action_phrases() -> None:
    assert _is_post_publish_confirmation("отправляй")
    assert _is_post_publish_confirmation("Да отправь!")
    assert _is_post_publish_confirmation("публикуй")
    assert _is_post_publish_confirmation("публиковать")
    assert _is_post_publish_confirmation("опубликовать")
    assert _is_post_publish_confirmation("давай выложи")
    assert _is_post_cancel("отмена")
    assert _is_post_cancel("не отправляй")
    assert not _is_post_publish_confirmation("напиши пост")


def test_send_preview_site_post_sends_photo_to_owner(tmp_path) -> None:
    screenshot = tmp_path / "site.png"
    screenshot.write_bytes(b"png")

    class FakeMessage:
        def __init__(self) -> None:
            self.photos: list[tuple[bytes, str | None]] = []
            self.texts: list[str] = []

        async def reply_photo(
            self,
            *,
            photo,
            caption: str | None = None,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.photos.append((photo.read(), caption))

        async def reply_text(self, text: str):
            self.texts.append(text)

    async def scenario() -> FakeMessage:
        message = FakeMessage()
        await _send_preview_site_post(message, screenshot, "preview caption")
        return message

    message = asyncio.run(scenario())

    assert message.photos == [(b"png", "preview caption")]
    assert message.texts == []


def test_send_channel_site_post_sends_photo_with_short_caption(tmp_path) -> None:
    screenshot = tmp_path / "site.png"
    screenshot.write_bytes(b"png")

    class FakeBot:
        def __init__(self) -> None:
            self.photos: list[tuple[str, bytes, str | None]] = []
            self.messages: list[tuple[str, str]] = []

        async def send_photo(
            self,
            *,
            chat_id: str,
            photo,
            caption: str | None = None,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.photos.append((chat_id, photo.read(), caption))
            return type(
                "FakeMessage",
                (),
                {"chat": type("FakeChat", (), {"username": "gifrs_team"})(), "message_id": 42},
            )()

        async def send_message(
            self,
            *,
            chat_id: str,
            text: str,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.messages.append((chat_id, text))

    async def scenario():
        bot = FakeBot()
        sent = await _send_channel_site_post(bot, "-1001", screenshot, "caption")
        return bot, sent

    bot, sent = asyncio.run(scenario())

    assert sent.message_id == 42
    assert bot.photos == [("-1001", b"png", "caption")]
    assert bot.messages == []


def test_send_channel_site_post_splits_long_caption(tmp_path) -> None:
    screenshot = tmp_path / "site.png"
    screenshot.write_bytes(b"png")
    long_caption = "x" * 1100

    class FakeBot:
        def __init__(self) -> None:
            self.photos: list[tuple[str, str | None]] = []
            self.messages: list[tuple[str, str]] = []

        async def send_photo(
            self,
            *,
            chat_id: str,
            photo,
            caption: str | None = None,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.photos.append((chat_id, caption))
            return type(
                "FakeMessage",
                (),
                {"chat": type("FakeChat", (), {"username": "gifrs_team"})(), "message_id": 43},
            )()

        async def send_message(
            self,
            *,
            chat_id: str,
            text: str,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.messages.append((chat_id, text))

    async def scenario():
        bot = FakeBot()
        await _send_channel_site_post(bot, "-1001", screenshot, long_caption)
        return bot

    bot = asyncio.run(scenario())

    assert bot.photos == [("-1001", None)]
    assert "".join(text for _, text in bot.messages) == long_caption


def test_send_channel_text_post_splits_long_text() -> None:
    long_text = "x" * 4100

    class FakeBot:
        def __init__(self) -> None:
            self.messages: list[tuple[str, str]] = []

        async def send_message(
            self,
            *,
            chat_id: str,
            text: str,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.messages.append((chat_id, text))
            return type(
                "FakeMessage",
                (),
                {"chat": type("FakeChat", (), {"username": "gifrs_team"})(), "message_id": 45},
            )()

    async def scenario():
        bot = FakeBot()
        sent = await _send_channel_text_post(bot, "-1001", long_text)
        return bot, sent

    bot, sent = asyncio.run(scenario())

    assert sent.message_id == 45
    assert "".join(text for _, text in bot.messages) == long_text
    assert len(bot.messages) > 1


def test_autopost_once_sends_preview_and_updates_state(tmp_path) -> None:
    class FakeBot:
        def __init__(self) -> None:
            self.messages: list[tuple[str, str]] = []

        async def send_message(
            self,
            *,
            chat_id: str,
            text: str,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.messages.append((chat_id, text))
            return type(
                "FakeMessage",
                (),
                {"chat": type("FakeChat", (), {"username": "gifrs_team"})(), "message_id": 46},
            )()

    async def scenario():
        settings = Settings(
            telegram_bot_token="123:abc",
            telegram_channel_id="-1001",
            autopost_review_chat_id=7,
            data_dir=tmp_path / "data",
            markdown_memory_dir=tmp_path / "memory",
        )
        bot = TelegramKaliyaBot(settings)
        append_autopost_queue_item(bot._autopost_queue_path, AutopostQueueItem(caption="caption"))
        fake_bot = FakeBot()

        result = await bot._run_autopost_once(fake_bot)
        return bot, fake_bot, result

    bot, fake_bot, result = asyncio.run(scenario())

    assert result.posted is False
    assert "предпросмотр" in result.message
    instruction = (
        "Это предпросмотр автопоста. Ответь правкой, отменой или подтверждением. "
        "Если не ответишь, опубликую автоматически через 10 минут."
    )
    assert fake_bot.messages == [
        (7, "caption"),
        (7, instruction),
    ]
    assert load_autopost_queue(bot._autopost_queue_path) == [
        AutopostQueueItem(caption="caption")
    ]
    assert bot._pending_channel_posts[7].caption == "caption"
    assert bot._pending_channel_posts[7].deadline_at
    state = json.loads(bot._autopost_state_path.read_text(encoding="utf-8"))
    assert state["pending_item"]["caption"] == "caption"
    history = json.loads(bot._autopost_history_path.read_text(encoding="utf-8"))
    assert history[-1]["status"] == "preview"


def test_natural_news_message_adds_high_priority_queue_item(tmp_path) -> None:
    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str):
            self.texts.append(text)

    async def scenario():
        settings = Settings(
            telegram_bot_token="123:abc",
            data_dir=tmp_path / "data",
            markdown_memory_dir=tmp_path / "memory",
        )
        bot = TelegramKaliyaBot(settings)
        message = FakeMessage()
        answer = await bot._maybe_enqueue_autopost_news(
            "Новость: в GifRS добавили быстрый редактор мини-сайтов",
            message,
        )
        return bot, message, answer

    bot, message, answer = asyncio.run(scenario())

    assert answer is not None
    assert "Позиция: 1" in message.texts[0]
    assert load_autopost_queue(bot._autopost_queue_path) == [
        AutopostQueueItem(
            caption="Новость: в GifRS добавили быстрый редактор мини-сайтов",
            kind="news",
        )
    ]


def test_queued_news_wins_over_generated_autopost(tmp_path) -> None:
    class FakeGifrsApi:
        async def create_publish_site(self, **kwargs):
            raise AssertionError(kwargs)

    class FakeBot:
        def __init__(self) -> None:
            self.messages: list[tuple[int | str, str]] = []

        async def send_message(
            self,
            *,
            chat_id: int | str,
            text: str,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.messages.append((chat_id, text))
            return type(
                "FakeMessage",
                (),
                {"chat": type("FakeChat", (), {"username": "gifrs_team"})(), "message_id": 47},
            )()

    async def scenario():
        settings = Settings(
            telegram_bot_token="123:abc",
            telegram_channel_id="-1001",
            autopost_review_chat_id=7,
            data_dir=tmp_path / "data",
            markdown_memory_dir=tmp_path / "memory",
        )
        bot = TelegramKaliyaBot(settings)
        bot._gifrs_api = FakeGifrsApi()
        append_autopost_queue_item(
            bot._autopost_queue_path,
            AutopostQueueItem(caption="Новость GifRS", kind="news"),
        )
        fake_bot = FakeBot()
        result = await bot._run_autopost_once(fake_bot)
        return bot, fake_bot, result

    bot, fake_bot, result = asyncio.run(scenario())

    assert result.posted is False
    assert bot._pending_channel_posts[7].autopost_kind == "news"
    assert fake_bot.messages[0] == (7, "Новость GifRS")


def test_expired_autopost_preview_publishes_and_removes_queue_item(tmp_path) -> None:
    class FakeBot:
        def __init__(self) -> None:
            self.messages: list[tuple[int | str, str]] = []

        async def send_message(
            self,
            *,
            chat_id: int | str,
            text: str,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.messages.append((chat_id, text))
            return type(
                "FakeMessage",
                (),
                {"chat": type("FakeChat", (), {"username": "gifrs_team"})(), "message_id": 48},
            )()

    async def scenario():
        settings = Settings(
            telegram_bot_token="123:abc",
            telegram_channel_id="-1001",
            data_dir=tmp_path / "data",
            markdown_memory_dir=tmp_path / "memory",
        )
        bot = TelegramKaliyaBot(settings)
        item = AutopostQueueItem(caption="caption", kind="news")
        append_autopost_queue_item(bot._autopost_queue_path, item)
        bot._set_pending_channel_post(
            7,
            PendingChannelPost(
                screenshot_path=None,
                caption="caption",
                deadline_at=(datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
                source_item=item.to_payload(),
                autopost_kind="news",
            ),
        )
        fake_bot = FakeBot()
        published = await bot._publish_expired_pending_autoposts(fake_bot)
        return bot, fake_bot, published

    bot, fake_bot, published = asyncio.run(scenario())

    assert published is True
    assert fake_bot.messages[0] == ("-1001", "caption")
    assert "https://t.me/gifrs_team/48" in fake_bot.messages[1][1]
    assert load_autopost_queue(bot._autopost_queue_path) == []
    assert bot._pending_channel_posts == {}
    history = json.loads(bot._autopost_history_path.read_text(encoding="utf-8"))
    assert history[-1]["reason"] == "timeout"


def test_pending_caption_edit_updates_text_and_resets_deadline(tmp_path) -> None:
    class FakeAI:
        async def generate(self, prompt: str, **kwargs) -> str:
            del prompt, kwargs
            return "new caption"

    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str, *, parse_mode: str | None = None):
            del parse_mode
            self.texts.append(text)

    class FakeBot:
        async def send_chat_action(self, *, chat_id: int, action: str) -> None:
            del chat_id, action

    async def scenario():
        settings = Settings(
            telegram_bot_token="123:abc",
            telegram_channel_id="-1001",
            data_dir=tmp_path / "data",
            markdown_memory_dir=tmp_path / "memory",
        )
        bot = TelegramKaliyaBot(settings)
        bot._ai = FakeAI()
        old_deadline = (datetime.now(UTC) + timedelta(seconds=10)).isoformat()
        bot._set_pending_channel_post(
            7,
            PendingChannelPost(
                screenshot_path=None,
                caption="old caption",
                deadline_at=old_deadline,
                autopost_kind="news",
            ),
        )
        message = FakeMessage()
        context = type("FakeContext", (), {"bot": FakeBot()})()
        answer = await bot._maybe_handle_pending_channel_post(
            7,
            "сделай веселее",
            message,
            context,
        )
        return bot, message, answer, old_deadline

    bot, message, answer, old_deadline = asyncio.run(scenario())

    assert answer is not None
    assert bot._pending_channel_posts[7].caption == "new caption"
    assert bot._pending_channel_posts[7].deadline_at != old_deadline
    assert "new caption" in message.texts


def test_holiday_plan_skips_already_posted_key(tmp_path) -> None:
    class FakeAI:
        async def generate(self, prompt: str, **kwargs) -> str:
            del prompt, kwargs
            return json.dumps(
                {
                    "suitable": True,
                    "kind": "holiday",
                    "holiday_key": "world-gift-day",
                    "title": "World Gift Day",
                    "site_prompt": "Сделай мини-сайт GifRS для World Gift Day.",
                    "caption_prompt": "Caption для World Gift Day.",
                }
            )

    async def scenario():
        settings = Settings(
            telegram_bot_token="123:abc",
            data_dir=tmp_path / "data",
            markdown_memory_dir=tmp_path / "memory",
        )
        bot = TelegramKaliyaBot(settings)
        bot._ai = FakeAI()
        state = {
            "posted_holiday_keys_by_date": {
                bot._autopost_local_date_key(): ["world-gift-day"]
            }
        }
        return await bot._select_holiday_autopost_plan(state)

    assert asyncio.run(scenario()) is None


def test_generated_holiday_site_is_built_at_due_autopost_slot(tmp_path, monkeypatch) -> None:
    screenshot = tmp_path / "site.png"
    screenshot.write_bytes(b"png")

    class FakeScreenshot:
        path = screenshot

    async def fake_capture(url: str, settings: Settings):
        del url, settings
        return FakeScreenshot()

    class FakeAI:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, prompt: str, **kwargs) -> str:
            del kwargs
            self.calls += 1
            if "Найди актуальный" in prompt:
                return json.dumps(
                    {
                        "suitable": True,
                        "kind": "holiday",
                        "holiday_key": "world-gift-day",
                        "title": "World Gift Day",
                        "site_prompt": "Сделай мини-сайт GifRS для World Gift Day.",
                        "caption_prompt": "Caption для World Gift Day.",
                    }
                )
            return "caption with https://demo.gifrs.uz"

    class FakeGifrsApi:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def create_publish_site(self, *, prompt: str, locale: str):
            self.prompts.append(prompt)
            return GifrsAdvancedAiJob(
                id="job-1",
                site_id="site-1",
                status="success",
                phase="ready",
                slug="demo",
                public_url="https://demo.gifrs.uz",
            )

    class FakeBot:
        def __init__(self) -> None:
            self.photos: list[tuple[int | str, bytes, str | None]] = []
            self.messages: list[tuple[int | str, str]] = []

        async def send_photo(
            self,
            *,
            chat_id: int | str,
            photo,
            caption: str | None = None,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.photos.append((chat_id, photo.read(), caption))
            return type(
                "FakeMessage",
                (),
                {"chat": type("FakeChat", (), {"username": "gifrs_team"})(), "message_id": 49},
            )()

        async def send_message(
            self,
            *,
            chat_id: int | str,
            text: str,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.messages.append((chat_id, text))
            return type(
                "FakeMessage",
                (),
                {"chat": type("FakeChat", (), {"username": "gifrs_team"})(), "message_id": 50},
            )()

    async def scenario():
        settings = Settings(
            telegram_bot_token="123:abc",
            telegram_channel_id="-1001",
            autopost_review_chat_id=7,
            data_dir=tmp_path / "data",
            markdown_memory_dir=tmp_path / "memory",
        )
        bot = TelegramKaliyaBot(settings)
        fake_ai = FakeAI()
        fake_api = FakeGifrsApi()
        bot._ai = fake_ai
        bot._gifrs_api = fake_api
        fake_bot = FakeBot()
        result = await bot._run_autopost_once(fake_bot)
        return bot, fake_bot, fake_api, result

    monkeypatch.setattr("kaliya.telegram_bot.capture_site_screenshot", fake_capture)
    bot, fake_bot, fake_api, result = asyncio.run(scenario())

    assert result.posted is False
    assert fake_api.prompts == ["Сделай мини-сайт GifRS для World Gift Day."]
    assert fake_bot.photos == [(7, b"png", "caption with https://demo.gifrs.uz")]
    assert bot._pending_channel_posts[7].holiday_key == "world-gift-day"


def test_pending_channel_posts_persist_to_disk(tmp_path) -> None:
    screenshot = tmp_path / "site.png"
    screenshot.write_bytes(b"png")
    path = tmp_path / "pending_channel_posts.json"

    _save_pending_channel_posts(path, {7: PendingChannelPost(screenshot, "caption")})

    loaded = _load_pending_channel_posts(path)

    assert loaded == {7: PendingChannelPost(screenshot, "caption")}


def test_bot_loads_pending_channel_posts_on_start(tmp_path) -> None:
    screenshot = tmp_path / "site.png"
    screenshot.write_bytes(b"png")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _save_pending_channel_posts(
        data_dir / "pending_channel_posts.json",
        {7: PendingChannelPost(screenshot, "caption")},
    )

    settings = Settings(
        telegram_bot_token="123:abc",
        telegram_channel_id="-1001",
        data_dir=data_dir,
        markdown_memory_dir=tmp_path / "memory",
    )

    bot = TelegramKaliyaBot(settings)

    assert bot._pending_channel_posts == {7: PendingChannelPost(screenshot, "caption")}


def test_pending_channel_post_confirmation_publishes_and_clears(tmp_path) -> None:
    screenshot = tmp_path / "site.png"
    screenshot.write_bytes(b"png")

    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str):
            self.texts.append(text)

    class FakeBot:
        def __init__(self) -> None:
            self.photos: list[tuple[str, bytes, str | None]] = []

        async def send_chat_action(self, *, chat_id: int, action: str) -> None:
            del chat_id, action

        async def send_photo(
            self,
            *,
            chat_id: str,
            photo,
            caption: str | None = None,
            parse_mode: str | None = None,
        ):
            del parse_mode
            self.photos.append((chat_id, photo.read(), caption))
            return type(
                "FakeMessage",
                (),
                {"chat": type("FakeChat", (), {"username": "gifrs_team"})(), "message_id": 44},
            )()

        async def send_message(
            self,
            *,
            chat_id: str,
            text: str,
            parse_mode: str | None = None,
        ):
            del parse_mode
            raise AssertionError((chat_id, text))

    async def scenario():
        settings = Settings(
            telegram_bot_token="123:abc",
            telegram_channel_id="-1001",
            data_dir=tmp_path / "data",
            markdown_memory_dir=tmp_path / "memory",
        )
        bot = TelegramKaliyaBot(settings)
        bot._set_pending_channel_post(7, PendingChannelPost(screenshot, "caption"))
        message = FakeMessage()
        context = type("FakeContext", (), {"bot": FakeBot()})()

        answer = await bot._maybe_handle_pending_channel_post(
            7,
            "отправляй",
            message,
            context,
        )
        return bot, message, context.bot, answer

    bot, message, fake_bot, answer = asyncio.run(scenario())

    assert "https://t.me/gifrs_team/44" in answer
    assert "https://t.me/gifrs_team/44" in message.texts[0]
    assert fake_bot.photos == [("-1001", b"png", "caption")]
    assert 7 not in bot._pending_channel_posts
    assert json.loads((tmp_path / "data" / "pending_channel_posts.json").read_text()) == {}


def test_pending_channel_post_confirmation_without_preview_does_not_fall_through(
    tmp_path,
) -> None:
    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str):
            self.texts.append(text)

    async def scenario():
        settings = Settings(
            telegram_bot_token="123:abc",
            telegram_channel_id="-1001",
            data_dir=tmp_path / "data",
            markdown_memory_dir=tmp_path / "memory",
        )
        bot = TelegramKaliyaBot(settings)
        message = FakeMessage()
        context = type("FakeContext", (), {"bot": object()})()

        answer = await bot._maybe_handle_pending_channel_post(
            7,
            "отправляй",
            message,
            context,
        )
        return message, answer

    message, answer = asyncio.run(scenario())

    assert answer is not None
    assert "Не вижу активного предпросмотра" in answer
    assert message.texts == [answer]


def test_pending_channel_post_cancel_clears_without_publish(tmp_path) -> None:
    screenshot = tmp_path / "site.png"
    screenshot.write_bytes(b"png")

    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str):
            self.texts.append(text)

    async def scenario():
        settings = Settings(
            telegram_bot_token="123:abc",
            telegram_channel_id="-1001",
            data_dir=tmp_path / "data",
            markdown_memory_dir=tmp_path / "memory",
        )
        bot = TelegramKaliyaBot(settings)
        bot._set_pending_channel_post(7, PendingChannelPost(screenshot, "caption"))
        message = FakeMessage()
        context = type("FakeContext", (), {"bot": object()})()

        answer = await bot._maybe_handle_pending_channel_post(7, "отмена", message, context)
        return bot, message, answer

    bot, message, answer = asyncio.run(scenario())

    assert answer == "Ок, не публикую. Предпросмотр сброшен."
    assert message.texts == [answer]
    assert 7 not in bot._pending_channel_posts
    assert json.loads((tmp_path / "data" / "pending_channel_posts.json").read_text()) == {}


def test_image_reference_paths_accept_photos_and_image_documents(tmp_path) -> None:
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"jpg")
    document = tmp_path / "document.pdf"
    document.write_bytes(b"pdf")

    assert _image_reference_paths({"content_type": "photo", "local_path": str(photo)}) == [photo]
    assert _image_reference_paths({"content_type": "document", "local_path": str(photo)}) == [
        photo
    ]
    assert _image_reference_paths({"content_type": "document", "local_path": str(document)}) == []


def test_generated_image_answer_mentions_saved_workspace_path(tmp_path) -> None:
    settings = Settings(telegram_bot_token="123:abc", workspace_root=tmp_path)
    image = tmp_path / "generated" / "images" / "answer.png"

    answer = _generated_image_answer(image, settings)

    assert "generated/images/answer.png" in answer


def test_bot_delete_request_waits_for_confirmation_and_can_cancel(tmp_path) -> None:
    target = tmp_path / "generated" / "old.txt"
    target.parent.mkdir()
    target.write_text("old", encoding="utf-8")
    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
        workspace_root=tmp_path,
    )
    bot = TelegramKaliyaBot(settings)

    answer = bot._maybe_handle_delete_request(100, "удали generated/old.txt")

    assert answer is not None
    assert "Удаление требует подтверждения" in answer
    assert target.exists()

    cancel_answer = bot._maybe_handle_delete_request(100, "что такое docker compose")

    assert cancel_answer is None
    assert target.exists()
    assert bot._maybe_handle_delete_request(100, "да") is None
    assert target.exists()


def test_casual_video_prompt_is_friendly_not_dry_analysis() -> None:
    prompt = _media_prompt(
        "video",
        "",
        "/tmp/video.mp4",
        None,
        "Sampled video frames: 2",
        casual_video=True,
    )

    assert "просто поделился" in prompt
    assert "Проанализируй" not in prompt
    assert "не перечисляй transcript" in prompt


def test_video_link_share_mode_changes_by_explicit_request() -> None:
    casual = _prompt_with_video_share_mode(
        "https://www.instagram.com/reel/abc",
        explicit_analysis=False,
    )
    explicit = _prompt_with_video_share_mode(
        "проанализируй https://www.instagram.com/reel/abc",
        explicit_analysis=True,
    )

    assert "просто поделился" in casual
    assert "сухой подробный анализ" in casual
    assert "явно просит разобрать" in explicit


def test_memory_system_formatters() -> None:
    stats_text = _format_memory_system_stats(
        MemorySystemStats(
            sources=1,
            episodes=2,
            chunks=3,
            embeddings=4,
            entities=5,
            relations=6,
            relation_evidence=7,
        )
    )
    rebuild_text = _format_memory_rebuild_result(
        MemoryRebuildResult(
            index=MemoryIndexStats(
                sources_seen=8,
                sources_indexed=9,
                episodes_created=10,
                chunks_created=11,
                chunks_skipped=12,
                obsolete_sources_deleted=13,
            ),
            embeddings_created=14,
        )
    )

    assert "sources: 1" in stats_text
    assert "relations: 6" in stats_text
    assert "sources seen: 8" in rebuild_text
    assert "embeddings created: 14" in rebuild_text


def test_memory_rebuild_embedding_flag_parser() -> None:
    assert _memory_rebuild_requests_embeddings(["embeddings"]) is True
    assert _memory_rebuild_requests_embeddings(["vector"]) is True
    assert _memory_rebuild_requests_embeddings(["plain"]) is False


def test_memory_inspect_arg_parser() -> None:
    assert _parse_memory_inspect_args(["#12"]) == ("memory", 12)
    assert _parse_memory_inspect_args(["relation", "#5"]) == ("relation", 5)
    assert _parse_memory_inspect_args(["entities", "7"]) == ("entity", 7)
    assert _parse_memory_inspect_args(["unknown", "7"]) is None
    assert _parse_memory_inspect_args(["relation", "nope"]) is None


def test_memory_context_uses_legacy_memory_when_kg_disabled(tmp_path) -> None:
    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
        kg_memory_enabled=False,
    )
    bot = TelegramKaliyaBot(settings)
    bot._kg_memory.observe_text(
        "Калия должна помнить Knowledge Graph и SQL чаты.",
        source_key="test",
    )

    context = bot._memory_context("Knowledge Graph SQL")

    assert "Markdown memory files:" in context
    assert "Relevant memory:" not in context


def test_memory_context_adds_relevant_kg_memory_when_enabled(tmp_path) -> None:
    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
        kg_memory_enabled=True,
        kg_memory_retrieval_top_k=4,
        kg_memory_max_context_chars=2000,
    )
    bot = TelegramKaliyaBot(settings)
    bot._kg_memory.observe_text(
        "Калия должна помнить Knowledge Graph и старые SQL чаты.",
        source_key="test",
    )

    context = bot._memory_context("как устроена Knowledge Graph память SQL")

    assert "Relevant memory:" in context
    assert "Knowledge Graph" in context
    assert "Permanent Markdown/SQLite memory:" in context


def test_memory_graph_command_returns_graph_context(tmp_path) -> None:
    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str):
            self.texts.append(text)

    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
        kg_memory_retrieval_top_k=8,
    )
    bot = TelegramKaliyaBot(settings)
    bot._kg_memory.observe_text(
        "Калия должна помнить Knowledge Graph и старые SQL-чаты.",
        source_key="test",
    )
    message = FakeMessage()

    asyncio.run(bot._memory_graph(message, ["Knowledge", "Graph", "SQL"]))

    assert len(message.texts) == 1
    assert "Knowledge Graph:" in message.texts[0]
    assert "Knowledge Graph Memory" in message.texts[0]


def test_memory_inspect_command_returns_item_details(tmp_path) -> None:
    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str):
            self.texts.append(text)

    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
    )
    bot = TelegramKaliyaBot(settings)
    bot._kg_memory.observe_text(
        "Калия должна помнить Knowledge Graph и старые SQL-чаты.",
        source_key="test",
    )
    relation_id = bot._kg_memory.graph_for_query("Knowledge Graph").facts[0].relation.id
    message = FakeMessage()

    asyncio.run(bot._memory_inspect(message, ["relation", str(relation_id)]))

    assert len(message.texts) == 1
    assert "Memory inspect: relation" in message.texts[0]
    assert "Evidence:" in message.texts[0]


def test_memory_forget_command_rejects_relation(tmp_path) -> None:
    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str):
            self.texts.append(text)

    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
    )
    bot = TelegramKaliyaBot(settings)
    bot._kg_memory.observe_text(
        "Калия должна помнить Knowledge Graph и старые SQL-чаты.",
        source_key="test",
    )
    relation_id = bot._kg_memory.graph_for_query("Knowledge Graph").facts[0].relation.id
    message = FakeMessage()

    asyncio.run(bot._memory_forget(message, ["relation", str(relation_id)]))

    assert message.texts == [f"Relation #{relation_id} помечена как rejected."]
    assert "status: rejected" in bot._kg_memory.inspect_item("relation", relation_id)


def test_memory_forget_topic_command_lists_candidates_without_rejecting(tmp_path) -> None:
    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str):
            self.texts.append(text)

    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
    )
    bot = TelegramKaliyaBot(settings)
    bot._kg_memory.observe_text(
        "Калия должна помнить Knowledge Graph и старые SQL-чаты.",
        source_key="test",
    )
    relation_id = bot._kg_memory.graph_for_query("Knowledge Graph").facts[0].relation.id
    message = FakeMessage()

    asyncio.run(bot._memory_forget(message, ["topic", "Knowledge", "Graph"]))

    assert len(message.texts) == 1
    assert "Forget candidates:" in message.texts[0]
    assert f"relation #{relation_id}" in message.texts[0]
    assert "/memory inspect relation ID" in message.texts[0]
    assert "status: active" in bot._kg_memory.inspect_item("relation", relation_id)


def test_memory_maintenance_command_returns_health_report(tmp_path) -> None:
    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str):
            self.texts.append(text)

    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
    )
    bot = TelegramKaliyaBot(settings)
    bot._kg_memory.observe_text(
        "Калия должна помнить Knowledge Graph.",
        source_key="test",
    )
    message = FakeMessage()

    asyncio.run(bot._memory_maintenance(message))

    assert len(message.texts) == 1
    assert "KG maintenance report:" in message.texts[0]
    assert "Stats:" in message.texts[0]


def test_memory_review_and_confirm_commands(tmp_path) -> None:
    class FakeMessage:
        def __init__(self) -> None:
            self.texts: list[str] = []

        async def reply_text(self, text: str):
            self.texts.append(text)

    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
    )
    bot = TelegramKaliyaBot(settings)
    bot._kg_memory.observe_text(
        "коротко",
        extra_extraction=MemoryExtraction(
            relations=(
                ExtractedRelation(
                    source_name="Пользователь",
                    source_type="person",
                    relation_type="wants",
                    target_name="quiet replies",
                    target_type="preference",
                    fact_text="Пользователь возможно хочет короткие ответы.",
                    evidence_quote="коротко",
                    confidence=0.6,
                    status="uncertain",
                ),
            )
        ),
    )
    relation_id = bot._kg_memory._graph.relations_by_status("uncertain")[0].id
    message = FakeMessage()

    asyncio.run(bot._memory_review(message))
    asyncio.run(bot._memory_confirm(message, ["relation", str(relation_id)]))

    assert f"relation #{relation_id}" in message.texts[0]
    assert message.texts[1] == f"Relation #{relation_id} подтверждена и помечена active."
    assert "status: active" in bot._kg_memory.inspect_item("relation", relation_id)


def test_kg_autosave_observes_telegram_message_when_enabled(tmp_path) -> None:
    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
        kg_memory_enabled=True,
        kg_auto_save_enabled=True,
    )
    bot = TelegramKaliyaBot(settings)

    asyncio.run(
        bot._maybe_observe_kg_memory(
            user_text="Запомни: мне лучше локальный векторный Knowledge Graph.",
            assistant_answer="ок",
            analysis="",
            chat_id=7,
            user_id=8,
            source_message_id=9,
        )
    )
    stats = bot._kg_memory.stats()
    context = bot._kg_memory.context_for_query("локальный векторный Knowledge Graph")

    assert stats.sources == 1
    assert stats.chunks == 1
    assert "Relevant memory:" in context
    assert "локальный векторный Knowledge Graph" in context


def test_kg_autosave_embeds_observed_message_when_embeddings_enabled(tmp_path) -> None:
    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
        kg_memory_enabled=True,
        kg_auto_save_enabled=True,
        kg_embeddings_enabled=True,
    )
    bot = TelegramKaliyaBot(settings)
    bot._kg_embedding_backend_cache = DeterministicEmbeddingBackend(dim=32)

    asyncio.run(
        bot._maybe_observe_kg_memory(
            user_text="Запомни: hybrid retrieval должен искать semantic memory.",
            assistant_answer="ок",
            analysis="",
            chat_id=7,
            user_id=8,
            source_message_id=9,
        )
    )
    stats = bot._kg_memory.stats()
    context = bot._kg_memory.context_for_query(
        "semantic retrieval",
        embedding_backend=bot._get_kg_embedding_backend(),
    )

    assert stats.embeddings == 1
    assert "Relevant memory:" in context


def test_kg_autosave_uses_llm_extraction_when_enabled(tmp_path) -> None:
    class FakeAI:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def generate(self, prompt: str, **kwargs):
            self.prompts.append(prompt)
            return """
            {
              "should_save": true,
              "reason": "project decision",
              "entities": [
                {"name": "Kaliya", "entity_type": "project", "confidence": 0.9},
                {"name": "Graph Review", "entity_type": "feature", "confidence": 0.85}
              ],
              "relations": [
                {
                  "source_name": "Kaliya",
                  "source_type": "project",
                  "relation_type": "needs",
                  "target_name": "Graph Review",
                  "target_type": "feature",
                  "fact_text": "Kaliya needs graph review tooling.",
                  "evidence_quote": "graph review",
                  "confidence": 0.86,
                  "status": "active"
                }
              ]
            }
            """

    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
        kg_memory_enabled=True,
        kg_auto_save_enabled=True,
        kg_llm_extraction_enabled=True,
    )
    bot = TelegramKaliyaBot(settings)
    fake_ai = FakeAI()
    bot._ai = fake_ai

    asyncio.run(
        bot._maybe_observe_kg_memory(
            user_text="надо сделать graph review",
            assistant_answer="сделаю",
            analysis="",
            chat_id=7,
            user_id=8,
            source_message_id=9,
        )
    )
    context = bot._kg_memory.graph_context_for_query("Graph Review")

    assert fake_ai.prompts
    assert "Return ONLY valid JSON" in fake_ai.prompts[0]
    assert "Graph Review" in context
    assert "Kaliya needs graph review tooling." in context


def test_kg_autosave_skips_llm_extraction_for_sensitive_text(tmp_path) -> None:
    class FakeAI:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def generate(self, prompt: str, **kwargs):
            self.prompts.append(prompt)
            return "{}"

    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        markdown_memory_dir=tmp_path / "memory",
        kg_memory_enabled=True,
        kg_auto_save_enabled=True,
        kg_llm_extraction_enabled=True,
    )
    bot = TelegramKaliyaBot(settings)
    fake_ai = FakeAI()
    bot._ai = fake_ai

    asyncio.run(
        bot._maybe_observe_kg_memory(
            user_text="запомни: api_key=sk-SECRETSECRETSECRET",
            assistant_answer="ок",
            analysis="",
            chat_id=7,
            user_id=8,
            source_message_id=9,
        )
    )

    assert fake_ai.prompts == []
    assert bot._kg_memory.stats().chunks == 0
