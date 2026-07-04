from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from telegram import BotCommand, Chat, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import NetworkError, TelegramError, TimedOut
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from kaliya.ai import OPENAI_USER_ERROR_TYPES, KaliyaAI
from kaliya.autopost import (
    AutopostQueueItem,
    append_autopost_history,
    append_autopost_queue_item,
    load_autopost_queue,
    load_autopost_state,
    parse_datetime,
    remove_autopost_queue_item,
    save_autopost_state,
    seconds_until_next_autopost,
    utc_now_iso,
)
from kaliya.config import Settings, load_settings
from kaliya.delete_confirm import (
    PendingDeleteManager,
    build_delete_plan,
    format_delete_plan,
    format_delete_result,
    is_delete_confirmation,
    is_delete_request,
)
from kaliya.direct_workspace import (
    format_sync_result,
    is_direct_workspace_request,
    prepare_workspace_mirror,
    sync_workspace_changes,
)
from kaliya.gifrs_api import GifrsAdvancedAiJob, GifrsApiClient
from kaliya.image_generator import (
    ImageGenerationError,
    ImageGenerator,
    is_image_generation_request,
)
from kaliya.link_reader import fetch_link_summaries, format_link_context
from kaliya.markdown_memory import MarkdownMemory
from kaliya.media_analyzer import (
    MediaAnalysis,
    analyze_local_media,
    analyze_video_url,
    format_media_analysis,
    is_explicit_video_analysis_request,
    is_still_image_file,
    is_supported_video_link,
)
from kaliya.memory_decider import (
    build_memory_decision_prompt,
    explicit_memory_decision,
    parse_memory_decision,
)
from kaliya.memory_extractor import (
    MemoryExtraction,
    build_llm_memory_extraction_prompt,
    parse_llm_memory_extraction,
)
from kaliya.memory_system import (
    KaliyaMemorySystem,
    MemoryRebuildResult,
    MemorySystemStats,
    normalize_inspect_kind,
)
from kaliya.site_screenshot import SiteScreenshotError, capture_site_screenshot
from kaliya.storage import (
    MEMORY_IDEA,
    MEMORY_IMPORTANT,
    MemoryStore,
    extract_urls,
    memory_title_from_text,
)
from kaliya.telegram_formatting import telegram_html_chunks
from kaliya.text_safety import contains_secret_like_text
from kaliya.vector_memory import EmbeddingBackend, SentenceTransformersEmbeddingBackend

LOGGER = logging.getLogger(__name__)
TELEGRAM_MESSAGE_LIMIT = 4096
SAFE_MESSAGE_LIMIT = 3900
TELEGRAM_PHOTO_CAPTION_LIMIT = 1024
MEDIA_DOWNLOAD_ATTEMPTS = 3
MEDIA_DOWNLOAD_RETRY_DELAY_SECONDS = 1.5
TYPING_REFRESH_SECONDS = 4.0
MAX_AUTO_SEND_FILES = 20
TELEGRAM_UPLOAD_MAX_BYTES = 50 * 1024 * 1024
AUTOPOST_EMPTY_SLEEP_SECONDS = 60
T = TypeVar("T")
BOT_COMMANDS = [
    BotCommand("start", "Запустить GifRS AI Bot"),
    BotCommand("help", "Помощь и команды"),
    BotCommand("model", "Показать модель Codex"),
    BotCommand("post_site", "Предпросмотр поста с мини-сайтом"),
    BotCommand("autopost", "Очередь автопостинга"),
    BotCommand("reset", "Очистить короткий контекст"),
    BotCommand("memory", "Показать постоянную память"),
    BotCommand("remember", "Сохранить важное или идею"),
    BotCommand("idea", "Сохранить идею"),
    BotCommand("important", "Сохранить важное"),
]


@dataclass(frozen=True)
class DirectWorkspaceResult:
    answer: str
    files: list[Path]


@dataclass(frozen=True)
class PostSiteRequest:
    url: str
    caption: str


@dataclass(frozen=True)
class PendingChannelPost:
    screenshot_path: Path | None
    caption: str
    url: str | None = None
    deadline_at: str | None = None
    source_item: dict[str, str] | None = None
    autopost_kind: str = "manual"
    holiday_key: str | None = None


@dataclass(frozen=True)
class AutopostRunResult:
    posted: bool
    message: str
    post_url: str | None = None


@dataclass(frozen=True)
class PreparedAutopostPost:
    caption: str
    screenshot_path: Path | None = None
    url: str | None = None
    source_item: AutopostQueueItem | None = None
    kind: str = "manual"
    holiday_key: str | None = None


@dataclass(frozen=True)
class GeneratedAutopostPlan:
    kind: str
    title: str
    site_prompt: str
    caption_prompt: str
    holiday_key: str | None = None


class TelegramKaliyaBot:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ai = KaliyaAI(settings)
        self._gifrs_api = GifrsApiClient(settings)
        self._delete_manager = PendingDeleteManager(
            settings.workspace_root,
            ttl_seconds=settings.delete_confirmation_ttl_seconds,
        )
        self._image_generator = ImageGenerator(settings)
        self._store = MemoryStore(settings.data_dir)
        self._markdown_memory = MarkdownMemory(
            settings.markdown_memory_dir,
            settings.markdown_memory_max_chars,
            enabled=settings.markdown_memory_enabled,
        )
        self._kg_memory = KaliyaMemorySystem(
            data_dir=settings.data_dir,
            markdown_dir=settings.markdown_memory_dir,
        )
        self._pending_channel_posts_path = settings.data_dir / "pending_channel_posts.json"
        self._pending_channel_posts: dict[int, PendingChannelPost] = (
            _load_pending_channel_posts(self._pending_channel_posts_path)
        )
        self._autopost_queue_path = settings.data_dir / "autopost_queue.json"
        self._autopost_state_path = settings.data_dir / "autopost_state.json"
        self._autopost_history_path = settings.data_dir / "autopost_history.json"
        self._autopost_task: asyncio.Task[None] | None = None
        self._kg_embedding_backend_cache: EmbeddingBackend | None = None
        self._sync_sqlite_memories_to_markdown()
        self._bot_id: int | None = None
        self._bot_username: str | None = None
        self._application = (
            Application.builder()
            .token(settings.telegram_bot_token)
            .post_init(self._post_init)
            .post_shutdown(self._post_shutdown)
            .build()
        )
        self._register_handlers()

    def run(self) -> None:
        LOGGER.info(
            "GifRS AI Bot is starting with provider %s and model %s",
            self._ai.provider,
            self._ai.model,
        )
        self._application.run_polling(allowed_updates=Update.ALL_TYPES)

    async def _post_init(self, application: Application) -> None:
        await application.bot.set_my_commands(BOT_COMMANDS)
        LOGGER.info("Telegram bot command menu was updated.")
        if self._settings.autopost_enabled:
            if not self._settings.telegram_channel_id:
                LOGGER.warning("Autopost is enabled but TELEGRAM_CHANNEL_ID is not configured.")
                return
            self._autopost_task = application.create_task(
                self._autopost_loop(application),
                name="gifrs-autopost-loop",
            )
            LOGGER.info(
                "Autopost loop started with interval %s seconds.",
                self._settings.autopost_interval_seconds,
            )

    async def _post_shutdown(self, application: Application) -> None:
        del application
        if self._autopost_task is None:
            return
        self._autopost_task.cancel()
        with suppress(asyncio.CancelledError):
            await self._autopost_task

    def _register_handlers(self) -> None:
        self._application.add_handler(CommandHandler("start", self._start))
        self._application.add_handler(CommandHandler("help", self._help))
        self._application.add_handler(CommandHandler("reset", self._reset))
        self._application.add_handler(CommandHandler("model", self._model))
        self._application.add_handler(CommandHandler("post_site", self._post_site))
        self._application.add_handler(CommandHandler("autopost", self._autopost))
        self._application.add_handler(CommandHandler("memory", self._memory))
        self._application.add_handler(CommandHandler("remember", self._remember))
        self._application.add_handler(CommandHandler("idea", self._idea))
        self._application.add_handler(CommandHandler("important", self._important))
        self._application.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self._message)
        )
        self._application.add_handler(
            MessageHandler(
                filters.PHOTO
                | filters.VIDEO
                | filters.VOICE
                | filters.AUDIO
                | filters.Document.ALL,
                self._media,
            )
        )
        self._application.add_error_handler(self._error)

    async def _start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if not self._is_authorized(update):
            return
        if update.effective_message:
            await update.effective_message.reply_text(
                "Привет. Я GifRS AI Bot, social/product помощница GifRS с Codex внутри. "
                "Пиши, если нужен пост, промпт, анонс, текст про шаблон или разбор обновления."
            )

    async def _help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if not self._is_authorized(update):
            return
        if update.effective_message:
            await update.effective_message.reply_text(
                "/start - старт\n"
                "/reset - очистить короткий контекст текущего чата\n"
                "/model - показать модель\n"
                "/post_site URL | текст - предпросмотр фото+caption перед публикацией\n\n"
                "/autopost status - показать очередь автопостинга\n"
                "/autopost add URL | текст - добавить пост в очередь\n"
                "/autopost now - опубликовать следующий пост сразу\n\n"
                "/memory - показать постоянную память\n"
                "/memory search текст - поиск по новой KG-памяти\n"
                "/memory graph текст - связи графа вокруг темы\n"
                "/memory inspect [type] id - показать source/evidence\n"
                "/memory forget [type] id - soft-delete памяти\n"
                "/memory forget topic текст - найти кандидатов для forget\n"
                "/memory review - посмотреть uncertain facts\n"
                "/memory confirm relation id - подтвердить fact\n"
                "/memory maintenance - health report памяти\n"
                "/memory stats - статистика новой KG-памяти\n"
                "/memory rebuild - пересобрать индекс новой KG-памяти\n"
                "/memory export graph [json|dot] - экспорт графа памяти\n"
                "/memory important - важные вещи\n"
                "/memory idea - идеи\n"
                "/remember important текст - сохранить важное\n"
                "/remember idea текст - сохранить идею\n"
                "/important текст - быстро сохранить важное\n"
                "/idea текст - быстро сохранить идею\n\n"
                "В личке отвечаю на все сообщения. В группе отвечаю на mention или reply."
            )

    async def _post_site(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        message = update.effective_message
        chat = update.effective_chat
        if message is None or chat is None or not message.text:
            return
        if not self._settings.telegram_channel_id:
            await message.reply_text("TELEGRAM_CHANNEL_ID не настроен в .env.")
            return

        request = _parse_post_site_command(message.text)
        if request is None:
            await message.reply_text(
                "Используй: /post_site https://site.gifrs.uz/ | текст поста"
            )
            return

        try:
            async with _typing_indicator(context.bot, chat.id):
                screenshot = await capture_site_screenshot(request.url, self._settings)
                self._set_pending_channel_post(
                    chat.id,
                    PendingChannelPost(
                        screenshot_path=screenshot.path,
                        caption=request.caption,
                    ),
                )
                await _send_preview_site_post(message, screenshot.path, request.caption)
        except SiteScreenshotError as exc:
            LOGGER.exception("Site screenshot failed")
            await message.reply_text(str(exc))
            return
        except RuntimeError as exc:
            LOGGER.exception("Site post preview failed")
            await message.reply_text(f"Не смогла собрать предпросмотр: {exc}")
            return

        await message.reply_text(
            "Это предпросмотр поста. Если всё ок, напиши: отправляй\n"
            "Если не надо публиковать, напиши: отмена"
        )

    async def _autopost(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        message = update.effective_message
        if message is None:
            return

        subcommand = context.args[0].strip().lower() if context.args else "status"
        if subcommand in {"status", "статус"}:
            await message.reply_text(self._autopost_status_text())
            return

        if subcommand in {"add", "добавь", "добавить"}:
            raw_text = " ".join(context.args[1:]).strip()
            item = _parse_autopost_add_text(raw_text)
            if item is None:
                await message.reply_text(
                    "Используй: /autopost add https://site.gifrs.uz/ | текст поста\n"
                    "Можно и без ссылки: /autopost add текстовый пост"
                )
                return
            position = append_autopost_queue_item(self._autopost_queue_path, item)
            await message.reply_text(f"Добавила в очередь автопостинга. Позиция: {position}.")
            return

        if subcommand in {"now", "run", "post", "сейчас", "опубликуй"}:
            result = await self._run_autopost_once(context.bot)
            await message.reply_text(result.message)
            return

        await message.reply_text(
            "Используй: /autopost status, /autopost add URL | текст или /autopost now"
        )

    async def _reset(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if not self._is_authorized(update):
            return
        if update.effective_chat and update.effective_message:
            self._ai.reset(update.effective_chat.id)
            await update.effective_message.reply_text(
                "Короткий контекст очищен. Постоянная память и история в SQLite сохранены."
            )

    async def _model(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if not self._is_authorized(update):
            return
        if update.effective_message:
            await update.effective_message.reply_text(
                f"Провайдер: {self._ai.provider}\nМодель: {self._ai.model}"
            )

    async def _memory(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        message = update.effective_message
        if message is None:
            return

        if context.args:
            subcommand = context.args[0].strip().lower()
            if subcommand == "search":
                await self._memory_search(message, context.args[1:])
                return
            if subcommand == "graph":
                await self._memory_graph(message, context.args[1:])
                return
            if subcommand == "inspect":
                await self._memory_inspect(message, context.args[1:])
                return
            if subcommand == "forget":
                await self._memory_forget(message, context.args[1:])
                return
            if subcommand == "review":
                await self._memory_review(message)
                return
            if subcommand == "confirm":
                await self._memory_confirm(message, context.args[1:])
                return
            if subcommand in {"maintenance", "health"}:
                await self._memory_maintenance(message)
                return
            if subcommand == "stats":
                await message.reply_text(_format_memory_system_stats(self._kg_memory.stats()))
                return
            if subcommand == "rebuild":
                try:
                    embedding_backend = self._get_kg_embedding_backend(
                        force=_memory_rebuild_requests_embeddings(context.args[1:])
                    )
                    result = self._kg_memory.rebuild(
                        embedding_backend=embedding_backend,
                        embedding_batch_size=self._settings.kg_embedding_batch_size,
                    )
                except RuntimeError as exc:
                    LOGGER.exception("KG memory rebuild failed")
                    await message.reply_text(f"Не смогла пересобрать KG-память: {exc}")
                    return
                reply = _format_memory_rebuild_result(result)
                if embedding_backend is None:
                    reply = f"{reply}\n{_memory_rebuild_hint(False)}"
                await message.reply_text(reply)
                return
            if subcommand == "export":
                await self._memory_export(message, context.args[1:])
                return

        kind = _normalize_memory_kind(context.args[0]) if context.args else None
        if context.args and kind is None:
            await message.reply_text(
                "Используй: /memory, /memory important, /memory idea, "
                "/memory search текст, /memory graph текст, /memory inspect [type] id, "
                "/memory forget [type] id, /memory forget topic текст, /memory review, "
                "/memory confirm relation id, /memory maintenance, /memory stats, "
                "/memory rebuild или /memory export graph [json|dot]"
            )
            return

        entries = self._store.list_memories(kind=kind, limit=20)
        if not entries:
            label = kind or "памяти"
            await message.reply_text(f"Пока нет записей в {label}.")
            return

        lines = ["Постоянная память:"]
        for entry in entries:
            label = "важно" if entry.kind == MEMORY_IMPORTANT else "идея"
            body = entry.body.strip().replace("\n", " ")
            if len(body) > 180:
                body = body[:179].rstrip() + "..."
            lines.append(f"#{entry.id} [{label}] {entry.title}\n{body}")
        await message.reply_text("\n\n".join(lines))

    async def _memory_search(self, message, args: list[str]) -> None:
        query = " ".join(args).strip()
        if not query:
            await message.reply_text("Используй: /memory search текст")
            return

        try:
            text = self._kg_memory.context_for_query(
                query,
                embedding_backend=self._get_kg_embedding_backend(),
                top_k=self._settings.kg_memory_retrieval_top_k,
                graph_hops=self._settings.kg_memory_graph_hops,
                max_chars=self._settings.kg_memory_max_context_chars,
            )
        except RuntimeError as exc:
            LOGGER.exception("KG memory search failed")
            await message.reply_text(f"Не смогла выполнить KG-поиск: {exc}")
            return
        if not text:
            await message.reply_text(
                "В новой KG-памяти ничего не нашла. Попробуй /memory rebuild."
            )
            return
        for chunk in split_telegram_text(text):
            await message.reply_text(chunk)

    async def _memory_graph(self, message, args: list[str]) -> None:
        query = " ".join(args).strip()
        if not query:
            await message.reply_text("Используй: /memory graph текст")
            return

        text = self._kg_memory.graph_context_for_query(
            query,
            hops=self._settings.kg_memory_graph_hops,
            limit=self._settings.kg_memory_retrieval_top_k,
            max_chars=self._settings.kg_memory_max_context_chars,
        )
        if not text:
            await message.reply_text(
                "В графе пока нет связей вокруг этой темы. Попробуй /memory rebuild."
            )
            return
        for chunk in split_telegram_text(text):
            await message.reply_text(chunk)

    async def _memory_inspect(self, message, args: list[str]) -> None:
        parsed = _parse_memory_inspect_args(args)
        if parsed is None:
            await message.reply_text(
                "Используй: /memory inspect #id или "
                "/memory inspect relation|entity|chunk|source|episode|message id"
            )
            return

        kind, item_id = parsed
        text = self._kg_memory.inspect_item(
            kind,
            item_id,
            max_chars=self._settings.kg_memory_max_context_chars,
        )
        if not text:
            await message.reply_text(f"Не нашла {kind} #{item_id}.")
            return
        for chunk in split_telegram_text(text):
            await message.reply_text(chunk)

    async def _memory_forget(self, message, args: list[str]) -> None:
        if args and args[0].strip().lower() in {"topic", "search", "query", "text"}:
            await self._memory_forget_candidates(message, args[1:])
            return

        parsed = _parse_memory_inspect_args(args)
        if parsed is None:
            await message.reply_text(
                "Используй: /memory forget #id, /memory forget relation id "
                "или /memory forget topic текст"
            )
            return

        kind, item_id = parsed
        result = self._kg_memory.forget_item(kind, item_id)
        await message.reply_text(result.message)

    async def _memory_forget_candidates(self, message, args: list[str]) -> None:
        query = " ".join(args).strip()
        if not query:
            await message.reply_text("Используй: /memory forget topic текст")
            return

        text = self._kg_memory.forget_candidates_text(
            query,
            hops=self._settings.kg_memory_graph_hops,
            limit=self._settings.kg_memory_retrieval_top_k,
        )
        for chunk in split_telegram_text(text):
            await message.reply_text(chunk)

    async def _memory_review(self, message) -> None:
        text = self._kg_memory.review_uncertain_text(
            limit=self._settings.kg_memory_retrieval_top_k
        )
        for chunk in split_telegram_text(text):
            await message.reply_text(chunk)

    async def _memory_confirm(self, message, args: list[str]) -> None:
        parsed = _parse_memory_inspect_args(args)
        if parsed is None:
            await message.reply_text("Используй: /memory confirm relation id")
            return

        kind, item_id = parsed
        result = self._kg_memory.confirm_item(kind, item_id)
        await message.reply_text(result.message)

    async def _memory_maintenance(self, message) -> None:
        text = self._kg_memory.maintenance_report_text()
        for chunk in split_telegram_text(text):
            await message.reply_text(chunk)

    async def _memory_export(self, message, args: list[str]) -> None:
        if not args or args[0].strip().lower() != "graph":
            await message.reply_text("Используй: /memory export graph [json|dot]")
            return

        export_format = args[1].strip().lower() if len(args) > 1 else "json"
        if export_format == "json":
            text = self._kg_memory.export_graph_json()
        elif export_format == "dot":
            text = self._kg_memory.export_graph_dot()
        else:
            await message.reply_text("Формат должен быть json или dot.")
            return

        if len(text) > SAFE_MESSAGE_LIMIT * 3:
            await _send_text_as_document(
                message,
                text,
                filename=f"kaliya-memory-graph.{export_format}",
            )
            return
        for chunk in split_telegram_text(text):
            await message.reply_text(chunk)

    async def _remember(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        message = update.effective_message
        if message is None:
            return

        if len(context.args) < 2:
            await message.reply_text(
                "Используй: /remember important текст или /remember idea текст"
            )
            return

        kind = _normalize_memory_kind(context.args[0])
        if kind is None:
            await message.reply_text("Тип памяти должен быть important/важно или idea/идея.")
            return

        text = " ".join(context.args[1:]).strip()
        await self._save_command_memory(update, kind, text)

    async def _idea(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        text = " ".join(context.args).strip()
        await self._save_command_memory(update, MEMORY_IDEA, text)

    async def _important(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        text = " ".join(context.args).strip()
        await self._save_command_memory(update, MEMORY_IMPORTANT, text)

    async def _message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        chat = update.effective_chat
        if message is None or chat is None or not message.text:
            return

        files_to_send: list[Path] = []
        try:
            if not self._is_authorized(update):
                return

            if not await self._should_answer(update, context):
                return

            prompt = await self._clean_prompt(update, context)
            if not prompt:
                return

            pending_answer = await self._maybe_handle_pending_channel_post(
                chat.id,
                prompt,
                message,
                context,
            )
            if pending_answer is not None:
                self._store.add_message(
                    chat_id=chat.id,
                    user_id=None,
                    role="assistant",
                    content_type="text",
                    text=pending_answer,
                )
                return

            preview_answer = await self._maybe_prepare_site_post_preview(
                chat.id,
                prompt,
                message,
                context,
            )
            if preview_answer is not None:
                self._store.add_message(
                    chat_id=chat.id,
                    user_id=None,
                    role="assistant",
                    content_type="text",
                    text=preview_answer,
                )
                return

            news_answer = await self._maybe_enqueue_autopost_news(prompt, message)
            if news_answer is not None:
                self._store.add_message(
                    chat_id=chat.id,
                    user_id=None,
                    role="assistant",
                    content_type="text",
                    text=news_answer,
                )
                return

            user_id = update.effective_user.id if update.effective_user else None
            history = self._store.recent_chat_turns(
                chat.id,
                limit=self._settings.max_history_messages,
            )
            message_id = self._store.add_message(
                chat_id=chat.id,
                user_id=user_id,
                role="user",
                content_type="text",
                text=prompt,
                telegram_message_id=message.message_id,
            )
            delete_answer = self._maybe_handle_delete_request(chat.id, prompt)
            if delete_answer is not None:
                answer = delete_answer
            else:
                async with _typing_indicator(context.bot, chat.id):
                    if is_image_generation_request(prompt):
                        generated_image = await self._image_generator.generate(prompt)
                        answer = _generated_image_answer(generated_image.path, self._settings)
                        files_to_send = [generated_image.path]
                    else:
                        link_context = await self._link_context(prompt)
                        video_analyses = await self._analyze_video_links(prompt)
                        media_context = "\n\n".join(
                            format_media_analysis(item) for item in video_analyses
                        )
                        image_paths = [
                            image_path
                            for item in video_analyses
                            for image_path in item.image_paths
                        ]
                        combined_context = "\n\n".join(
                            part for part in (link_context, media_context) if part
                        )
                        user_prompt = _prompt_with_context(prompt, combined_context)
                        if video_analyses:
                            user_prompt = _prompt_with_video_share_mode(
                                user_prompt,
                                explicit_analysis=is_explicit_video_analysis_request(prompt),
                            )

                        direct_result = await self._maybe_apply_direct_workspace(
                            user_prompt,
                            chat_id=chat.id,
                            history=history,
                        )
                        if direct_result:
                            answer = direct_result.answer
                            files_to_send = direct_result.files
                            await self._maybe_observe_kg_memory(
                                user_text=prompt,
                                assistant_answer=answer,
                                analysis=combined_context,
                                chat_id=chat.id,
                                user_id=user_id,
                                source_message_id=message_id,
                            )
                        else:
                            answer = await self._ai.reply(
                                chat.id,
                                user_prompt,
                                memory_context=self._memory_context(prompt),
                                image_paths=image_paths,
                                history=history,
                            )
                            memory_id = await self._maybe_save_ai_memory(
                                user_text=prompt,
                                assistant_answer=answer,
                                analysis=combined_context,
                                chat_id=chat.id,
                                user_id=user_id,
                                source_message_id=message_id,
                                local_path=_first_downloaded_path(video_analyses),
                            )
                            await self._maybe_observe_kg_memory(
                                user_text=prompt,
                                assistant_answer=answer,
                                analysis=combined_context,
                                chat_id=chat.id,
                                user_id=user_id,
                                source_message_id=message_id,
                            )
                            if memory_id is not None:
                                answer = f"{answer}\n\nСохранил в память #{memory_id}."
        except ImageGenerationError as exc:
            LOGGER.exception("Image generation failed")
            answer = str(exc)
        except OPENAI_USER_ERROR_TYPES as exc:
            LOGGER.exception("OpenAI request failed")
            answer = f"OpenAI API error: {exc}"
        except RuntimeError as exc:
            LOGGER.exception("AI backend failed")
            answer = f"AI backend error: {exc}"
        except Exception:
            LOGGER.exception("Unexpected bot error")
            answer = "Ошибка внутри бота. Посмотри лог процесса."

        stored_answer = await self._send_answer(message, answer, files=files_to_send)
        self._store.add_message(
            chat_id=chat.id,
            user_id=None,
            role="assistant",
            content_type="text",
            text=stored_answer,
        )

    async def _media(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        chat = update.effective_chat
        if message is None or chat is None:
            return

        files_to_send: list[Path] = []
        try:
            if not self._is_authorized(update):
                return
            if not await self._should_answer(update, context):
                return

            async with _typing_indicator(context.bot, chat.id):
                user_id = update.effective_user.id if update.effective_user else None
                history = self._store.recent_chat_turns(
                    chat.id,
                    limit=self._settings.max_history_messages,
                )
                media = await self._save_media_file(update, context)
                caption = (message.caption or "").strip()

                stored_message_id = self._store.add_message(
                    chat_id=chat.id,
                    user_id=user_id,
                    role="user",
                    content_type=media["content_type"],
                    text=caption,
                    telegram_message_id=message.message_id,
                    file_id=media["file_id"],
                    file_unique_id=media["file_unique_id"],
                    local_path=media["local_path"],
                )

                if caption and is_image_generation_request(caption):
                    image_inputs = _image_reference_paths(media)
                    if media["content_type"] == "photo" and not image_inputs:
                        raise ImageGenerationError(
                            "Не смогла скачать исходное фото для генерации. "
                            "Попробуй отправить фото ещё раз."
                        )
                    generated_image = await self._image_generator.generate(
                        caption,
                        input_images=image_inputs,
                    )
                    answer = _generated_image_answer(generated_image.path, self._settings)
                    files_to_send = [generated_image.path]
                else:
                    media_analysis = await self._analyze_saved_media(media)
                    analysis_context = format_media_analysis(media_analysis)
                    explicit_analysis = is_explicit_video_analysis_request(caption)
                    prompt = _media_prompt(
                        media["content_type"],
                        caption,
                        media["local_path"],
                        media["file_name"],
                        analysis_context,
                        casual_video=_is_video_media_analysis(media_analysis)
                        and not explicit_analysis,
                    )

                    image_paths = list(media_analysis.image_paths)
                    if media["content_type"] == "photo" and media["local_path"]:
                        image_paths.append(Path(media["local_path"]))
                    direct_result = await self._maybe_apply_direct_workspace(
                        prompt,
                        chat_id=chat.id,
                        history=history,
                        input_files=_existing_paths([media["local_path"]]),
                    )
                    if direct_result:
                        answer = direct_result.answer
                        files_to_send = direct_result.files
                        await self._maybe_observe_kg_memory(
                            user_text=prompt,
                            assistant_answer=answer,
                            analysis=analysis_context,
                            chat_id=chat.id,
                            user_id=user_id,
                            source_message_id=stored_message_id,
                        )
                    else:
                        answer = await self._ai.reply(
                            chat.id,
                            prompt,
                            memory_context=self._memory_context(prompt),
                            image_paths=image_paths,
                            history=history,
                        )
                        memory_id = await self._maybe_save_ai_memory(
                            user_text=prompt,
                            assistant_answer=answer,
                            analysis=analysis_context,
                            chat_id=chat.id,
                            user_id=user_id,
                            source_message_id=stored_message_id,
                            local_path=media["local_path"]
                            or _path_to_str(media_analysis.downloaded_path),
                        )
                        await self._maybe_observe_kg_memory(
                            user_text=prompt,
                            assistant_answer=answer,
                            analysis=analysis_context,
                            chat_id=chat.id,
                            user_id=user_id,
                            source_message_id=stored_message_id,
                        )
                        if memory_id is not None:
                            answer = f"{answer}\n\nСохранил в память #{memory_id}."
        except ImageGenerationError as exc:
            LOGGER.exception("Image generation from media failed")
            answer = str(exc)
        except RuntimeError as exc:
            LOGGER.exception("Media handling failed")
            answer = f"Ошибка обработки вложения: {exc}"
        except Exception:
            LOGGER.exception("Unexpected media bot error")
            answer = "Ошибка внутри бота при обработке вложения. Посмотри лог процесса."

        stored_answer = await self._send_answer(message, answer, files=files_to_send)
        self._store.add_message(
            chat_id=chat.id,
            user_id=None,
            role="assistant",
            content_type="text",
            text=stored_answer,
        )

    async def _should_answer(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> bool:
        chat = update.effective_chat
        message = update.effective_message
        if chat is None or message is None:
            return False
        if chat.type == Chat.PRIVATE:
            return True
        if self._settings.reply_to_groups:
            return True
        if chat.type not in {Chat.GROUP, Chat.SUPERGROUP}:
            return False

        bot_id, username = await self._get_bot_identity(context)
        if bot_id is None:
            return False

        username = (username or "").lower()
        text = (message.text or "").lower()
        mentioned = bool(username and f"@{username}" in text)
        replied_to_bot = bool(
            message.reply_to_message
            and message.reply_to_message.from_user
            and message.reply_to_message.from_user.id == bot_id
        )
        return mentioned or replied_to_bot

    async def _send_answer(
        self,
        message,
        answer: str,
        *,
        files: Iterable[Path] | None = None,
    ) -> str:
        text = answer
        for chunk in telegram_html_chunks(text):
            await message.reply_text(chunk, parse_mode=ParseMode.HTML)
        sent_files, skipped_files = await _send_output_files(message, files or [])
        if skipped_files:
            await message.reply_text("Не отправила файлы:\n" + "\n".join(skipped_files))

        notes: list[str] = []
        if sent_files:
            notes.append("[files: " + ", ".join(path.name for path in sent_files) + "]")
        return "\n\n".join(part for part in (text, *notes) if part)

    def _is_authorized(self, update: Update) -> bool:
        if self._settings.allow_all_users:
            return True

        user = update.effective_user
        if user and user.id in self._settings.allowed_user_ids:
            return True

        user_id = user.id if user else None
        LOGGER.warning("Ignoring Telegram update from non-whitelisted user_id=%s", user_id)
        return False

    async def _clean_prompt(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> str:
        message = update.effective_message
        if message is None or not message.text:
            return ""

        text = message.text.strip()
        chat = update.effective_chat
        if chat and chat.type == Chat.PRIVATE:
            return text
        if "@" not in text:
            return text

        _, username = await self._get_bot_identity(context)
        if username:
            text = text.replace(f"@{username}", "").strip()
        return text

    async def _save_command_memory(self, update: Update, kind: str, text: str) -> None:
        message = update.effective_message
        chat = update.effective_chat
        if message is None or chat is None:
            return
        if not text:
            await message.reply_text("Текст пустой. Добавь, что сохранить.")
            return

        user_id = update.effective_user.id if update.effective_user else None
        stored_message_id = self._store.add_message(
            chat_id=chat.id,
            user_id=user_id,
            role="user",
            content_type="command",
            text=text,
            telegram_message_id=message.message_id,
        )
        memory_id = self._add_memory(
            kind=kind,
            title=memory_title_from_text(text, fallback="Memory"),
            body=text,
            chat_id=chat.id,
            user_id=user_id,
            source_message_id=stored_message_id,
            url=(extract_urls(text) or [None])[0],
        )
        label = "важное" if kind == MEMORY_IMPORTANT else "идею"
        await message.reply_text(f"Сохранил {label} #{memory_id}.")

    async def _maybe_handle_pending_channel_post(
        self,
        chat_id: int,
        prompt: str,
        message,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> str | None:
        pending = self._pending_channel_posts.get(chat_id)
        if pending is None:
            if _is_post_publish_confirmation(prompt) or _is_post_cancel(prompt):
                answer = (
                    "Не вижу активного предпросмотра. Сначала отправь ссылку на мини-сайт, "
                    "я соберу пост с фото, потом напиши: отправляй."
                )
                await message.reply_text(answer)
                return answer
            return None

        if _is_post_cancel(prompt):
            self._clear_pending_channel_post(chat_id)
            self._remove_pending_source_item(pending)
            if pending.deadline_at:
                append_autopost_history(
                    self._autopost_history_path,
                    {
                        "status": "cancelled",
                        "cancelled_at": utc_now_iso(),
                        "kind": pending.autopost_kind,
                        "holiday_key": pending.holiday_key,
                        "item": _pending_history_item(pending),
                    },
                )
            answer = "Ок, не публикую. Предпросмотр сброшен."
            await message.reply_text(answer)
            return answer

        if _looks_like_pending_caption_edit(prompt):
            try:
                async with _typing_indicator(context.bot, chat_id):
                    caption = await self._ai.generate(
                        _build_pending_caption_edit_prompt(pending, prompt),
                        memory_context=self._memory_context(prompt),
                    )
                updated = PendingChannelPost(
                    screenshot_path=pending.screenshot_path,
                    caption=_clean_generated_post_caption(caption),
                    url=pending.url,
                    deadline_at=self._pending_deadline_at() if pending.deadline_at else None,
                    source_item=pending.source_item,
                    autopost_kind=pending.autopost_kind,
                    holiday_key=pending.holiday_key,
                )
                self._set_pending_channel_post(chat_id, updated)
                if updated.screenshot_path:
                    await _send_preview_site_post(message, updated.screenshot_path, updated.caption)
                else:
                    await message.reply_text("Обновила текст предпросмотра:")
                    for chunk in telegram_html_chunks(updated.caption):
                        await message.reply_text(chunk, parse_mode=ParseMode.HTML)
            except RuntimeError as exc:
                LOGGER.exception("Pending channel caption edit failed")
                answer = f"Не смогла обновить текст предпросмотра: {exc}"
                await message.reply_text(answer)
                return answer
            answer = (
                "Готово, обновила caption. Если всё ок, напиши: отправляй\n"
                "Если не надо публиковать, напиши: отмена"
            )
            if updated.deadline_at:
                answer += "\nЕсли не ответишь, опубликую автоматически через 10 минут."
            await message.reply_text(answer)
            return answer

        if not _is_post_publish_confirmation(prompt):
            return None

        if not self._settings.telegram_channel_id:
            answer = "TELEGRAM_CHANNEL_ID не настроен в .env."
            await message.reply_text(answer)
            return answer

        async with _typing_indicator(context.bot, chat_id):
            result = await self._publish_pending_channel_post(
                context.bot,
                chat_id=chat_id,
                pending=pending,
                reason="approved",
            )
        answer = result.message
        await message.reply_text(answer)
        return answer

    async def _maybe_prepare_site_post_preview(
        self,
        chat_id: int,
        prompt: str,
        message,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> str | None:
        if not _looks_like_site_post_preview_request(prompt):
            return None
        if not self._settings.telegram_channel_id:
            answer = "TELEGRAM_CHANNEL_ID не настроен в .env."
            await message.reply_text(answer)
            return answer

        url = extract_urls(prompt)[0]
        try:
            async with _typing_indicator(context.bot, chat_id):
                link_context = await self._link_context(prompt)
                caption = await self._ai.generate(
                    _build_site_post_caption_prompt(prompt, link_context),
                    memory_context=self._memory_context(prompt),
                )
                caption = _clean_generated_post_caption(caption)
                screenshot = await capture_site_screenshot(url, self._settings)
                self._set_pending_channel_post(
                    chat_id,
                    PendingChannelPost(
                        screenshot_path=screenshot.path,
                        caption=caption,
                    ),
                )
                await _send_preview_site_post(message, screenshot.path, caption)
        except SiteScreenshotError as exc:
            LOGGER.exception("Site post preview screenshot failed")
            answer = str(exc)
            await message.reply_text(answer)
            return answer
        except RuntimeError as exc:
            LOGGER.exception("Site post preview failed")
            answer = f"Не смогла собрать предпросмотр: {exc}"
            await message.reply_text(answer)
            return answer

        answer = (
            "Собрала предпросмотр поста с фото. Если всё ок, напиши: отправляй\n"
            "Если не надо публиковать, напиши: отмена"
        )
        await message.reply_text(answer)
        return answer

    def _set_pending_channel_post(self, chat_id: int, post: PendingChannelPost) -> None:
        self._pending_channel_posts[chat_id] = post
        _save_pending_channel_posts(
            self._pending_channel_posts_path,
            self._pending_channel_posts,
        )

    def _clear_pending_channel_post(self, chat_id: int) -> None:
        self._pending_channel_posts.pop(chat_id, None)
        _save_pending_channel_posts(
            self._pending_channel_posts_path,
            self._pending_channel_posts,
        )

    def _autopost_review_chat_id(self) -> int | None:
        if self._settings.autopost_review_chat_id is not None:
            return self._settings.autopost_review_chat_id
        if self._settings.allowed_user_ids:
            return min(self._settings.allowed_user_ids)
        return None

    def _has_pending_autopost(self) -> bool:
        return any(post.deadline_at for post in self._pending_channel_posts.values())

    def _pending_deadline_at(self) -> str:
        deadline = datetime.now(UTC) + timedelta(
            seconds=self._settings.autopost_approval_timeout_seconds
        )
        return deadline.isoformat()

    def _refresh_pending_deadline(self, pending: PendingChannelPost) -> PendingChannelPost:
        if not pending.deadline_at:
            return pending
        return PendingChannelPost(
            screenshot_path=pending.screenshot_path,
            caption=pending.caption,
            url=pending.url,
            deadline_at=self._pending_deadline_at(),
            source_item=pending.source_item,
            autopost_kind=pending.autopost_kind,
            holiday_key=pending.holiday_key,
        )

    async def _send_pending_post_preview_to_chat(
        self,
        bot,
        *,
        chat_id: int,
        pending: PendingChannelPost,
    ) -> None:
        if pending.screenshot_path:
            await _telegram_media_call(
                lambda: _send_chat_preview_photo(
                    bot,
                    chat_id,
                    pending.screenshot_path,
                    pending.caption,
                ),
                "отправка автопост-предпросмотра",
                attempts=2,
            )
            return
        for chunk in telegram_html_chunks(pending.caption):
            await bot.send_message(chat_id=chat_id, text=chunk, parse_mode=ParseMode.HTML)

    async def _publish_pending_channel_post(
        self,
        bot,
        *,
        chat_id: int,
        pending: PendingChannelPost,
        reason: str,
    ) -> AutopostRunResult:
        if not self._settings.telegram_channel_id:
            return AutopostRunResult(
                posted=False,
                message="TELEGRAM_CHANNEL_ID не настроен в .env.",
            )

        attempt_at = utc_now_iso()
        try:
            if pending.screenshot_path:
                sent = await _send_channel_site_post(
                    bot,
                    self._settings.telegram_channel_id,
                    pending.screenshot_path,
                    pending.caption,
                )
            else:
                sent = await _send_channel_text_post(
                    bot,
                    self._settings.telegram_channel_id,
                    pending.caption,
                )
        except Exception as exc:
            error = str(exc)[:1000] or exc.__class__.__name__
            self._record_autopost_failure(pending, attempt_at=attempt_at, error=error)
            LOGGER.exception("Pending channel autopost failed")
            return AutopostRunResult(
                posted=False,
                message=f"Не смогла опубликовать автопост: {error}",
            )

        posted_at = utc_now_iso()
        post_url = _channel_post_url(sent.chat, sent.message_id)
        self._clear_pending_channel_post(chat_id)
        self._remove_pending_source_item(pending)
        self._record_autopost_success(
            pending,
            attempt_at=attempt_at,
            posted_at=posted_at,
            message_id=sent.message_id,
            post_url=post_url,
            reason=reason,
        )

        if post_url:
            return AutopostRunResult(
                posted=True,
                message=f"Опубликовала пост: {post_url}",
                post_url=post_url,
            )
        return AutopostRunResult(
            posted=True,
            message=f"Опубликовала пост. message_id={sent.message_id}",
        )

    def _remove_pending_source_item(self, pending: PendingChannelPost) -> None:
        item = _pending_source_item_to_queue_item(pending.source_item)
        if item is None:
            return
        remove_autopost_queue_item(self._autopost_queue_path, item)

    def _record_autopost_failure(
        self,
        pending: PendingChannelPost,
        *,
        attempt_at: str,
        error: str,
    ) -> None:
        state = load_autopost_state(self._autopost_state_path)
        state.update(
            {
                "last_attempt_at": attempt_at,
                "last_error_at": utc_now_iso(),
                "last_error": error,
                "last_item": _pending_history_item(pending),
            }
        )
        save_autopost_state(self._autopost_state_path, state)
        append_autopost_history(
            self._autopost_history_path,
            {
                "status": "failed",
                "attempted_at": attempt_at,
                "error": error,
                "item": _pending_history_item(pending),
            },
        )

    def _record_autopost_success(
        self,
        pending: PendingChannelPost,
        *,
        attempt_at: str,
        posted_at: str,
        message_id: int,
        post_url: str | None,
        reason: str,
    ) -> None:
        state = load_autopost_state(self._autopost_state_path)
        if pending.holiday_key:
            self._mark_holiday_key_posted(state, pending.holiday_key)
        state.update(
            {
                "last_attempt_at": attempt_at,
                "last_post_at": posted_at,
                "last_message_id": message_id,
                "last_post_url": post_url,
                "last_error": "",
                "last_item": _pending_history_item(pending),
                "last_autopost_kind": pending.autopost_kind,
            }
        )
        save_autopost_state(self._autopost_state_path, state)
        append_autopost_history(
            self._autopost_history_path,
            {
                "status": "posted",
                "reason": reason,
                "attempted_at": attempt_at,
                "posted_at": posted_at,
                "message_id": message_id,
                "post_url": post_url,
                "kind": pending.autopost_kind,
                "holiday_key": pending.holiday_key,
                "item": _pending_history_item(pending),
            },
        )

    def _mark_holiday_key_posted(self, state: dict, holiday_key: str) -> None:
        date_key = self._autopost_local_date_key()
        posted = state.get("posted_holiday_keys_by_date")
        if not isinstance(posted, dict):
            posted = {}
        raw_keys = posted.get(date_key, [])
        keys = (
            [key for key in raw_keys if isinstance(key, str)]
            if isinstance(raw_keys, list)
            else []
        )
        if holiday_key not in keys:
            keys.append(holiday_key)
        posted[date_key] = keys[-50:]
        state["posted_holiday_keys_by_date"] = posted

    def _autopost_local_date_key(self) -> str:
        try:
            tz = ZoneInfo(self._settings.autopost_timezone)
        except ZoneInfoNotFoundError:
            tz = ZoneInfo("UTC")
        return datetime.now(tz).date().isoformat()

    async def _autopost_loop(self, application: Application) -> None:
        if self._settings.autopost_initial_delay_seconds > 0:
            await asyncio.sleep(self._settings.autopost_initial_delay_seconds)

        while True:
            try:
                if await self._publish_expired_pending_autoposts(application.bot):
                    continue

                state = load_autopost_state(self._autopost_state_path)
                delay_seconds = seconds_until_next_autopost(
                    state,
                    interval_seconds=self._settings.autopost_interval_seconds,
                )
                if delay_seconds > 0:
                    await asyncio.sleep(min(delay_seconds, AUTOPOST_EMPTY_SLEEP_SECONDS))
                    continue

                result = await self._run_autopost_once(application.bot)
                if not result.posted:
                    await asyncio.sleep(AUTOPOST_EMPTY_SLEEP_SECONDS)
            except asyncio.CancelledError:
                raise
            except Exception:
                LOGGER.exception("Autopost loop failed")
                await asyncio.sleep(AUTOPOST_EMPTY_SLEEP_SECONDS)

    async def _publish_expired_pending_autoposts(self, bot) -> bool:
        now = datetime.now(UTC)
        for chat_id, pending in list(self._pending_channel_posts.items()):
            deadline = parse_datetime(pending.deadline_at)
            if deadline is None or deadline > now:
                continue
            result = await self._publish_pending_channel_post(
                bot,
                chat_id=chat_id,
                pending=pending,
                reason="timeout",
            )
            with suppress(Exception):
                await bot.send_message(chat_id=chat_id, text=result.message)
            return result.posted
        return False

    async def _run_autopost_once(self, bot) -> AutopostRunResult:
        if not self._settings.telegram_channel_id:
            return AutopostRunResult(
                posted=False,
                message="TELEGRAM_CHANNEL_ID не настроен в .env.",
            )
        if self._has_pending_autopost():
            return AutopostRunResult(
                posted=False,
                message="Уже есть активный предпросмотр автопоста.",
            )

        review_chat_id = self._autopost_review_chat_id()
        if review_chat_id is None:
            return AutopostRunResult(
                posted=False,
                message="KALIYA_AUTOPOST_REVIEW_CHAT_ID или KALIYA_ALLOWED_USER_IDS не настроен.",
            )

        attempt_at = utc_now_iso()
        queue = load_autopost_queue(self._autopost_queue_path)
        try:
            if queue:
                prepared = await self._prepare_queued_autopost(queue[0])
            else:
                prepared = await self._prepare_generated_autopost()
        except Exception as exc:
            error = str(exc)[:1000] or exc.__class__.__name__
            state = load_autopost_state(self._autopost_state_path)
            state.update(
                {
                    "last_attempt_at": attempt_at,
                    "last_error_at": utc_now_iso(),
                    "last_error": error,
                }
            )
            save_autopost_state(self._autopost_state_path, state)
            append_autopost_history(
                self._autopost_history_path,
                {
                    "status": "failed",
                    "attempted_at": attempt_at,
                    "error": error,
                },
            )
            LOGGER.exception("Autopost failed")
            return AutopostRunResult(
                posted=False,
                message=f"Не смогла опубликовать автопост: {error}",
            )

        if prepared is None:
            return AutopostRunResult(posted=False, message="Нет подходящего автопоста.")

        pending = PendingChannelPost(
            screenshot_path=prepared.screenshot_path,
            caption=prepared.caption,
            url=prepared.url,
            deadline_at=self._pending_deadline_at(),
            source_item=prepared.source_item.to_payload() if prepared.source_item else None,
            autopost_kind=prepared.kind,
            holiday_key=prepared.holiday_key,
        )
        self._set_pending_channel_post(review_chat_id, pending)
        await self._send_pending_post_preview_to_chat(bot, chat_id=review_chat_id, pending=pending)
        await bot.send_message(
            chat_id=review_chat_id,
            text=(
                "Это предпросмотр автопоста. Ответь правкой, отменой или подтверждением. "
                "Если не ответишь, опубликую автоматически через 10 минут."
            ),
        )
        state = load_autopost_state(self._autopost_state_path)
        state.update(
            {
                "last_attempt_at": attempt_at,
                "last_error": "",
                "pending_preview_at": utc_now_iso(),
                "pending_deadline_at": pending.deadline_at,
                "pending_item": _pending_history_item(pending),
            }
        )
        save_autopost_state(self._autopost_state_path, state)
        append_autopost_history(
            self._autopost_history_path,
            {
                "status": "preview",
                "attempted_at": attempt_at,
                "deadline_at": pending.deadline_at,
                "kind": pending.autopost_kind,
                "holiday_key": pending.holiday_key,
                "item": _pending_history_item(pending),
            },
        )
        return AutopostRunResult(
            posted=False,
            message=(
                "Отправила предпросмотр автопоста. Если не будет ответа, "
                "опубликую автоматически через 10 минут."
            ),
        )

    async def _prepare_queued_autopost(self, item: AutopostQueueItem) -> PreparedAutopostPost:
        caption = await self._autopost_caption_for_item(item)
        screenshot_path = None
        if item.url:
            screenshot = await capture_site_screenshot(item.url, self._settings)
            screenshot_path = screenshot.path
        return PreparedAutopostPost(
            caption=caption,
            screenshot_path=screenshot_path,
            url=item.url,
            source_item=item,
            kind=item.kind or "manual",
            holiday_key=item.holiday_key,
        )

    async def _prepare_generated_autopost(self) -> PreparedAutopostPost:
        state = load_autopost_state(self._autopost_state_path)
        plan = await self._select_holiday_autopost_plan(state)
        if plan is None:
            plan = await self._build_evergreen_autopost_plan()

        job = await self._gifrs_api.create_publish_site(prompt=plan.site_prompt, locale="ru")
        if not job.public_url:
            raise RuntimeError("GifRS API не вернул public_url для мини-сайта.")
        caption = await self._caption_for_generated_site(plan, job)
        screenshot = await capture_site_screenshot(job.public_url, self._settings)
        return PreparedAutopostPost(
            caption=caption,
            screenshot_path=screenshot.path,
            url=job.public_url,
            kind=plan.kind,
            holiday_key=plan.holiday_key,
        )

    async def _caption_for_generated_site(
        self,
        plan: GeneratedAutopostPlan,
        job: GifrsAdvancedAiJob,
    ) -> str:
        prompt = _build_generated_site_caption_prompt(plan, job.public_url or "")
        generated = await self._ai.generate(
            prompt,
            memory_context=self._memory_context(plan.title),
        )
        caption = _clean_generated_post_caption(generated)
        if job.public_url and job.public_url not in caption:
            caption = f"{caption}\n\n{job.public_url}"
        return caption

    async def _select_holiday_autopost_plan(
        self,
        state: dict,
    ) -> GeneratedAutopostPlan | None:
        date_key = self._autopost_local_date_key()
        posted = state.get("posted_holiday_keys_by_date")
        used_keys: list[str] = []
        if isinstance(posted, dict) and isinstance(posted.get(date_key), list):
            used_keys = [key for key in posted[date_key] if isinstance(key, str)]
        raw = await self._ai.generate(
            _build_holiday_autopost_plan_prompt(
                date_key=date_key,
                timezone_name=self._settings.autopost_timezone,
                used_holiday_keys=used_keys,
            ),
            memory_context=self._memory_context("GifRS holiday autopost"),
        )
        plan = _parse_generated_autopost_plan(raw, expected_kind="holiday")
        if plan is None or not plan.holiday_key or plan.holiday_key in used_keys:
            return None
        return plan

    async def _build_evergreen_autopost_plan(self) -> GeneratedAutopostPlan:
        raw = await self._ai.generate(
            _build_evergreen_autopost_plan_prompt(),
            memory_context=self._memory_context("GifRS evergreen autopost"),
        )
        plan = _parse_generated_autopost_plan(raw, expected_kind="evergreen")
        if plan is not None:
            return plan
        return GeneratedAutopostPlan(
            kind="evergreen",
            title="GifRS surprise greeting",
            site_prompt=(
                "Сделай яркий мини-сайт GifRS с универсальным поздравлением-сюрпризом: "
                "hero, короткое теплое сообщение без слова теплый, wishes, конфетти и CTA "
                "создать свой подарок на GifRS."
            ),
            caption_prompt=(
                "Сделай Telegram caption для универсального мини-сайта GifRS-поздравления. "
                "Добавь ссылку на сайт и мягкий CTA создать свой подарок."
            ),
        )

    async def _autopost_caption_for_item(self, item: AutopostQueueItem) -> str:
        if item.caption.strip():
            return item.caption.strip()

        prompt = item.prompt.strip()
        if item.url:
            owner_prompt = prompt or f"Сделай пост для Telegram-канала GifRS про {item.url}"
            link_context = await self._link_context(item.url)
            generated = await self._ai.generate(
                _build_site_post_caption_prompt(owner_prompt, link_context),
                memory_context=self._memory_context(owner_prompt),
            )
            return _clean_generated_post_caption(generated)

        if prompt:
            generated = await self._ai.generate(
                prompt,
                memory_context=self._memory_context(prompt),
            )
            return _clean_generated_post_caption(generated)

        raise RuntimeError("В элементе автопоста нет текста, prompt или ссылки.")

    def _autopost_status_text(self) -> str:
        queue = load_autopost_queue(self._autopost_queue_path)
        state = load_autopost_state(self._autopost_state_path)
        delay_seconds = seconds_until_next_autopost(
            state,
            interval_seconds=self._settings.autopost_interval_seconds,
        )

        lines = [
            "Автопостинг:",
            f"- включен: {'да' if self._settings.autopost_enabled else 'нет'}",
            f"- канал: {self._settings.telegram_channel_id or 'не настроен'}",
            f"- интервал: {_format_duration(self._settings.autopost_interval_seconds)}",
            f"- очередь: {len(queue)}",
        ]
        if self._settings.autopost_enabled:
            lines.append(f"- следующий запуск: через {_format_duration(delay_seconds)}")
        pending = [
            post
            for post in self._pending_channel_posts.values()
            if post.deadline_at
        ]
        if pending:
            lines.append(f"- pending preview: {len(pending)}")
            if pending[0].deadline_at:
                lines.append(f"- auto-post deadline: {pending[0].deadline_at}")
        if state.get("last_post_at"):
            lines.append(f"- последний пост: {state['last_post_at']}")
        if state.get("last_post_url"):
            lines.append(f"- ссылка: {state['last_post_url']}")
        if state.get("last_error"):
            lines.append(f"- последняя ошибка: {state['last_error']}")
        return "\n".join(lines)

    async def _maybe_save_ai_memory(
        self,
        *,
        user_text: str,
        assistant_answer: str,
        analysis: str,
        chat_id: int,
        user_id: int | None,
        source_message_id: int,
        local_path: str | None = None,
    ) -> int | None:
        decision = explicit_memory_decision(user_text)
        if decision is None and not _looks_like_memory_candidate(user_text, analysis):
            return None
        if decision is None:
            raw_decision = await self._ai.generate(
                build_memory_decision_prompt(
                    user_text=user_text,
                    assistant_answer=assistant_answer,
                    analysis=analysis,
                ),
                memory_context=self._memory_context(user_text),
            )
            decision = parse_memory_decision(raw_decision)
        if not decision.save:
            return None

        return self._add_memory(
            kind=decision.kind,
            title=decision.title or memory_title_from_text(user_text, fallback="Memory"),
            body=decision.body,
            chat_id=chat_id,
            user_id=user_id,
            source_message_id=source_message_id,
            url=(extract_urls(user_text) or [None])[0],
            local_path=local_path,
        )

    def _memory_context(self, query: str = "") -> str:
        legacy_context = self._legacy_memory_context()
        if not self._settings.kg_memory_enabled or not query.strip():
            return legacy_context

        try:
            kg_context = self._kg_memory.context_for_query(
                query,
                embedding_backend=self._get_kg_embedding_backend(),
                top_k=self._settings.kg_memory_retrieval_top_k,
                graph_hops=self._settings.kg_memory_graph_hops,
                max_chars=self._settings.kg_memory_max_context_chars,
            )
        except Exception:
            LOGGER.exception("KG memory retrieval failed; falling back to legacy memory")
            return legacy_context

        if not kg_context:
            return legacy_context
        if not legacy_context:
            return kg_context
        return f"{kg_context}\n\nPermanent Markdown/SQLite memory:\n{legacy_context}"

    def _legacy_memory_context(self) -> str:
        markdown_context = self._markdown_memory.context()
        if markdown_context:
            return markdown_context
        return self._store.memory_context(limit_per_kind=self._settings.memory_context_limit)

    async def _maybe_observe_kg_memory(
        self,
        *,
        user_text: str,
        assistant_answer: str,
        analysis: str,
        chat_id: int,
        user_id: int | None,
        source_message_id: int,
    ) -> None:
        if not (
            self._settings.kg_memory_enabled and self._settings.kg_auto_save_enabled
        ):
            return
        extra_extraction: MemoryExtraction | None = None
        if not contains_secret_like_text(user_text, assistant_answer, analysis):
            try:
                extra_extraction = await self._maybe_extract_llm_memory(
                    user_text=user_text,
                    assistant_answer=assistant_answer,
                    analysis=analysis,
                )
            except Exception:
                LOGGER.exception(
                    "KG LLM memory extraction failed; using rule-based extraction only"
                )

        try:
            self._kg_memory.observe_text(
                user_text,
                source_type="telegram_message",
                source_key=f"telegram_message:{source_message_id}",
                chat_id=chat_id,
                user_id=user_id,
                assistant_answer=assistant_answer,
                analysis=analysis,
                extra_extraction=extra_extraction,
            )
            embedding_backend = self._get_kg_embedding_backend()
            if embedding_backend is not None:
                self._kg_memory.embed_missing(
                    embedding_backend,
                    embedding_batch_size=self._settings.kg_embedding_batch_size,
                )
        except Exception:
            LOGGER.exception("KG memory autosave failed")

    async def _maybe_extract_llm_memory(
        self,
        *,
        user_text: str,
        assistant_answer: str,
        analysis: str,
    ) -> MemoryExtraction | None:
        if not self._settings.kg_llm_extraction_enabled:
            return None
        prompt = build_llm_memory_extraction_prompt(
            user_text,
            assistant_answer=assistant_answer,
            analysis=analysis,
            max_chars=self._settings.kg_llm_extraction_max_chars,
        )
        raw = await self._ai.generate(prompt)
        return parse_llm_memory_extraction(
            raw,
            min_confidence=self._settings.kg_llm_extraction_min_confidence,
            uncertain_confidence=self._settings.kg_llm_extraction_uncertain_confidence,
        )

    def _get_kg_embedding_backend(self, *, force: bool = False) -> EmbeddingBackend | None:
        if not (self._settings.kg_embeddings_enabled or force):
            return None
        if self._kg_embedding_backend_cache is None:
            self._kg_embedding_backend_cache = SentenceTransformersEmbeddingBackend(
                model=self._settings.kg_embedding_model,
                cache_dir=self._settings.kg_model_cache_dir,
                device=self._settings.kg_embedding_device,
                auto_download=self._settings.kg_embedding_auto_download,
            )
        return self._kg_embedding_backend_cache

    def _sync_sqlite_memories_to_markdown(self) -> None:
        if not self._settings.markdown_memory_enabled:
            return

        for entry in reversed(self._store.list_memories(limit=1_000)):
            self._markdown_memory.append_entry(
                kind=entry.kind,
                memory_id=entry.id,
                title=entry.title,
                body=entry.body,
                url=entry.url,
                local_path=entry.local_path,
                created_at=entry.created_at,
                skip_existing=True,
            )

    def _add_memory(
        self,
        *,
        kind: str,
        title: str,
        body: str,
        chat_id: int,
        user_id: int | None,
        source_message_id: int | None = None,
        url: str | None = None,
        local_path: str | None = None,
    ) -> int:
        memory_id = self._store.add_memory(
            kind=kind,
            title=title,
            body=body,
            chat_id=chat_id,
            user_id=user_id,
            source_message_id=source_message_id,
            url=url,
            local_path=local_path,
        )
        self._markdown_memory.append_entry(
            kind=kind,
            memory_id=memory_id,
            title=title,
            body=body,
            url=url,
            local_path=local_path,
        )
        return memory_id

    def _maybe_handle_delete_request(self, chat_id: int, prompt: str) -> str | None:
        pending = self._delete_manager.get(chat_id)
        if pending is not None:
            if is_delete_confirmation(prompt):
                result = self._delete_manager.confirm(chat_id)
                return format_delete_result(result, self._settings.workspace_root)
            self._delete_manager.cancel(chat_id)

        if not is_delete_request(prompt):
            return None

        plan = build_delete_plan(prompt, self._settings.workspace_root)
        if plan.targets:
            self._delete_manager.create(chat_id, plan.targets)
        return format_delete_plan(
            plan,
            self._settings.workspace_root,
            ttl_seconds=self._settings.delete_confirmation_ttl_seconds,
        )

    async def _maybe_enqueue_autopost_news(self, prompt: str, message) -> str | None:
        if not _looks_like_autopost_news_request(prompt):
            return None
        item = AutopostQueueItem(caption=prompt.strip(), kind="news")
        position = append_autopost_queue_item(self._autopost_queue_path, item)
        answer = (
            "Добавила новость GifRS в очередь автопостинга. "
            f"Позиция: {position}. Новости идут раньше мини-сайтов."
        )
        await message.reply_text(answer)
        return answer

    async def _maybe_apply_direct_workspace(
        self,
        prompt: str,
        *,
        chat_id: int,
        history: list,
        input_files: Iterable[Path] = (),
    ) -> DirectWorkspaceResult | None:
        if not self._settings.workspace_edit_enabled:
            return None
        if not is_direct_workspace_request(prompt):
            return None

        workspace_root = self._settings.workspace_root.resolve()
        with tempfile.TemporaryDirectory(prefix="kaliya-workspace-") as temp_dir:
            mirror_root = Path(temp_dir) / workspace_root.name
            before = prepare_workspace_mirror(
                workspace_root,
                mirror_root,
                max_file_bytes=self._settings.workspace_edit_max_file_bytes,
            )
            mirrored_inputs = _copy_workspace_input_files(input_files, mirror_root)
            direct_prompt = _prompt_with_workspace_inputs(
                prompt,
                mirrored_inputs,
                generated_dir=_workspace_generated_dir_hint(self._settings),
            )
            answer = await self._ai.direct_workspace_reply(
                chat_id,
                direct_prompt,
                workspace_root=mirror_root,
                memory_context=self._memory_context(prompt),
                history=history,
            )
            sync_result = sync_workspace_changes(
                mirror_root=mirror_root,
                target_root=workspace_root,
                before=before,
                max_file_bytes=self._settings.workspace_edit_max_file_bytes,
            )

        sync_text = format_sync_result(sync_result)
        if sync_result.changed:
            files = _changed_files_for_sending(workspace_root, sync_result.changed)
        else:
            files = []
        if files:
            file_text = "Подготовленные файлы:\n" + "\n".join(
                f"- {path.name}" for path in files[:MAX_AUTO_SEND_FILES]
            )
        else:
            file_text = ""
        parts = [answer, sync_text, file_text]
        result_answer = "\n\n".join(part for part in parts if part)
        return DirectWorkspaceResult(answer=result_answer, files=files)

    async def _analyze_video_links(self, text: str) -> list[MediaAnalysis]:
        urls = [url for url in extract_urls(text) if is_supported_video_link(url)]
        analyses: list[MediaAnalysis] = []
        for url in urls[:2]:
            analyses.append(await analyze_video_url(url, settings=self._settings))
        return analyses

    async def _analyze_saved_media(self, media: dict[str, str | None]) -> MediaAnalysis:
        local_path = media.get("local_path")
        content_type = media.get("content_type") or "media"
        if not local_path:
            return MediaAnalysis(media_type=content_type, error="Media file was not downloaded.")
        if content_type == "photo":
            return MediaAnalysis(media_type=content_type, source_path=Path(local_path))
        if content_type in {"video", "voice", "audio", "document"}:
            return await analyze_local_media(
                Path(local_path),
                media_type=content_type,
                settings=self._settings,
            )
        return MediaAnalysis(media_type=content_type, source_path=Path(local_path))

    async def _link_context(self, text: str) -> str:
        if not self._settings.link_fetch_enabled:
            return ""
        urls = extract_urls(text)
        if not urls:
            return ""

        summaries = await fetch_link_summaries(
            urls,
            timeout_seconds=self._settings.link_fetch_timeout_seconds,
            max_bytes=self._settings.link_fetch_max_bytes,
        )
        return format_link_context(summaries)

    async def _save_media_file(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> dict[str, str | None]:
        message = update.effective_message
        if message is None:
            raise RuntimeError("No Telegram message to save")

        file_id: str
        file_unique_id: str
        file_size: int | None
        content_type: str
        file_name: str | None = None
        extension = ".bin"

        if message.photo:
            item = message.photo[-1]
            file_id = item.file_id
            file_unique_id = item.file_unique_id
            file_size = item.file_size
            content_type = "photo"
            extension = ".jpg"
        elif message.video:
            item = message.video
            file_id = item.file_id
            file_unique_id = item.file_unique_id
            file_size = item.file_size
            content_type = "video"
            file_name = item.file_name
            extension = Path(item.file_name or "video.mp4").suffix or ".mp4"
        elif message.voice:
            item = message.voice
            file_id = item.file_id
            file_unique_id = item.file_unique_id
            file_size = item.file_size
            content_type = "voice"
            extension = ".oga"
        elif message.audio:
            item = message.audio
            file_id = item.file_id
            file_unique_id = item.file_unique_id
            file_size = item.file_size
            content_type = "audio"
            file_name = item.file_name
            extension = Path(item.file_name or "audio.mp3").suffix or ".mp3"
        elif message.document:
            item = message.document
            file_id = item.file_id
            file_unique_id = item.file_unique_id
            file_size = item.file_size
            content_type = "document"
            file_name = item.file_name
            extension = Path(item.file_name or "document.bin").suffix or ".bin"
        else:
            raise RuntimeError("Unsupported attachment type")

        local_path: str | None = None
        if (
            self._settings.max_media_bytes == 0
            or file_size is None
            or file_size <= self._settings.max_media_bytes
        ):
            safe_name = f"{message.chat_id}_{message.message_id}_{file_unique_id}{extension}"
            target = self._store.media_dir / safe_name
            telegram_file = await _telegram_media_call(
                lambda: context.bot.get_file(file_id),
                "получение файла",
            )
            await _telegram_media_call(
                lambda: telegram_file.download_to_drive(custom_path=target),
                "скачивание файла",
            )
            local_path = str(target)
        else:
            LOGGER.warning(
                "Skipping download for %s %s because size %s exceeds limit %s",
                content_type,
                file_unique_id,
                file_size,
                self._settings.max_media_bytes,
            )

        return {
            "content_type": content_type,
            "file_id": file_id,
            "file_unique_id": file_unique_id,
            "file_name": file_name,
            "local_path": local_path,
        }

    async def _get_bot_identity(
        self, context: ContextTypes.DEFAULT_TYPE
    ) -> tuple[int | None, str | None]:
        if self._bot_id is not None:
            return self._bot_id, self._bot_username

        try:
            bot_user = await context.bot.get_me()
        except TelegramError:
            LOGGER.exception("Could not fetch Telegram bot identity")
            return None, None

        self._bot_id = bot_user.id
        self._bot_username = bot_user.username
        return self._bot_id, self._bot_username

    async def _error(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        del update
        LOGGER.exception("Unhandled Telegram update error", exc_info=context.error)


async def _telegram_media_call(
    operation: Callable[[], Awaitable[T]],
    description: str,
    *,
    attempts: int = MEDIA_DOWNLOAD_ATTEMPTS,
    delay_seconds: float = MEDIA_DOWNLOAD_RETRY_DELAY_SECONDS,
) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except (TimedOut, NetworkError) as exc:
            if attempt >= attempts:
                raise RuntimeError(
                    "Telegram не успел отдать вложение. Попробуй отправить файл ещё раз."
                ) from exc
            LOGGER.warning(
                "Telegram media %s failed on attempt %s/%s: %s",
                description,
                attempt,
                attempts,
                exc,
            )
            await asyncio.sleep(delay_seconds * attempt)
        except TelegramError as exc:
            raise RuntimeError(f"Telegram не смог отдать вложение: {exc}") from exc

    raise RuntimeError("Telegram не смог отдать вложение.")


def _load_pending_channel_posts(path: Path) -> dict[int, PendingChannelPost]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError):
        LOGGER.exception("Could not load pending channel posts from %s", path)
        return {}

    if not isinstance(payload, dict):
        return {}

    posts: dict[int, PendingChannelPost] = {}
    for raw_chat_id, raw_post in payload.items():
        if not isinstance(raw_post, dict):
            continue
        try:
            chat_id = int(raw_chat_id)
        except (TypeError, ValueError):
            continue

        screenshot_value = raw_post.get("screenshot_path")
        caption = raw_post.get("caption")
        if not isinstance(caption, str):
            continue

        screenshot_path = (
            Path(screenshot_value)
            if isinstance(screenshot_value, str) and screenshot_value
            else None
        )
        if screenshot_path is not None and not screenshot_path.is_file():
            LOGGER.warning(
                "Skipping pending channel post for chat %s: screenshot missing at %s",
                chat_id,
                screenshot_path,
            )
            continue

        posts[chat_id] = PendingChannelPost(
            screenshot_path=screenshot_path,
            caption=caption,
            url=_clean_json_string(raw_post.get("url")),
            deadline_at=_clean_json_string(raw_post.get("deadline_at")),
            source_item=_clean_pending_source_item(raw_post.get("source_item")),
            autopost_kind=_clean_json_string(raw_post.get("autopost_kind")) or "manual",
            holiday_key=_clean_json_string(raw_post.get("holiday_key")),
        )
    return posts


def _save_pending_channel_posts(path: Path, posts: dict[int, PendingChannelPost]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        str(chat_id): {
            "screenshot_path": str(post.screenshot_path) if post.screenshot_path else "",
            "caption": post.caption,
            "url": post.url or "",
            "deadline_at": post.deadline_at or "",
            "source_item": post.source_item or {},
            "autopost_kind": post.autopost_kind,
            "holiday_key": post.holiday_key or "",
        }
        for chat_id, post in posts.items()
    }
    temp_path = path.with_name(f"{path.name}.tmp")
    try:
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temp_path.replace(path)
    except OSError:
        LOGGER.exception("Could not save pending channel posts to %s", path)


def _clean_json_string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _clean_pending_source_item(value: object) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None
    payload = {
        str(key): str(item)
        for key, item in value.items()
        if isinstance(key, str) and isinstance(item, str) and item.strip()
    }
    return payload or None


def _parse_post_site_command(text: str) -> PostSiteRequest | None:
    command, _, rest = text.strip().partition(" ")
    if not command.startswith("/post_site"):
        return None
    rest = rest.strip()
    if not rest:
        return None

    urls = extract_urls(rest)
    if not urls:
        return None
    url = urls[0]

    if "|" in rest:
        maybe_url, maybe_caption = rest.split("|", 1)
        caption = maybe_caption.strip()
        if not caption:
            caption = maybe_url.replace(url, "", 1).strip()
    else:
        caption = rest.replace(url, "", 1).strip(" \n\t-—:|")

    return PostSiteRequest(url=url, caption=caption or url)


def _parse_autopost_add_text(text: str) -> AutopostQueueItem | None:
    raw = text.strip()
    if not raw:
        return None

    urls = extract_urls(raw)
    url = urls[0] if urls else None
    if "|" in raw:
        left, right = raw.split("|", 1)
        caption = right.strip()
        prompt = ""
        if not url:
            left_urls = extract_urls(left)
            url = left_urls[0] if left_urls else None
        if not caption:
            caption = left.replace(url or "", "", 1).strip(" \n\t-—:|")
    else:
        caption = raw.replace(url, "", 1).strip(" \n\t-—:|") if url else raw
        prompt = ""

    item = AutopostQueueItem(url=url, caption=caption, prompt=prompt)
    return item if item.has_content else None


def _looks_like_site_post_preview_request(text: str) -> bool:
    urls = extract_urls(text)
    if not urls:
        return False

    lowered = text.lower().replace("ё", "е")
    if "пост" in lowered:
        return True

    if not any(_is_gifrs_site_url(url) for url in urls):
        return False

    text_without_urls = _text_without_urls(lowered, urls)
    non_post_markers = (
        "посмотри",
        "проверь",
        "почему",
        "ошибка",
        "баг",
        "что это",
        "открой",
    )
    if any(marker in text_without_urls for marker in non_post_markers):
        return False

    post_intent_markers = (
        "канал",
        "тг",
        "телеграм",
        "telegram",
        "threads",
        "twitter",
        "икс",
        "caption",
        "капшен",
        "кепшен",
        "кэпшен",
        "подпись",
        "публи",
        "запост",
        "вылож",
        "предпросмотр",
        "preview",
        "сделай",
        "напиши",
        "подготов",
        "собери",
        "давай",
        "вариант",
        "для этого",
        "на этот",
        "мини-сайт",
        "мини сайт",
    )
    if any(marker in text_without_urls for marker in post_intent_markers):
        return True

    words = re.findall(r"[a-zа-я0-9]+", text_without_urls)
    return len(words) <= 3


def _is_gifrs_site_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.netloc or parsed.path.split("/", 1)[0]).lower()
    host = host.split("@")[-1].split(":", 1)[0]
    return host == "gifrs.uz" or host.endswith(".gifrs.uz")


def _text_without_urls(text: str, urls: list[str]) -> str:
    cleaned = text
    for url in urls:
        cleaned = cleaned.replace(url.lower(), " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" \n\t-—:|.,!?")


def _build_site_post_caption_prompt(user_text: str, link_context: str = "") -> str:
    parts = [
        "Сделай готовый caption для Telegram-канала GifRS по запросу владельца.",
        "",
        "Жесткие правила:",
        "- Верни только текст поста, без вступления, без markdown code block, без пояснений.",
        "- Пост должен подходить как caption под фото/скрин мини-сайта.",
        "- Используй обычные Telegram emoji по ситуации, примерно 2-5 на пост.",
        "- Не используй слова с корнем 'тепл' или 'тёпл'.",
        "- Не придумывай факты, которых нет в запросе или контексте.",
        "- Добавь ссылку из запроса, если она есть.",
        "",
        f"Запрос владельца:\n{user_text.strip()}",
    ]
    if link_context.strip():
        parts.extend(["", f"Контекст ссылки:\n{link_context.strip()}"])
    return "\n".join(parts)


def _build_pending_caption_edit_prompt(pending: PendingChannelPost, owner_reply: str) -> str:
    parts = [
        "Перепиши caption для Telegram-канала GifRS по правке владельца.",
        "",
        "Правила:",
        "- Верни только новый текст поста, без пояснений и markdown code block.",
        "- Не меняй ссылку, если она есть.",
        "- Не используй слова с корнем 'тепл' или 'тёпл'.",
        "- Сохрани смысл исходного поста, меняй только текст.",
        "",
        f"Исходный caption:\n{pending.caption.strip()}",
        "",
        f"Правка владельца:\n{owner_reply.strip()}",
    ]
    if pending.url:
        parts.extend(["", f"Ссылка мини-сайта:\n{pending.url}"])
    return "\n".join(parts)


def _build_generated_site_caption_prompt(plan: GeneratedAutopostPlan, public_url: str) -> str:
    return "\n".join(
        [
            "Сделай готовый caption для Telegram-канала GifRS про только что созданный мини-сайт.",
            "",
            "Правила:",
            "- Верни только текст поста, без пояснений и markdown code block.",
            "- Caption должен быть под скриншот мини-сайта.",
            "- Добавь ссылку на мини-сайт.",
            "- Используй 2-5 уместных emoji.",
            "- Не используй слова с корнем 'тепл' или 'тёпл'.",
            "",
            f"Тема:\n{plan.title}",
            "",
            f"Черновик/инструкция caption:\n{plan.caption_prompt}",
            "",
            f"Ссылка:\n{public_url}",
        ]
    )


def _build_holiday_autopost_plan_prompt(
    *,
    date_key: str,
    timezone_name: str,
    used_holiday_keys: list[str],
) -> str:
    used = ", ".join(used_holiday_keys) if used_holiday_keys else "нет"
    return "\n".join(
        [
            "Найди актуальный заметный праздник/международный день для автопоста GifRS.",
            "Используй web search, если он доступен.",
            "",
            "Верни только JSON object без markdown:",
            "{",
            '  "suitable": true,',
            '  "kind": "holiday",',
            '  "holiday_key": "stable-lowercase-key",',
            '  "title": "Название дня",',
            '  "site_prompt": "подробный промпт для Advanced AI mini-site",',
            '  "caption_prompt": "инструкция для Telegram caption"',
            "}",
            "",
            "Если день спорный, слабый, политически рискованный или уже использован, верни:",
            '{"suitable": false}',
            "",
            f"Дата: {date_key}",
            f"Таймзона: {timezone_name}",
            f"Уже использованные holiday_key сегодня: {used}",
            "Аудитория: все страны, но тема должна хорошо подходить для поздравительного "
            "GifRS мини-сайта.",
        ]
    )


def _build_evergreen_autopost_plan_prompt() -> str:
    return "\n".join(
        [
            "Придумай evergreen тему для GifRS mini-site, если сегодня нет подходящего праздника.",
            "Это должен быть универсальный подарок/поздравление для широкой аудитории.",
            "",
            "Верни только JSON object без markdown:",
            "{",
            '  "suitable": true,',
            '  "kind": "evergreen",',
            '  "title": "Название темы",',
            '  "site_prompt": "подробный промпт для Advanced AI mini-site",',
            '  "caption_prompt": "инструкция для Telegram caption"',
            "}",
            "",
            "Правила: не использовать слова с корнем 'тепл' или 'тёпл', сделать идею подарочной.",
        ]
    )


def _parse_generated_autopost_plan(
    text: str,
    *,
    expected_kind: str,
) -> GeneratedAutopostPlan | None:
    payload = _extract_json_object(text)
    if not payload or payload.get("suitable") is False:
        return None
    title = _clean_json_string(payload.get("title")) or ""
    site_prompt = _clean_json_string(payload.get("site_prompt")) or ""
    caption_prompt = _clean_json_string(payload.get("caption_prompt")) or ""
    if not title or len(site_prompt) < 20 or len(caption_prompt) < 10:
        return None
    kind = _clean_json_string(payload.get("kind")) or expected_kind
    holiday_key = _clean_json_string(payload.get("holiday_key"))
    return GeneratedAutopostPlan(
        kind=kind[:32],
        title=title,
        site_prompt=site_prompt,
        caption_prompt=caption_prompt,
        holiday_key=holiday_key,
    )


def _extract_json_object(text: str) -> dict | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"(?is)^```(?:json)?\s*(.*?)\s*```$", r"\1", cleaned).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
    return payload if isinstance(payload, dict) else None


def _clean_generated_post_caption(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(
        r"(?i)^(?:вот\s+)?(?:готовый\s+)?(?:пост|caption|текст)\s*[:：]\s*",
        "",
        cleaned,
    ).strip()
    cleaned = re.sub(r"(?is)^```(?:[a-z0-9_-]+)?\s*(.*?)\s*```$", r"\1", cleaned).strip()
    return cleaned or text.strip()


def _is_post_publish_confirmation(text: str) -> bool:
    normalized = _normalize_post_action_text(text)
    return normalized in {
        "отправляй",
        "отправь",
        "да отправляй",
        "да отправь",
        "публикуй",
        "да публикуй",
        "публиковать",
        "опубликовать",
        "публикуем",
        "да публиковать",
        "да опубликовать",
        "давай публикуй",
        "давай публиковать",
        "давай опубликовать",
        "запости",
        "да запости",
        "запостить",
        "давай запости",
        "давай запостить",
        "выкладывай",
        "да выкладывай",
        "выложи",
        "да выложи",
        "давай выкладывай",
        "давай выложи",
        "send",
        "publish",
    }


def _is_post_cancel(text: str) -> bool:
    normalized = _normalize_post_action_text(text)
    return normalized in {
        "отмена",
        "отмени",
        "не отправляй",
        "не отправь",
        "не публикуй",
        "не надо",
        "стоп",
        "cancel",
    }


def _looks_like_pending_caption_edit(text: str) -> bool:
    normalized = _normalize_post_action_text(text)
    if _is_post_publish_confirmation(normalized) or _is_post_cancel(normalized):
        return False
    markers = (
        "измени",
        "передел",
        "замени",
        "убери",
        "удали",
        "добавь",
        "добави",
        "поправ",
        "исправ",
        "правк",
        "сделай",
        "напиши",
        "короче",
        "длиннее",
        "веселее",
        "официальнее",
        "мягче",
        "проще",
    )
    return any(marker in normalized for marker in markers)


def _looks_like_autopost_news_request(text: str) -> bool:
    normalized = _normalize_post_action_text(text)
    if not normalized or _is_post_publish_confirmation(normalized) or _is_post_cancel(normalized):
        return False
    if "?" in text and not any(
        marker in normalized for marker in ("в очередь", "запости", "вылож")
    ):
        return False
    if normalized.startswith(("новость", "обновление", "изменение")):
        return True
    markers = (
        "новость",
        "обнов",
        "изменен",
        "изменил",
        "изменили",
        "релиз",
        "анонс",
        "в очередь",
        "запости",
        "запостить",
        "выложи",
        "постни",
        "пост про",
    )
    if not any(marker in normalized for marker in markers):
        return False
    return (
        "gifrs" in normalized
        or "сайт" in normalized
        or "мини" in normalized
        or "бот" in normalized
    )


def _normalize_post_action_text(text: str) -> str:
    return " ".join(text.strip().lower().replace("ё", "е").split()).strip("!.")


def _pending_source_item_to_queue_item(payload: dict[str, str] | None) -> AutopostQueueItem | None:
    if not payload:
        return None
    item = AutopostQueueItem(
        url=_clean_json_string(payload.get("url")),
        caption=_clean_json_string(payload.get("caption")) or "",
        prompt=_clean_json_string(payload.get("prompt")) or "",
        kind=_clean_json_string(payload.get("kind")) or "manual",
        holiday_key=_clean_json_string(payload.get("holiday_key")),
    )
    return item if item.has_content else None


def _pending_history_item(pending: PendingChannelPost) -> dict[str, str]:
    payload: dict[str, str] = {
        "caption": pending.caption,
        "kind": pending.autopost_kind,
    }
    if pending.url:
        payload["url"] = pending.url
    if pending.holiday_key:
        payload["holiday_key"] = pending.holiday_key
    if pending.source_item:
        for key, value in pending.source_item.items():
            payload[f"source_{key}"] = value
    return payload


async def _send_preview_site_post(message, screenshot_path: Path, caption: str) -> None:
    clean_caption = caption.strip()
    caption_chunks = list(telegram_html_chunks(clean_caption, limit=TELEGRAM_PHOTO_CAPTION_LIMIT))
    if len(caption_chunks) == 1:
        await _telegram_media_call(
            lambda: _reply_photo(message, screenshot_path, caption_chunks[0]),
            "отправка предпросмотра поста",
            attempts=2,
        )
        return

    await _telegram_media_call(
        lambda: _reply_photo(message, screenshot_path, None),
        "отправка предпросмотра поста",
        attempts=2,
    )
    for chunk in telegram_html_chunks(clean_caption):
        await message.reply_text(chunk, parse_mode=ParseMode.HTML)


async def _reply_photo(message, screenshot_path: Path, caption: str | None):
    with screenshot_path.open("rb") as file:
        return await message.reply_photo(photo=file, caption=caption, parse_mode=ParseMode.HTML)


async def _send_chat_preview_photo(bot, chat_id: int, screenshot_path: Path, caption: str):
    with screenshot_path.open("rb") as file:
        return await bot.send_photo(
            chat_id=chat_id,
            photo=file,
            caption=caption,
            parse_mode=ParseMode.HTML,
        )


async def _send_channel_site_post(bot, channel_id: str, screenshot_path: Path, caption: str):
    if not screenshot_path.is_file():
        raise RuntimeError("скриншот не найден")

    clean_caption = caption.strip()
    caption_chunks = list(telegram_html_chunks(clean_caption, limit=TELEGRAM_PHOTO_CAPTION_LIMIT))
    if len(caption_chunks) == 1:
        return await _telegram_media_call(
            lambda: _send_channel_photo(
                bot,
                channel_id=channel_id,
                screenshot_path=screenshot_path,
                caption=caption_chunks[0],
            ),
            "отправка скриншота в канал",
            attempts=2,
        )

    sent = await _telegram_media_call(
        lambda: _send_channel_photo(
            bot,
            channel_id=channel_id,
            screenshot_path=screenshot_path,
            caption=None,
        ),
        "отправка скриншота в канал",
        attempts=2,
    )
    for chunk in telegram_html_chunks(clean_caption):
        await bot.send_message(chat_id=channel_id, text=chunk, parse_mode=ParseMode.HTML)
    return sent


async def _send_channel_text_post(bot, channel_id: str, text: str):
    clean_text = text.strip()
    if not clean_text:
        raise RuntimeError("текст поста пустой")

    sent = None
    for chunk in telegram_html_chunks(clean_text):
        sent = await bot.send_message(chat_id=channel_id, text=chunk, parse_mode=ParseMode.HTML)
    if sent is None:
        raise RuntimeError("текст поста пустой")
    return sent


async def _send_channel_photo(
    bot,
    *,
    channel_id: str,
    screenshot_path: Path,
    caption: str | None,
):
    with screenshot_path.open("rb") as file:
        return await bot.send_photo(
            chat_id=channel_id,
            photo=file,
            caption=caption,
            parse_mode=ParseMode.HTML,
        )


def _channel_post_url(chat, message_id: int) -> str | None:
    username = getattr(chat, "username", None)
    if username:
        return f"https://t.me/{username}/{message_id}"
    chat_id = str(getattr(chat, "id", ""))
    if chat_id.startswith("-100"):
        return f"https://t.me/c/{chat_id.removeprefix('-100')}/{message_id}"
    return None


def _format_duration(seconds: int) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, leftover_seconds = divmod(remainder, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours}ч")
    if minutes:
        parts.append(f"{minutes}м")
    if leftover_seconds or not parts:
        parts.append(f"{leftover_seconds}с")
    return " ".join(parts)


def _existing_paths(values: Iterable[str | None]) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        if not value:
            continue
        path = Path(value)
        if path.is_file():
            paths.append(path)
    return paths


def _image_reference_paths(media: dict[str, str | None]) -> list[Path]:
    local_path = media.get("local_path")
    if not local_path:
        return []
    path = Path(local_path)
    if not path.is_file():
        return []
    content_type = media.get("content_type") or ""
    if content_type == "photo" or is_still_image_file(path):
        return [path]
    return []


def _copy_workspace_input_files(input_files: Iterable[Path], mirror_root: Path) -> list[Path]:
    mirrored: list[Path] = []
    input_dir = mirror_root / ".kaliya_input"
    used_names: set[str] = set()

    for index, source in enumerate(input_files, start=1):
        if not source.is_file():
            continue
        name = source.name or f"attachment_{index}.bin"
        if name in used_names:
            name = f"{source.stem}_{index}{source.suffix}"
        used_names.add(name)

        target = input_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        mirrored.append(target)

    return mirrored


def _prompt_with_workspace_inputs(
    prompt: str,
    input_paths: Iterable[Path],
    *,
    generated_dir: str = "generated",
) -> str:
    paths = list(input_paths)
    lines = [
        prompt,
        "",
        "Workspace file policy:",
        f"- Put new generated, downloaded, converted, and packaged results in {generated_dir}/",
        "  unless the user explicitly asks for a different path inside the workspace.",
        "- Do not save finished results in .kaliya_input.",
    ]
    if paths:
        lines.append("")
        lines.append("Вложения пользователя доступны внутри текущего workspace здесь:")
        lines.extend(f"- {path}" for path in paths)
        lines.extend(
            [
                "",
                "Если пользователь просит собрать/конвертировать файл из вложения,",
                "читай эти файлы и создавай результат в обычной папке проекта.",
            ]
        )
    return "\n".join(lines)


def _changed_files_for_sending(workspace_root: Path, changed_paths: Iterable[str]) -> list[Path]:
    root = workspace_root.resolve()
    files: list[Path] = []

    for relative in changed_paths:
        path = (root / relative).resolve()
        try:
            if path.is_file() and _is_inside(root, path):
                files.append(path)
        except OSError:
            continue

    return files


def _generated_image_answer(path: Path, settings: Settings) -> str:
    workspace_root = settings.workspace_root.resolve()
    try:
        saved_path = path.resolve().relative_to(workspace_root).as_posix()
    except ValueError:
        saved_path = str(path)
    return f"Сгенерировала и сохранила изображение: `{saved_path}`"


async def _send_output_files(message, files: Iterable[Path]) -> tuple[list[Path], list[str]]:
    sent: list[Path] = []
    skipped: list[str] = []
    seen: set[Path] = set()

    for path in files:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)

        if len(sent) >= MAX_AUTO_SEND_FILES:
            skipped.append(f"- {resolved.name}: слишком много файлов за раз")
            continue

        reason = _file_send_skip_reason(resolved)
        if reason:
            skipped.append(f"- {resolved.name}: {reason}")
            continue

        try:
            await _telegram_media_call(
                lambda path=resolved: _send_file_as_document(message, path),
                f"отправка файла {resolved.name}",
                attempts=2,
            )
            sent.append(resolved)
        except RuntimeError as exc:
            skipped.append(f"- {resolved.name}: {exc}")

    return sent, skipped


async def _send_file_as_document(message, path: Path):
    with path.open("rb") as file:
        return await message.reply_document(document=file, filename=path.name)


async def _send_text_as_document(message, text: str, *, filename: str):
    with tempfile.NamedTemporaryFile("w+b", suffix=f"-{filename}") as file:
        file.write(text.encode("utf-8"))
        file.flush()
        file.seek(0)
        return await message.reply_document(document=file, filename=filename)


def _file_send_skip_reason(path: Path) -> str:
    try:
        stat_result = path.stat()
    except OSError:
        return "файл не найден"

    if not path.is_file():
        return "это не обычный файл"
    if _is_sensitive_path(path):
        return "похоже на секретный файл, не отправляю в Telegram"
    if stat_result.st_size > TELEGRAM_UPLOAD_MAX_BYTES:
        size_mb = stat_result.st_size / (1024 * 1024)
        limit_mb = TELEGRAM_UPLOAD_MAX_BYTES // (1024 * 1024)
        return f"слишком большой ({size_mb:.1f}MB, лимит {limit_mb}MB)"
    return ""


def _is_sensitive_path(path: Path) -> bool:
    lower_parts = [part.lower() for part in path.parts]
    name = path.name.lower()
    secret_names = {
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        "id_rsa",
        "id_ed25519",
        "known_hosts",
    }
    secret_suffixes = (".pem", ".key", ".p12", ".pfx", ".crt")
    secret_parts = {"telegramdesktop", "tdata", "keyring", "secrets"}

    return (
        name in secret_names
        or name.startswith(".env.")
        or name.endswith(secret_suffixes)
        or any(part in secret_parts for part in lower_parts)
    )


def _is_inside(root: Path, path: Path) -> bool:
    root_text = str(root.resolve())
    path_text = str(path.resolve())
    return path_text == root_text or path_text.startswith(root_text + "/")


@asynccontextmanager
async def _typing_indicator(
    bot,
    chat_id: int | str,
    *,
    refresh_seconds: float = TYPING_REFRESH_SECONDS,
) -> AsyncIterator[None]:
    stop = asyncio.Event()

    async def refresh() -> None:
        while not stop.is_set():
            try:
                await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            except TelegramError:
                LOGGER.debug("Could not refresh Telegram typing action", exc_info=True)
            try:
                await asyncio.wait_for(stop.wait(), timeout=refresh_seconds)
            except TimeoutError:
                pass

    task = asyncio.create_task(refresh())
    try:
        yield
    finally:
        stop.set()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def split_telegram_text(text: str, limit: int = SAFE_MESSAGE_LIMIT) -> Iterator[str]:
    if limit <= 0 or limit > TELEGRAM_MESSAGE_LIMIT:
        raise ValueError("limit must be between 1 and Telegram's message limit")

    remaining = text.strip()
    while len(remaining) > limit:
        split_at = max(
            remaining.rfind("\n", 0, limit),
            remaining.rfind(". ", 0, limit),
            remaining.rfind(" ", 0, limit),
        )
        if split_at < limit // 2:
            split_at = limit
        chunk = remaining[:split_at].strip()
        if chunk:
            yield chunk
        remaining = remaining[split_at:].strip()
    if remaining:
        yield remaining


def _normalize_memory_kind(value: str) -> str | None:
    normalized = value.strip().lower()
    if normalized in {"important", "важно", "важное"}:
        return MEMORY_IMPORTANT
    if normalized in {"idea", "ideas", "идея", "идеи"}:
        return MEMORY_IDEA
    return None


def _memory_rebuild_requests_embeddings(args: Iterable[str]) -> bool:
    return any(
        arg.strip().lower() in {"embedding", "embeddings", "vector", "vectors"}
        for arg in args
    )


def _parse_memory_inspect_args(args: list[str]) -> tuple[str, int] | None:
    if not args:
        return None
    if len(args) == 1:
        item_id = _parse_hash_id(args[0])
        return ("memory", item_id) if item_id is not None else None

    kind = normalize_inspect_kind(args[0])
    item_id = _parse_hash_id(args[1])
    if kind is None or item_id is None:
        return None
    return kind, item_id


def _parse_hash_id(value: str) -> int | None:
    stripped = value.strip().removeprefix("#")
    if not stripped.isdecimal():
        return None
    item_id = int(stripped)
    return item_id if item_id > 0 else None


def _memory_rebuild_hint(embeddings_enabled: bool) -> str:
    if embeddings_enabled:
        return "Embeddings включены настройками; rebuild также обновляет vector index."
    return "Для vector index используй /memory rebuild embeddings или включи embeddings flag."


def _format_memory_system_stats(stats: MemorySystemStats) -> str:
    return (
        "KG-память:\n"
        f"- sources: {stats.sources}\n"
        f"- episodes: {stats.episodes}\n"
        f"- chunks: {stats.chunks}\n"
        f"- embeddings: {stats.embeddings}\n"
        f"- entities: {stats.entities}\n"
        f"- relations: {stats.relations}\n"
        f"- evidence: {stats.relation_evidence}"
    )


def _format_memory_rebuild_result(result: MemoryRebuildResult) -> str:
    stats = result.index
    return (
        "KG-индекс пересобран.\n"
        f"- sources seen: {stats.sources_seen}\n"
        f"- sources indexed: {stats.sources_indexed}\n"
        f"- episodes created: {stats.episodes_created}\n"
        f"- chunks created: {stats.chunks_created}\n"
        f"- chunks skipped: {stats.chunks_skipped}\n"
        f"- obsolete markdown sources deleted: {stats.obsolete_sources_deleted}\n"
        f"- embeddings created: {result.embeddings_created}"
    )


def _media_prompt(
    content_type: str,
    caption: str,
    local_path: str | None,
    file_name: str | None,
    analysis_context: str,
    *,
    casual_video: bool = False,
) -> str:
    if casual_video:
        parts = [
            f"Пользователь просто поделился {content_type}.",
            (
                "Ответь коротко, живо и по-человечески. "
                "Используй контекст видео только чтобы понять вайб, смешной или милый момент. "
                "Не делай сухой подробный анализ, не перечисляй transcript, OCR и таймкоды."
            ),
        ]
    else:
        parts = [
            f"Пользователь прислал {content_type}.",
            (
                "Проанализируй вложение. Если это voice/audio, используй полный transcript. "
                "Если это video, сначала используй transcript, а кадры/OCR только как "
                "визуальный контекст."
            ),
        ]
    if caption:
        parts.append(f"Подпись пользователя: {caption}")
    if file_name:
        parts.append(f"Имя файла: {file_name}")
    if local_path:
        parts.append(f"Файл сохранен локально: {local_path}")
    else:
        parts.append(
            "Файл не скачан из-за лимита размера; анализируй доступные метаданные и подпись."
        )
    if analysis_context:
        parts.append(f"Анализ медиа:\n{analysis_context}")
    return "\n".join(parts)


def _prompt_with_context(prompt: str, context: str) -> str:
    if not context:
        return prompt
    return f"{prompt}\n\nДополнительный контекст:\n{context}"


def _prompt_with_video_share_mode(prompt: str, *, explicit_analysis: bool) -> str:
    if explicit_analysis:
        return (
            f"{prompt}\n\n"
            "Пользователь явно просит разобрать медиа по ссылке. Отвечай по делу и "
            "используй transcript, OCR, кадры/изображения и таймкоды, если они есть."
        )
    return (
        f"{prompt}\n\n"
        "Пользователь просто поделился медиа-ссылкой. Ответь коротко, живо и по-человечески. "
        "Используй контекст только чтобы понять вайб, "
        "смешной или милый момент. Не делай сухой подробный анализ, не перечисляй "
        "transcript, OCR и таймкоды."
    )


def _is_video_media_analysis(analysis: MediaAnalysis) -> bool:
    if analysis.media_type in {"video", "video_link"}:
        return True
    return bool(analysis.metadata.get("has_video"))


def _looks_like_memory_candidate(user_text: str, analysis: str) -> bool:
    if explicit_memory_decision(user_text) is not None:
        return True
    if analysis.strip():
        return True
    lowered = user_text.lower()
    memory_words = ("идея", "важно", "запомни", "план", "проект", "надо сделать")
    return any(word in lowered for word in memory_words)


def _first_downloaded_path(analyses: list[MediaAnalysis]) -> str | None:
    for analysis in analyses:
        value = _path_to_str(analysis.downloaded_path or analysis.source_path)
        if value:
            return value
    return None


def _path_to_str(path: Path | None) -> str | None:
    return str(path) if path else None


def _workspace_generated_dir_hint(settings: Settings) -> str:
    generated_dir = settings.generated_dir
    if not generated_dir.is_absolute():
        return generated_dir.as_posix().rstrip("/") or "generated"
    try:
        return generated_dir.resolve().relative_to(settings.workspace_root.resolve()).as_posix()
    except ValueError:
        return "generated"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        settings = load_settings()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    TelegramKaliyaBot(settings).run()
