# Карта проекта GifRS AI Bot

Последний обзор: 2026-07-02

## Назначение

GifRS AI Bot - стартовая копия Kaliya для будущего GifRS social posting assistant.
Пока внутри сохранена исходная Telegram-бот архитектура: бот отвечает в Telegram,
помнит важные факты в SQLite и Markdown-памяти, анализирует ссылки и медиа, работает
через локальный Codex CLI или OpenAI Responses API и может безопасно создавать/изменять
файлы внутри настроенного workspace.

## Общий поток работы

1. Telegram присылает update в `TelegramKaliyaBot` из `src/kaliya/telegram_bot.py`.
2. Бот проверяет авторизацию и решает, должен ли отвечать в этом чате.
   По умолчанию нужен непустой `KALIYA_ALLOWED_USER_IDS`; публичный режим
   разрешён только при явном `KALIYA_ALLOW_ALL_USERS=true`.
3. Сообщения пользователя и вложения сохраняются через `MemoryStore` из
   `src/kaliya/storage.py`.
4. Markdown-память из `memory/*.md` загружается через `MarkdownMemory`.
   Если `KALIYA_KG_MEMORY_ENABLED=true`, `KaliyaMemorySystem` добавляет к prompt
   релевантный KG/hybrid retrieval context для текущего запроса; старый Markdown/SQLite
   context остаётся fallback. Если дополнительно включён `KALIYA_KG_EMBEDDINGS_ENABLED=true`,
   retrieval использует local vector embeddings из `data/models/`. KG-команды `/memory search`,
   `/memory graph`, `/memory inspect`, `/memory forget`, `/memory review`,
   `/memory confirm`, `/memory maintenance`, `/memory stats`, `/memory rebuild` и
   `/memory export graph` доступны независимо от feature flag.
5. Если сообщение подтверждает pending-delete (`да` или `да удалить`), бот удаляет только
   заранее проверенные пути в этом же чате. Любое другое сообщение отменяет pending-delete
   и дальше обрабатывается как новый запрос.
6. Если пользователь просит удалить файл/папку, бот сам строит delete plan, блокирует
   защищённые/внешние пути и спрашивает подтверждение. Codex для удаления не запускается.
7. Если пользователь просит сгенерировать фото/картинку, `src/kaliya/image_generator.py`
   вызывает OpenAI Images API, сохраняет PNG в `generated/images/` и отправляет файл.
   Если запрос пришёл caption к фото/картинке, вложение используется как input image
   для OpenAI image edit до запуска Codex/direct workspace.
8. При необходимости добавляется контекст:
   - краткое содержимое ссылок из `src/kaliya/link_reader.py`;
   - анализ медиа из `src/kaliya/media_analyzer.py`: transcript timeline, sampled frames,
     OCR по кадрам, chunk map и cache-hit данные;
   - последние сообщения чата из SQLite.
   Для обычных видео/видео-ссылок без явной просьбы анализа prompt переводится в дружеский
   короткий режим, а не в сухой отчёт.
9. Если запрос похож на прямую правку файлов, `src/kaliya/direct_workspace.py` создаёт
   временное зеркало workspace, Codex меняет зеркало, а обратно синхронизируются только
   новые/изменённые файлы. Удаления специально игнорируются.
10. Если прямой правки не нужно, `KaliyaAI` из `src/kaliya/ai.py` отправляет prompt в
   выбранный backend.
11. Финальный ответ проходит через `telegram_formatting.py`: fenced code blocks становятся
   копируемыми Telegram code blocks, `||spoiler||` становится скрытым текстом,
   Markdown-ссылки становятся кликабельным Telegram-текстом, случайные bare URL в prose
   прячутся за generic label, а Markdown bold и inline code конвертируются безопасно
   в Telegram HTML.
12. Ответ режется под лимит Telegram, а созданные файлы могут отправляться пользователю
   документами, если это безопасно.
13. Если `KALIYA_AUTOPOST_ENABLED=true`, post-init запускает background asyncio loop:
   раз в `KALIYA_AUTOPOST_INTERVAL_SECONDS` секунд бот сначала берёт news/manual item из
   `data/autopost_queue.json`, а если очередь пустая - выбирает актуальный праздник через
   Codex/web search или evergreen тему. Мини-сайт создаётся только в этот slot через
   GifRS internal API, публикуется, затем бот отправляет owner preview. Если владелец
   не отвечает `KALIYA_AUTOPOST_APPROVAL_TIMEOUT_SECONDS` секунд, preview публикуется
   автоматически в `TELEGRAM_CHANNEL_ID`. Результаты пишутся в
   `autopost_state.json`/`autopost_history.json`.

## Главные файлы

- `README.md` - запуск, команды и обязательные правила для Codex/ИИ.
- `PROJECT.md` - эта карта архитектуры, файлов и runtime-потока.
- `UPDATE_PLAN.md` - план большого обновления памяти: Knowledge Graph, local embeddings,
  hybrid retrieval, autosave, graph export и миграция старых SQL-чатов.
- `pyproject.toml` - метаданные пакета, зависимости, optional `memory` extra
  для `sentence-transformers`, настройки pytest и ruff.
- `.env.example` - шаблон переменных окружения.
- `deploy/systemd/gifrs-ai-bot.service` - user-service unit для текущей Arch-машины
  пользователя `arch`; на других машинах нужно адаптировать пути и `PATH`.
- `.gitignore` - исключает секреты, venv, кеши, runtime-данные, логи и build-артефакты.

## Исходный код

- `src/kaliya/__main__.py` - запускает `kaliya.telegram_bot.main()`.
- `src/kaliya/__init__.py` - версия пакета.
- `src/kaliya/config.py` - dataclass настроек, загрузка `.env`, валидация, значения по умолчанию.
- `src/kaliya/telegram_bot.py` - Telegram handlers, команды, скачивание медиа, typing indicator,
  прямые workspace-задачи, отправка ответов и файлов, `/post_site` и `/autopost`.
- `src/kaliya/gifrs_api.py` - async client для GifRS internal bot API:
  create/poll/publish Advanced AI job по `GIFRS_BOT_INTERNAL_TOKEN`.
- `src/kaliya/ai.py` - память короткого чата, абстракция backend, OpenAI Responses backend,
  Codex CLI backend, форматирование prompt, сборка команды Codex.
- `src/kaliya/autopost.py` - JSON-очередь автопостинга, state/history helpers,
  kind/holiday metadata, расчёт интервала публикаций и безопасное удаление опубликованного
  элемента очереди.
- `src/kaliya/delete_confirm.py` - распознавание delete-запросов, pending-delete по chat_id,
  валидация путей, защита системных/секретных путей и фактическое удаление после подтверждения.
- `src/kaliya/image_generator.py` - OpenAI Images integration, распознавание image-запросов,
  text-to-image и image-edit по вложенным картинкам, сохранение PNG в `generated/images/`.
- `src/kaliya/storage.py` - SQLite-схема и helpers для сообщений и постоянной памяти.
  Legacy saved memories имеют `status`; обычные списки/контекст показывают только `active`.
- `src/kaliya/text_safety.py` - общие helpers для detection/redaction secret-like текста
  перед KG extraction, indexing, retrieval formatting и inspect output.
- `src/kaliya/memory_schema.py` - schema foundation для будущей Knowledge Graph памяти:
  versioned SQLite tables, FTS5 `memory_chunks_fts`, entities, relations, embeddings,
  sources, episodes, chunks, evidence и retrieval logs. Пока не меняет runtime-ответы.
- `src/kaliya/memory_index.py` - импорт `memory/*.md`, SQLite `messages` и SQLite `memories`
  в graph-memory sources/episodes/chunks с fingerprints и idempotent rebuild. Secret-like
  text остаётся source/episode audit data, но не превращается в retrievable chunk.
- `src/kaliya/memory_maintenance.py` - read-only health report для KG memory:
  missing evidence, duplicate aliases, duplicate relation groups, chunks without embeddings,
  sources without chunks и uncertain facts for review.
- `src/kaliya/knowledge_graph.py` - локальный Knowledge Graph store поверх SQLite:
  entities, aliases, relations, evidence, active/superseded status, 1-2 hop traversal и
  JSON/DOT export. Также умеет искать entities по query/alias для `/memory graph`
  и отдавать relations по status для `/memory review`.
- `src/kaliya/vector_memory.py` - локальное хранилище embeddings для memory chunks:
  float32 BLOB vectors, cosine search, deterministic test backend и optional
  SentenceTransformers backend с cache в `data/models/`. Telegram bot использует backend
  lazy-load при включённом `KALIYA_KG_EMBEDDINGS_ENABLED` или `/memory rebuild embeddings`.
- `src/kaliya/memory_retriever.py` - hybrid retrieval foundation: SQLite FTS5/BM25-style
  exact search, optional vector search, graph facts near matched entities и formatter
  для `Relevant memory` с redaction obvious secrets.
- `src/kaliya/memory_system.py` - facade для будущей KG-памяти: rebuild index, optional
  embeddings, stats, `context_for_query()`, `graph_context_for_query()`, `inspect_item()`,
  `forget_item()`, `forget_candidates_text()`, `confirm_item()`, `review_uncertain_text()` и
  `observe_text(extra_extraction=...)` autosave foundation поверх extractor/retriever.
  Sensitive observations create source/episode audit records but skip searchable chunks.
  Telegram bot использует его для owner-команд и, при включённом `KALIYA_KG_MEMORY_ENABLED`,
  для обычного memory context.
- `src/kaliya/memory_extractor.py` - autosave extraction layer: rule-based extractor для
  очевидных graph facts, LLM extraction prompt/parser, confidence filtering, uncertain status,
  secret-like value rejection, merge/dedup и сохранение extracted relations в Knowledge Graph
  с evidence.
- `src/kaliya/markdown_memory.py` - человекочитаемая память, шаблоны memory-файлов,
  извлечение имени/фактов пользователя, явные Markdown-директивы.
- `src/kaliya/direct_workspace.py` - безопасное зеркало workspace, исключённые пути,
  fingerprint файлов, синхронизация изменений, защита от удалений.
- `src/kaliya/link_reader.py` - чтение HTTP/HTTPS-ссылок с блокировкой localhost/private IP,
  обработкой redirect и извлечением HTML/plain-text.
- `src/kaliya/media_analyzer.py` - анализ локальных медиа, видео-ссылок и Instagram photo posts
  через `ffprobe`, `ffmpeg`, `faster-whisper`, `yt-dlp` и Tesseract OCR; строит transcript
  timeline, frames каждые 0.5s, OCR results, chunk map и cache payload.
- `src/kaliya/memory_decider.py` - явные и AI-assisted решения о сохранении памяти.
- `src/kaliya/telegram_formatting.py` - безопасная конвертация Markdown-подобных ответов
  в Telegram HTML: copyable code blocks, spoilers, Markdown links, hidden bare URLs,
  bold и inline code.

## Тесты

- `tests/test_config.py` - загрузка и валидация настроек.
- `tests/test_autopost.py` - JSON-очередь автопостинга, remove/append, metadata и расчёт next-run.
- `tests/test_ai.py` - prompt и команда Codex.
- `tests/test_telegram_bot.py` - разбиение Telegram-текста, retry медиа, typing indicator,
  отправка файлов, пропуск секретных файлов, pending-delete на уровне bot handler,
  форматтеры KG-команд, `/memory graph`, `/memory inspect`, `/memory forget`,
  `/memory review`, `/memory confirm`, `/memory maintenance`, KG context feature flag
  и KG autosave hook. Также покрывает smart autopost: natural news queue, preview,
  timeout publish, caption edits, holiday no-repeat и generated mini-site preview.
- `tests/test_storage.py` - сохранение сообщений и памяти в SQLite, legacy memory status
  и active-only context.
- `tests/test_memory_schema.py` - создание KG memory tables, FTS5 и сохранность старых messages.
- `tests/test_memory_index.py` - chunking Markdown, импорт SQL messages/memories,
  idempotent rebuild и обновление изменённых sections.
- `tests/test_memory_maintenance.py` - KG health report: missing evidence, duplicate aliases,
  duplicate relation groups, missing embeddings, empty sources и clean report.
- `tests/test_knowledge_graph.py` - дедупликация entities по alias, relation evidence,
  entity query search, multi-hop traversal, superseded relations и JSON/DOT export.
- `tests/test_vector_memory.py` - pack/unpack vectors, cosine similarity, embedding missing
  chunks, model replacement и vector search.
- `tests/test_memory_retriever.py` - FTS query sanitizing, FTS+vector merge, graph facts
  retrieval и formatting пустого/найденного memory context.
- `tests/test_memory_system.py` - facade rebuild/stats/context/graph context/inspect/forget
  без Telegram integration.
- `tests/test_memory_evaluation.py` - synthetic KG memory evaluation questions for name,
  project decisions, safety preference and secret non-leakage.
- `tests/test_memory_extractor.py` - извлечение имени, KG memory decisions, LLM extraction
  prompt/parser/merge, сохранение evidence в graph и `KaliyaMemorySystem.observe_text()`.
- `tests/test_markdown_memory.py` - создание Markdown-памяти, контекст, обновление профиля.
- `tests/test_direct_workspace.py` - sync зеркала, игнор удалений, пропуск больших/битых файлов,
  распознавание workspace-запросов.
- `tests/test_delete_confirm.py` - delete plan, pending state, confirmation delete,
  path traversal и protected paths.
- `tests/test_image_generator.py` - mocked OpenAI Images generate/edit response,
  сохранение PNG, отправка generated file и ошибка без `OPENAI_API_KEY`.
- `tests/test_link_reader.py` - блокировка локальных URL и форматирование link context.
- `tests/test_media_analyzer.py` - поддерживаемые video/media-ссылки, Instagram photo posts,
  кадры 0.5s с лимитом, original-size ffmpeg command, transcript timestamps, OCR command,
  cache и explicit-analysis detector.
- `tests/test_memory_decider.py` - парсинг решений о памяти.
- `tests/test_telegram_formatting.py` - Telegram HTML rendering для code blocks, spoilers,
  Markdown links, hidden bare URLs, bold, inline code и длинных chunks.

## Markdown-память

GifRS AI Bot читает эти файлы перед ответом, если Markdown-память включена:

- `memory/persona.md` - стиль речи и персона.
- `memory/user.md` - факты и предпочтения владельца.
- `memory/projects.md` - проектные заметки, которые должны быть видны GifRS AI Bot.
- `memory/conversation.md` - долгосрочная память разговоров.
- `memory/important.md` - сохранённые важные записи.
- `memory/ideas.md` - сохранённые идеи.

## Runtime-артефакты

Это генерируется во время работы бота и обычно не считается исходниками:

- `data/kaliya.sqlite3` и `data/kaliya.sqlite` - SQLite базы.
- `data/media/` - скачанные Telegram-вложения и видео по ссылкам.
- `data/analysis/` - извлечённое аудио и sampled frames.
- `data/analysis/cache/` - JSON-cache анализа видео по hash файла и настройкам анализа.
- `data/autopost_queue.json` - очередь будущих автопостов.
- `data/autopost_state.json` - последний запуск, последний успешный пост и последняя ошибка.
- `data/autopost_history.json` - история успешных и неуспешных попыток автопостинга.
- `data/pending_channel_posts.json` - pending previews для ручных и автоматических постов,
  включая deadline auto-post, source queue item, kind и holiday key.
- `data/models/` - будущий cache локальных embedding models для KG/vector memory.
- `generated/` - обычное место для новых файлов, документов, архивов, конвертаций и image output.
- `generated/images/` - PNG-файлы от OpenAI Images API.
- `logs/gifrs-ai-bot.log` - runtime log.
- `gifrs-ai-bot.pid` и `run/gifrs-ai-bot.pid` - старые локальные PID-файлы; при
  запуске через systemd состояние процесса ведёт systemd, PID-файлы не нужны.
- `.venv/`, `.pytest_cache/`, `.ruff_cache/`, `__pycache__/` - локальное окружение и кеши.

## Важные настройки

- `KALIYA_AI_PROVIDER=codex-cli|openai-api`.
- `KALIYA_CODEX_SEARCH_ENABLED=true` разрешает Codex CLI web search.
- `KALIYA_CODEX_TIMEOUT_SECONDS=0` отключает timeout ожидания Codex CLI.
- `KALIYA_ALLOWED_USER_IDS` ограничивает доступ в Telegram и обязателен по умолчанию.
- `KALIYA_ALLOW_ALL_USERS=true` явно включает публичный режим без whitelist.
- `KALIYA_MARKDOWN_MEMORY_ENABLED=true` включает контекст из `memory/*.md`.
- `KALIYA_KG_MEMORY_ENABLED=true` добавляет KG/hybrid retrieval context к обычным ответам.
- `KALIYA_KG_AUTO_SAVE_ENABLED=true` включает automatic KG observation для нормальных
  text/media turns; работает только вместе с `KALIYA_KG_MEMORY_ENABLED=true`.
- `KALIYA_KG_MAX_CONTEXT_CHARS=8000`, `KALIYA_KG_RETRIEVAL_TOP_K=8` и
  `KALIYA_KG_GRAPH_HOPS=2` управляют размером KG-контекста, числом chunks и глубиной graph facts.
- `KALIYA_KG_EMBEDDINGS_ENABLED=true` включает local Sentence Transformers vector retrieval.
- `KALIYA_KG_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  задаёт multilingual embedding model.
- `KALIYA_KG_EMBEDDING_DEVICE=cpu`, `KALIYA_KG_EMBEDDING_BATCH_SIZE=16`,
  `KALIYA_KG_EMBEDDING_AUTO_DOWNLOAD=true` и `KALIYA_KG_MODEL_CACHE_DIR=data/models`
  управляют устройством, batch size, first-use download и cache для embeddings.
- `KALIYA_KG_LLM_EXTRACTION_ENABLED=true` включает LLM-assisted autosave extraction поверх
  rule-based extractor.
- `KALIYA_KG_LLM_EXTRACTION_MIN_CONFIDENCE=0.7`,
  `KALIYA_KG_LLM_EXTRACTION_UNCERTAIN_CONFIDENCE=0.55` и
  `KALIYA_KG_LLM_EXTRACTION_MAX_CHARS=6000` управляют фильтрацией и размером extraction prompt.
- `KALIYA_WORKSPACE_EDIT_ENABLED=true` включает прямые правки файлов.
- `KALIYA_WORKSPACE_ROOT` должен указывать на нужный editable project root.
- `KALIYA_GENERATED_DIR=generated` задаёт папку для новых результатов внутри workspace.
- `KALIYA_AUTOPOST_ENABLED=true` включает background autopost loop.
- `KALIYA_AUTOPOST_INTERVAL_SECONDS=10800` задаёт публикацию раз в 3 часа.
- `KALIYA_AUTOPOST_INITIAL_DELAY_SECONDS=0` задаёт задержку первого autopost после старта.
- `KALIYA_AUTOPOST_APPROVAL_TIMEOUT_SECONDS=600` задаёт auto-publish после preview.
- `KALIYA_AUTOPOST_TIMEZONE=Asia/Tashkent` задаёт локальную дату для holiday selection/no-repeat.
- `KALIYA_AUTOPOST_REVIEW_CHAT_ID` опционально задаёт chat/user id для preview; если пусто,
  берётся первый `KALIYA_ALLOWED_USER_IDS`.
- `GIFRS_API_BASE_URL` и `GIFRS_BOT_INTERNAL_TOKEN` нужны для генерации/публикации
  Advanced AI mini-sites через backend.
- `KALIYA_GIFRS_SITE_JOB_TIMEOUT_SECONDS=1800` и `KALIYA_GIFRS_SITE_POLL_SECONDS=10`
  управляют ожиданием Advanced AI job.
- `KALIYA_DELETE_CONFIRMATION_TTL_SECONDS=0` отключает срок подтверждения удаления.
  Pending-delete всё равно отменяется любым другим сообщением в том же чате.
- `KALIYA_IMAGE_GENERATION_ENABLED=true` включает генерацию изображений.
- `KALIYA_IMAGE_MODEL=gpt-image-1.5` и `KALIYA_IMAGE_SIZE=1024x1024` задают OpenAI Images model/size.
- `KALIYA_LINK_FETCH_ENABLED=true` позволяет GifRS AI Bot самой читать текст ссылок.
- `KALIYA_TRANSCRIBE_ENABLED=true` включает локальную транскрибацию аудио.
- `KALIYA_VIDEO_FRAME_INTERVAL_SECONDS=0.5` задаёт частоту кадров для видеоанализа.
- `KALIYA_VIDEO_MAX_FRAMES=300` ограничивает число кадров на одно видео.
- `KALIYA_VIDEO_CHUNK_SECONDS=30` группирует длинные видео в chunks для prompt-контекста.
- `KALIYA_VIDEO_OCR_ENABLED=true` включает OCR по кадрам через Tesseract.
- `KALIYA_VIDEO_OCR_LANGS=rus+eng` задаёт языки OCR.
- `KALIYA_VIDEO_CACHE_ENABLED=true` включает cache анализа в `data/analysis/cache/`.
- `KALIYA_VIDEO_LINK_DOWNLOAD_ENABLED=true` включает скачивание публичных YouTube,
  YouTube Shorts, Instagram Reels/video и Instagram `/p/...` photo posts.
- `KALIYA_VIDEO_LINK_PROXY=socks5://127.0.0.1:1080` добавляет первую попытку `yt-dlp`
  через локальный SOCKS proxy; proxy должен быть запущен отдельно.
- `KALIYA_VIDEO_LINK_PROXY_FALLBACK_DIRECT=true` разрешает fallback без proxy.
- `KALIYA_VIDEO_LINK_RETRIES=3` задаёт retries для `yt-dlp`.
- `KALIYA_VIDEO_LINK_COOKIES_FILE` опционально задаёт cookies file для `yt-dlp`; содержимое
  cookies считается секретом.

## Safety-правила в коде

- Не печатать секреты в Telegram-ответах.
- Direct workspace mode сначала работает во временном зеркале.
- Direct workspace mirror/sync исключает runtime-данные `data/` и `logs/`, чтобы Codex
  не видел и не переносил SQLite, скачанные медиа, audio/frame analysis cache и логи.
- Sync workspace копирует только новые/изменённые файлы и игнорирует удаления.
- Delete-запросы не идут в Codex: бот сам валидирует пути, хранит pending-delete по chat_id
  и удаляет только после точного `да` или `да удалить` в том же чате.
- Удаление блокирует всё вне workspace, `.git`, `.venv`, `.env*`, `data/`, `logs/`,
  private-key/cert files.
- `.env`, ключи, сертификаты и keyring-like paths не отправляются в Telegram.
- Link fetcher блокирует localhost, `.local`, private/reserved/non-global IP.
- Большие media/output файлы пропускаются по настроенным лимитам.

## Как вести этот файл

Когда меняются архитектура, модули, data layout, команды, тесты, переменные окружения
или safety-правила, обновляй этот файл в той же итерации. Не добавляй личную историю
чатов, runtime SQLite базы или логи в репозиторий.
