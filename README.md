# GifRS AI Bot

GifRS AI Bot is a copied starter for the future GifRS social posting assistant. For now it keeps the original Telegram bot internals and can answer through local Codex CLI auth or through the OpenAI Responses API.

## Память проекта для Codex и ИИ-агентов

Перед изменением этого репозитория всегда читать:

- `PROJECT.md` - архитектура, карта файлов, runtime-flow, safety-правила.
- `UPDATE_PLAN.md` - текущий план большого обновления памяти GifRS AI Bot, если работа касается
  Knowledge Graph, RAG, embeddings, autosave или старых SQL-чатов.

`PROJECT_HISTORY.md`, runtime SQLite базы, logs и Markdown-memory из исходной Kaliya-копии
намеренно не перенесены, чтобы не тащить историю чатов и личное состояние.

После каждого значимого изменения обновлять эти файлы в той же итерации:

- обновлять `PROJECT.md`, если меняются архитектура, файлы, data layout, config, команды,
  тесты или safety-правила;
- писать точные даты и изменённые файлы;
- не записывать секреты, токены, приватные ключи, cookie и личное содержимое чатов.

## Setup

1. Create a Telegram bot token with BotFather.
2. Put credentials in `.env`.

Use the local Codex account that is already logged in on this machine:

```env
TELEGRAM_BOT_TOKEN=123456789:telegram-token
TELEGRAM_CHANNEL_ID=@your_channel
GIFRS_API_BASE_URL=https://gifrs.uz
GIFRS_BOT_INTERNAL_TOKEN=bot-internal-token
KALIYA_AI_PROVIDER=codex-cli
KALIYA_CODEX_MODEL=gpt-5.5
KALIYA_CODEX_TIMEOUT_SECONDS=0
KALIYA_CODEX_SEARCH_ENABLED=true
KALIYA_ALLOW_ALL_USERS=false
KALIYA_ALLOWED_USER_IDS=123456789
KALIYA_DATA_DIR=data
KALIYA_MEMORY_CONTEXT_LIMIT=8
KALIYA_MARKDOWN_MEMORY_ENABLED=true
KALIYA_MARKDOWN_MEMORY_DIR=memory
KALIYA_MARKDOWN_MEMORY_MAX_CHARS=131072
KALIYA_KG_MEMORY_ENABLED=false
KALIYA_KG_AUTO_SAVE_ENABLED=false
KALIYA_KG_MAX_CONTEXT_CHARS=8000
KALIYA_KG_RETRIEVAL_TOP_K=8
KALIYA_KG_GRAPH_HOPS=2
KALIYA_KG_EMBEDDINGS_ENABLED=false
KALIYA_KG_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
KALIYA_KG_EMBEDDING_DEVICE=cpu
KALIYA_KG_EMBEDDING_AUTO_DOWNLOAD=true
KALIYA_KG_EMBEDDING_BATCH_SIZE=16
KALIYA_KG_MODEL_CACHE_DIR=data/models
KALIYA_KG_LLM_EXTRACTION_ENABLED=false
KALIYA_KG_LLM_EXTRACTION_MIN_CONFIDENCE=0.7
KALIYA_KG_LLM_EXTRACTION_UNCERTAIN_CONFIDENCE=0.55
KALIYA_KG_LLM_EXTRACTION_MAX_CHARS=6000
KALIYA_MAX_MEDIA_BYTES=20971520
KALIYA_LINK_FETCH_ENABLED=false
KALIYA_LINK_FETCH_TIMEOUT_SECONDS=10
KALIYA_LINK_FETCH_MAX_BYTES=524288
KALIYA_TRANSCRIBE_ENABLED=true
KALIYA_WHISPER_MODEL=base
KALIYA_WHISPER_DEVICE=cpu
KALIYA_WHISPER_COMPUTE_TYPE=int8
KALIYA_VIDEO_ANALYSIS_ENABLED=true
KALIYA_VIDEO_FRAME_INTERVAL_SECONDS=0.5
KALIYA_VIDEO_MAX_FRAMES=300
KALIYA_VIDEO_CHUNK_SECONDS=30
KALIYA_VIDEO_OCR_ENABLED=true
KALIYA_VIDEO_OCR_LANGS=rus+eng
KALIYA_VIDEO_CACHE_ENABLED=true
KALIYA_VIDEO_LINK_DOWNLOAD_ENABLED=true
KALIYA_VIDEO_LINK_PROXY=socks5://127.0.0.1:1080
KALIYA_VIDEO_LINK_PROXY_FALLBACK_DIRECT=true
KALIYA_VIDEO_LINK_RETRIES=3
KALIYA_VIDEO_LINK_COOKIES_FILE=
KALIYA_VIDEO_LINK_MAX_BYTES=104857600
KALIYA_VIDEO_LINK_TIMEOUT_SECONDS=120
KALIYA_MAX_HISTORY_MESSAGES=12
KALIYA_REPLY_TO_GROUPS=false
KALIYA_AUTOPOST_ENABLED=true
KALIYA_AUTOPOST_INTERVAL_SECONDS=10800
KALIYA_AUTOPOST_INITIAL_DELAY_SECONDS=0
KALIYA_AUTOPOST_APPROVAL_TIMEOUT_SECONDS=600
KALIYA_AUTOPOST_TIMEZONE=Asia/Tashkent
KALIYA_AUTOPOST_REVIEW_CHAT_ID=
KALIYA_GIFRS_SITE_JOB_TIMEOUT_SECONDS=1800
KALIYA_GIFRS_SITE_POLL_SECONDS=10
KALIYA_WORKSPACE_EDIT_ENABLED=true
KALIYA_WORKSPACE_ROOT=/path/to/gifrs-ai-bot
KALIYA_WORKSPACE_EDIT_MAX_FILE_BYTES=1073741824
KALIYA_GENERATED_DIR=generated
KALIYA_DELETE_CONFIRMATION_TTL_SECONDS=0
KALIYA_IMAGE_GENERATION_ENABLED=true
KALIYA_IMAGE_MODEL=gpt-image-1.5
KALIYA_IMAGE_SIZE=1024x1024
```

Or use a separate OpenAI API key:

```env
TELEGRAM_BOT_TOKEN=123456789:telegram-token
TELEGRAM_CHANNEL_ID=@your_channel
GIFRS_API_BASE_URL=https://gifrs.uz
GIFRS_BOT_INTERNAL_TOKEN=bot-internal-token
KALIYA_AI_PROVIDER=openai-api
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-5.4-mini
KALIYA_ALLOW_ALL_USERS=false
KALIYA_ALLOWED_USER_IDS=123456789
KALIYA_IMAGE_GENERATION_ENABLED=true
KALIYA_IMAGE_MODEL=gpt-image-1.5
KALIYA_IMAGE_SIZE=1024x1024
KALIYA_MAX_HISTORY_MESSAGES=12
KALIYA_REPLY_TO_GROUPS=false
KALIYA_AUTOPOST_ENABLED=true
KALIYA_AUTOPOST_INTERVAL_SECONDS=10800
KALIYA_AUTOPOST_INITIAL_DELAY_SECONDS=0
KALIYA_AUTOPOST_APPROVAL_TIMEOUT_SECONDS=600
KALIYA_AUTOPOST_TIMEZONE=Asia/Tashkent
KALIYA_AUTOPOST_REVIEW_CHAT_ID=
KALIYA_GIFRS_SITE_JOB_TIMEOUT_SECONDS=1800
KALIYA_GIFRS_SITE_POLL_SECONDS=10
```

3. Install and run:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
gifrs-ai-bot
```

For local vector KG retrieval, install the optional memory extra:

```bash
pip install -e ".[dev,memory]"
```

You can also run it with:

```bash
python -m kaliya
```

### Access guard

`KALIYA_ALLOWED_USER_IDS` is required by default. The bot refuses to start with an
empty whitelist unless `KALIYA_ALLOW_ALL_USERS=true` is set explicitly.

Keep `KALIYA_ALLOW_ALL_USERS=false` for the private GifRS bot and put the owner
Telegram numeric IDs in `KALIYA_ALLOWED_USER_IDS`, comma-separated.

### Arch user-service

This repository includes an Arch/Linux user-service template for this machine:
`deploy/systemd/gifrs-ai-bot.service`.

Install and start it for user `arch`:

```bash
mkdir -p ~/.config/systemd/user
cp deploy/systemd/gifrs-ai-bot.service ~/.config/systemd/user/gifrs-ai-bot.service
systemctl --user daemon-reload
systemctl --user enable --now gifrs-ai-bot
systemctl --user status --no-pager gifrs-ai-bot
journalctl --user -u gifrs-ai-bot -f
```

To keep the user-service running after reboot without an interactive login:

```bash
sudo loginctl enable-linger arch
```

The checked-in unit uses `%h/projects/gifrs-ai-bot` as a template path. Copy the
file and adjust `WorkingDirectory`, `EnvironmentFile`, `ExecStart`, and `PATH`
for the target machine.

## Commands

- `/start` - greet the user.
- `/help` - show command list.
- `/reset` - clear memory for the current chat.
- `/model` - show the configured AI provider and model.
- `/autopost status` - show automatic posting status and queue size.
- `/autopost add URL | caption` - add a site screenshot post to the automatic queue.
- `/autopost add text` - add a text-only post to the automatic queue.
- `/autopost now` - prepare the next queued automatic post preview immediately.
- `/memory [important|idea]` - show saved permanent memory.
- `/memory search text` - search the new local KG memory index.
- `/memory graph text` - show Knowledge Graph entities and relations around a topic.
- `/memory inspect [type] id` - inspect memory/source/evidence details.
- `/memory forget [type] id` - soft-delete/reject a memory item by id.
- `/memory forget topic text` - list safe forget candidates for a topic without changing memory.
- `/memory review` - list uncertain graph facts for owner review.
- `/memory confirm relation id` - mark an uncertain relation as active.
- `/memory maintenance` - show KG memory health/maintenance report.
- `/memory stats` - show new KG memory source/chunk/entity/relation counts.
- `/memory rebuild` - rebuild the new KG memory index from Markdown and SQLite.
- `/memory rebuild embeddings` - rebuild the KG index and force local vector embeddings.
- `/memory export graph [json|dot]` - export the local Knowledge Graph memory.
- `/remember important text` - save an important fact.
- `/remember idea text` - save an idea.
- `/important text` - shortcut for important memory.
- `/idea text` - shortcut for idea memory.

## Notes

- The bot keeps short chat history in memory. Restarting the process clears it.
- All incoming messages, bot replies, attachments, and permanent memories are saved in SQLite under `data/`.
- If `KALIYA_AUTOPOST_ENABLED=true`, GifRS AI Bot checks `data/autopost_queue.json`
  every `KALIYA_AUTOPOST_INTERVAL_SECONDS` seconds (`10800` = 3 hours). It sends a
  preview to `KALIYA_AUTOPOST_REVIEW_CHAT_ID` or the first `KALIYA_ALLOWED_USER_IDS`
  entry. If the owner does not answer within `KALIYA_AUTOPOST_APPROVAL_TIMEOUT_SECONDS`
  (`600` = 10 minutes), the bot publishes automatically to `TELEGRAM_CHANNEL_ID`.
- Autopost queue items can be text-only or site posts:
  `{"caption": "post text"}` or `{"url": "https://demo.gifrs.uz/", "caption": "post text"}`.
  `caption` can be omitted if `prompt` is provided; then GifRS AI Bot generates the caption
  through the configured AI backend before posting.
- Natural owner messages that look like GifRS news or updates are saved as `kind=news`
  queue items without requiring `/autopost add`; queued news always wins over generated
  holiday/evergreen mini-sites.
- If the queue is empty, the bot asks Codex/web search for a suitable global holiday for
  the current `KALIYA_AUTOPOST_TIMEZONE` date. Weak, controversial, or already-posted
  holiday keys are skipped. If no suitable holiday exists, the bot creates an evergreen
  GifRS mini-site.
- Generated mini-sites are created only at the scheduled slot through the GifRS internal API
  (`GIFRS_API_BASE_URL` + `GIFRS_BOT_INTERNAL_TOKEN`), then published and posted with a link.
- Owner replies to a pending preview can approve, cancel, or request caption edits. In v1,
  preview edits only regenerate the Telegram caption; the mini-site itself is not regenerated.
- Autopost writes `data/autopost_state.json` and `data/autopost_history.json` after attempts.
- Human-editable memory lives in `memory/*.md`. GifRS AI Bot reads these files before every answer.
- Edit `memory/persona.md` to tune speaking style, `memory/user.md` for facts about you, `memory/projects.md` for project context, and `memory/conversation.md` for long-term notes.
- GifRS AI Bot can update `memory/*.md` directly through Codex when the owner introduces themselves, gives profile facts, or asks to change her style.
- Saved ideas and important things are also appended to `memory/ideas.md` and `memory/important.md`.
- If `KALIYA_WORKSPACE_EDIT_ENABLED=true`, GifRS AI Bot can create, download, convert, package, send, and modify files under `KALIYA_WORKSPACE_ROOT`.
- New workspace results go to `KALIYA_GENERATED_DIR` (`generated/` by default) unless the user asks for another path inside the workspace.
- Workspace edits happen in a temporary mirror and only changed/new files are synced back; deletions are not synced.
- Runtime data under `data/` and logs under `logs/` are excluded from direct workspace mirrors and sync.
- Delete requests are not passed to Codex. GifRS AI Bot validates paths herself, asks for `да` or `да удалить`, and deletes only after confirmation in the same chat. `KALIYA_DELETE_CONFIRMATION_TTL_SECONDS=0` disables expiry; any other message still cancels the pending delete.
- Deleting `.git`, `.venv`, `.env*`, `data/`, `logs/`, key/cert files, and anything outside the workspace is blocked.
- If `KALIYA_IMAGE_GENERATION_ENABLED=true` and `OPENAI_API_KEY` is set, GifRS AI Bot can generate or edit images through OpenAI Images API with `KALIYA_IMAGE_MODEL` (`gpt-image-1.5` by default), save PNG files under `generated/images/`, and send them in Telegram.
- OpenAI Images integration follows the official Images API docs: https://platform.openai.com/docs/api-reference/images/generate and https://platform.openai.com/docs/guides/image-generation.
- In `codex-cli` mode, `KALIYA_CODEX_SEARCH_ENABLED=true` lets Codex use live web search.
- If `KALIYA_LINK_FETCH_ENABLED=true`, GifRS AI Bot fetches HTTP/HTTPS pages itself with size and timeout limits before asking Codex.
- Voice/audio messages are transcribed locally with faster-whisper.
- Video files are analyzed by transcribing full audio with timestamps, sampling frames every
  `KALIYA_VIDEO_FRAME_INTERVAL_SECONDS` up to `KALIYA_VIDEO_MAX_FRAMES`, and running OCR
  through Tesseract when `KALIYA_VIDEO_OCR_ENABLED=true`.
- Long videos are grouped into `KALIYA_VIDEO_CHUNK_SECONDS` chunks in the analysis context.
- Video analysis is cached under `data/analysis/cache/` when `KALIYA_VIDEO_CACHE_ENABLED=true`.
- If a video or supported video link is shared without an explicit analysis request, GifRS AI Bot
  answers warmly and briefly like a close person instead of producing a dry report.
- YouTube, YouTube Shorts, Instagram Reels/video links, and Instagram `/p/...` photo posts are
  downloaded with `yt-dlp` when public. Photo posts, including posts with music, are attached as
  visual context instead of being forced through video-only format selection.
- `KALIYA_VIDEO_LINK_PROXY=socks5://127.0.0.1:1080` makes `yt-dlp` try a local SOCKS proxy first;
  that proxy must be running separately. If it fails, `KALIYA_VIDEO_LINK_PROXY_FALLBACK_DIRECT=true`
  lets GifRS AI Bot retry without proxy.
- `KALIYA_VIDEO_LINK_COOKIES_FILE` can point to a Netscape cookies file for `yt-dlp`; keep it secret
  and never send cookie contents in Telegram.
- Permanent memory is saved explicitly for `/idea`, `/important`, `идея:`, `важно:`, `запомни:`; other links/media are saved only if Codex decides they are worth remembering.
- `UPDATE_PLAN.md` describes the Knowledge Graph memory rollout: graph tables, source/chunk
  indexing, local vectors, hybrid retrieval, autosave, graph export, and migration of old chats.
- The first local KG foundation modules are `memory_schema.py`, `memory_index.py`, and
  `knowledge_graph.py`; `vector_memory.py` adds local vector storage/search foundation,
  `memory_retriever.py` combines FTS, vector, and graph recall, and `memory_system.py`
  exposes rebuild/stats/context/autosave facade. `memory_extractor.py` adds the first
  rule-based graph autosave layer.
- KG memory owner commands are available under `/memory search`, `/memory stats`,
  `/memory graph`, `/memory inspect`, `/memory forget`, `/memory review`,
  `/memory confirm`, `/memory maintenance`, `/memory rebuild`, and `/memory export graph`.
- `/memory inspect #id` inspects a saved legacy memory. Explicit forms include
  `/memory inspect relation 1`, `entity 1`, `chunk 1`, `source 1`, `episode 1`,
  and `message 1`. Inspect output uses short excerpts and redacts obvious token/password/API-key
  patterns.
- `/memory forget #id` marks a legacy saved memory as `rejected`; `/memory forget relation 1`
  marks a graph relation as `rejected`. This is a soft forget: source/evidence remains available
  for audit through `/memory inspect`.
- `/memory forget topic text` lists matching active graph relations and evidence first; it does
  not change memory until the owner chooses a concrete id.
- `/memory maintenance` reports graph health: missing evidence, duplicate aliases,
  duplicate relation groups, chunks without embeddings, sources without chunks, and uncertain
  facts that need review. It is read-only.
- `/memory review` lists `uncertain` graph facts. Use `/memory confirm relation 1`
  to mark a fact as `active`, or `/memory forget relation 1` to reject it.
- If `KALIYA_KG_MEMORY_ENABLED=true`, normal replies use KG hybrid retrieval for the current
  query and keep old Markdown/SQLite memory as fallback context.
- If both `KALIYA_KG_MEMORY_ENABLED=true` and `KALIYA_KG_AUTO_SAVE_ENABLED=true`, normal
  text/media turns are automatically observed into the local KG foundation.
- `KALIYA_KG_MAX_CONTEXT_CHARS`, `KALIYA_KG_RETRIEVAL_TOP_K`, and `KALIYA_KG_GRAPH_HOPS`
  control retrieved context size, chunk count, and graph traversal depth.
- If `KALIYA_KG_EMBEDDINGS_ENABLED=true`, GifRS AI Bot uses local Sentence Transformers embeddings
  for hybrid FTS + vector retrieval. Model files are cached under `KALIYA_KG_MODEL_CACHE_DIR`
  (`data/models` by default).
- `KALIYA_KG_EMBEDDING_AUTO_DOWNLOAD=true` lets Sentence Transformers download the configured
  model on first real embedding use; startup itself does not download the model.
- If `KALIYA_KG_LLM_EXTRACTION_ENABLED=true`, autosave adds an LLM-assisted graph extractor
  after the rule-based extractor. It asks the current AI backend for strict JSON entities and
  relations, filters by confidence and secret-like values, keeps low-confidence facts as
  `uncertain`, and falls back to rule-based extraction if the LLM extraction fails.
- Secret-like memory text is kept only as local source/episode audit data: KG autosave/rebuild
  skips retrievable chunks for obvious tokens, API keys, cookies, passwords, private keys, and
  similar values. Retrieved memory context redacts obvious secrets before it can enter prompts.
- In group chats, by default GifRS AI Bot answers only when mentioned or replied to. Set `KALIYA_REPLY_TO_GROUPS=true` to answer every text message in groups.
- `codex-cli` mode uses read-only `codex exec` for normal answers and workspace-write in a temporary mirror for file-changing requests.
- `KALIYA_CODEX_TIMEOUT_SECONDS=0` disables the Codex CLI wait timeout.
- GifRS AI Bot renders AI answers and channel posts with safe Telegram HTML. Markdown links
  like `[label](https://example.com)` become clickable Telegram text; accidental bare URLs
  in normal prose are hidden behind a generic link label. Raw URLs should be shown only in
  fenced code blocks when the owner explicitly asks to copy or see the full link.
- Fenced code blocks become copyable Telegram code blocks, `||hidden||` becomes spoiler text,
  and Markdown bold/inline code are converted before sending.
- `KALIYA_ALLOWED_USER_IDS` is a comma-separated whitelist of Telegram user IDs. It is required unless `KALIYA_ALLOW_ALL_USERS=true` is set explicitly.
- For stronger OpenAI API coding answers, set `OPENAI_MODEL=gpt-5.5`. For lower cost and latency, keep `gpt-5.4-mini`.
