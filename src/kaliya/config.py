from __future__ import annotations

from dataclasses import dataclass
from os import environ
from pathlib import Path

from dotenv import load_dotenv

AI_PROVIDER_CODEX_CLI = "codex-cli"
AI_PROVIDER_OPENAI_API = "openai-api"
AI_PROVIDERS = {AI_PROVIDER_CODEX_CLI, AI_PROVIDER_OPENAI_API}
DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SYSTEM_PROMPT = (
    "You are GifRS AI Bot, a concise Telegram social and product assistant for GifRS. "
    "Reply in Russian by default unless the user asks for another language. "
    "Follow the persona and style from permanent Markdown memory when it is provided. "
    "Help write posts, announcements, prompt ideas, template descriptions, and release notes "
    "for Telegram, Threads, and X. When code, GitHub changes, or debugging details are relevant, "
    "translate them into clear product benefits for social posts. "
    "Be clear and practical. Do not print full secrets, tokens, passwords, "
    "private keys, or cookies in Telegram replies. "
    "Telegram formatting rules: do not show bare URLs in normal prose. "
    "When a link is useful, write it as [short natural label](https://example.com) "
    "and choose the label yourself. Show a raw URL only inside a fenced code block "
    "when the user explicitly asks to copy or see the full link. "
    "When you provide text that the user should copy, such as prompts, code, commands, "
    "or configs, put only the copyable content in a fenced code block. Do not use "
    "the language label `text`; use no label for plain prompts. To hide spoiler or "
    "sensitive non-secret text, wrap it as ||hidden text||. If the user asks for a "
    "phrase, prompt, rewrite, or any copyable text, keep surrounding commentary tiny: "
    "at most one short lead-in, then the copyable block, and no extra outro unless needed."
)


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    telegram_channel_id: str | None = None
    gifrs_api_base_url: str | None = None
    gifrs_bot_internal_token: str | None = None
    ai_provider: str = AI_PROVIDER_CODEX_CLI
    openai_api_key: str | None = None
    openai_model: str = "gpt-5.4-mini"
    codex_model: str | None = "gpt-5.5"
    codex_timeout_seconds: int = 0
    codex_search_enabled: bool = False
    allow_all_users: bool = False
    allowed_user_ids: frozenset[int] = frozenset()
    data_dir: Path = Path("data")
    memory_context_limit: int = 8
    markdown_memory_enabled: bool = True
    markdown_memory_dir: Path = Path("memory")
    markdown_memory_max_chars: int = 131_072
    kg_memory_enabled: bool = False
    kg_auto_save_enabled: bool = False
    kg_memory_max_context_chars: int = 8_000
    kg_memory_retrieval_top_k: int = 8
    kg_memory_graph_hops: int = 2
    kg_embeddings_enabled: bool = False
    kg_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    kg_embedding_device: str = "cpu"
    kg_embedding_auto_download: bool = True
    kg_embedding_batch_size: int = 16
    kg_model_cache_dir: Path = Path("data/models")
    kg_llm_extraction_enabled: bool = False
    kg_llm_extraction_min_confidence: float = 0.7
    kg_llm_extraction_uncertain_confidence: float = 0.55
    kg_llm_extraction_max_chars: int = 6_000
    max_media_bytes: int = 20 * 1024 * 1024
    link_fetch_enabled: bool = True
    link_fetch_timeout_seconds: int = 10
    link_fetch_max_bytes: int = 512 * 1024
    transcribe_enabled: bool = True
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    video_analysis_enabled: bool = True
    video_frame_interval_seconds: float = 0.5
    video_max_frames: int = 300
    video_chunk_seconds: int = 30
    video_ocr_enabled: bool = True
    video_ocr_langs: str = "rus+eng"
    video_cache_enabled: bool = True
    video_link_download_enabled: bool = True
    video_link_proxy: str = "socks5://127.0.0.1:1080"
    video_link_proxy_fallback_direct: bool = True
    video_link_retries: int = 3
    video_link_cookies_file: Path | None = None
    video_link_max_bytes: int = 100 * 1024 * 1024
    video_link_timeout_seconds: int = 120
    max_history_messages: int = 12
    reply_to_groups: bool = False
    autopost_enabled: bool = False
    autopost_interval_seconds: int = 3 * 60 * 60
    autopost_initial_delay_seconds: int = 0
    autopost_approval_timeout_seconds: int = 10 * 60
    autopost_timezone: str = "Asia/Tashkent"
    autopost_review_chat_id: int | None = None
    gifrs_site_job_timeout_seconds: int = 30 * 60
    gifrs_site_poll_seconds: int = 10
    workspace_edit_enabled: bool = True
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT
    workspace_edit_max_file_bytes: int = 1024 * 1024 * 1024
    generated_dir: Path = Path("generated")
    delete_confirmation_ttl_seconds: int = 0
    image_generation_enabled: bool = True
    image_model: str = "gpt-image-1.5"
    image_size: str = "1024x1024"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


def load_settings(env_file: str | None = ".env") -> Settings:
    if env_file is not None:
        load_dotenv(env_file)

    telegram_bot_token = environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    ai_provider = environ.get("KALIYA_AI_PROVIDER", AI_PROVIDER_CODEX_CLI).strip().lower()
    if ai_provider not in AI_PROVIDERS:
        joined = ", ".join(sorted(AI_PROVIDERS))
        raise RuntimeError(f"KALIYA_AI_PROVIDER must be one of: {joined}")

    openai_api_key = environ.get("OPENAI_API_KEY", "").strip() or None

    allow_all_users = _bool_env("KALIYA_ALLOW_ALL_USERS", False)
    allowed_user_ids = _int_set_env("KALIYA_ALLOWED_USER_IDS")

    missing = [name for name, value in (("TELEGRAM_BOT_TOKEN", telegram_bot_token),) if not value]
    if ai_provider == AI_PROVIDER_OPENAI_API and not openai_api_key:
        missing.append("OPENAI_API_KEY")
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(f"Missing required environment variable(s): {joined}")
    if not allowed_user_ids and not allow_all_users:
        raise RuntimeError(
            "KALIYA_ALLOWED_USER_IDS is required unless KALIYA_ALLOW_ALL_USERS=true."
        )

    data_dir = Path(environ.get("KALIYA_DATA_DIR", "data").strip() or "data")
    kg_model_cache_dir_value = environ.get("KALIYA_KG_MODEL_CACHE_DIR", "").strip()
    kg_model_cache_dir = (
        Path(kg_model_cache_dir_value) if kg_model_cache_dir_value else data_dir / "models"
    )

    return Settings(
        telegram_bot_token=telegram_bot_token,
        telegram_channel_id=environ.get("TELEGRAM_CHANNEL_ID", "").strip() or None,
        gifrs_api_base_url=environ.get("GIFRS_API_BASE_URL", "").strip() or None,
        gifrs_bot_internal_token=environ.get("GIFRS_BOT_INTERNAL_TOKEN", "").strip() or None,
        ai_provider=ai_provider,
        openai_api_key=openai_api_key,
        openai_model=environ.get("OPENAI_MODEL", "gpt-5.4-mini").strip() or "gpt-5.4-mini",
        codex_model=environ.get("KALIYA_CODEX_MODEL", "gpt-5.5").strip() or None,
        codex_timeout_seconds=_int_env("KALIYA_CODEX_TIMEOUT_SECONDS", 0, minimum=0),
        codex_search_enabled=_bool_env("KALIYA_CODEX_SEARCH_ENABLED", False),
        allow_all_users=allow_all_users,
        allowed_user_ids=allowed_user_ids,
        data_dir=data_dir,
        memory_context_limit=_int_env("KALIYA_MEMORY_CONTEXT_LIMIT", 8, minimum=0),
        markdown_memory_enabled=_bool_env("KALIYA_MARKDOWN_MEMORY_ENABLED", True),
        markdown_memory_dir=Path(
            environ.get("KALIYA_MARKDOWN_MEMORY_DIR", "memory").strip() or "memory"
        ),
        markdown_memory_max_chars=_int_env(
            "KALIYA_MARKDOWN_MEMORY_MAX_CHARS",
            131_072,
            minimum=0,
        ),
        kg_memory_enabled=_bool_env("KALIYA_KG_MEMORY_ENABLED", False),
        kg_auto_save_enabled=_bool_env("KALIYA_KG_AUTO_SAVE_ENABLED", False),
        kg_memory_max_context_chars=_int_env(
            "KALIYA_KG_MAX_CONTEXT_CHARS",
            8_000,
            minimum=1,
        ),
        kg_memory_retrieval_top_k=_int_env(
            "KALIYA_KG_RETRIEVAL_TOP_K",
            8,
            minimum=1,
        ),
        kg_memory_graph_hops=_int_env("KALIYA_KG_GRAPH_HOPS", 2, minimum=0),
        kg_embeddings_enabled=_bool_env("KALIYA_KG_EMBEDDINGS_ENABLED", False),
        kg_embedding_model=environ.get(
            "KALIYA_KG_EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ).strip()
        or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        kg_embedding_device=environ.get("KALIYA_KG_EMBEDDING_DEVICE", "cpu").strip()
        or "cpu",
        kg_embedding_auto_download=_bool_env("KALIYA_KG_EMBEDDING_AUTO_DOWNLOAD", True),
        kg_embedding_batch_size=_int_env("KALIYA_KG_EMBEDDING_BATCH_SIZE", 16, minimum=1),
        kg_model_cache_dir=kg_model_cache_dir,
        kg_llm_extraction_enabled=_bool_env("KALIYA_KG_LLM_EXTRACTION_ENABLED", False),
        kg_llm_extraction_min_confidence=_float_env(
            "KALIYA_KG_LLM_EXTRACTION_MIN_CONFIDENCE",
            0.7,
            minimum=0.0,
        ),
        kg_llm_extraction_uncertain_confidence=_float_env(
            "KALIYA_KG_LLM_EXTRACTION_UNCERTAIN_CONFIDENCE",
            0.55,
            minimum=0.0,
        ),
        kg_llm_extraction_max_chars=_int_env(
            "KALIYA_KG_LLM_EXTRACTION_MAX_CHARS",
            6_000,
            minimum=500,
        ),
        max_media_bytes=_int_env("KALIYA_MAX_MEDIA_BYTES", 20 * 1024 * 1024, minimum=0),
        link_fetch_enabled=_bool_env("KALIYA_LINK_FETCH_ENABLED", True),
        link_fetch_timeout_seconds=_int_env(
            "KALIYA_LINK_FETCH_TIMEOUT_SECONDS",
            10,
            minimum=1,
        ),
        link_fetch_max_bytes=_int_env(
            "KALIYA_LINK_FETCH_MAX_BYTES",
            512 * 1024,
            minimum=4096,
        ),
        transcribe_enabled=_bool_env("KALIYA_TRANSCRIBE_ENABLED", True),
        whisper_model=environ.get("KALIYA_WHISPER_MODEL", "base").strip() or "base",
        whisper_device=environ.get("KALIYA_WHISPER_DEVICE", "cpu").strip() or "cpu",
        whisper_compute_type=environ.get("KALIYA_WHISPER_COMPUTE_TYPE", "int8").strip() or "int8",
        video_analysis_enabled=_bool_env("KALIYA_VIDEO_ANALYSIS_ENABLED", True),
        video_frame_interval_seconds=_float_env(
            "KALIYA_VIDEO_FRAME_INTERVAL_SECONDS",
            0.5,
            minimum=0.1,
        ),
        video_max_frames=_int_env("KALIYA_VIDEO_MAX_FRAMES", 300, minimum=0),
        video_chunk_seconds=_int_env("KALIYA_VIDEO_CHUNK_SECONDS", 30, minimum=1),
        video_ocr_enabled=_bool_env("KALIYA_VIDEO_OCR_ENABLED", True),
        video_ocr_langs=environ.get("KALIYA_VIDEO_OCR_LANGS", "rus+eng").strip()
        or "rus+eng",
        video_cache_enabled=_bool_env("KALIYA_VIDEO_CACHE_ENABLED", True),
        video_link_download_enabled=_bool_env("KALIYA_VIDEO_LINK_DOWNLOAD_ENABLED", True),
        video_link_proxy=environ.get(
            "KALIYA_VIDEO_LINK_PROXY",
            "socks5://127.0.0.1:1080",
        ).strip(),
        video_link_proxy_fallback_direct=_bool_env(
            "KALIYA_VIDEO_LINK_PROXY_FALLBACK_DIRECT",
            True,
        ),
        video_link_retries=_int_env("KALIYA_VIDEO_LINK_RETRIES", 3, minimum=0),
        video_link_cookies_file=_optional_path_env("KALIYA_VIDEO_LINK_COOKIES_FILE"),
        video_link_max_bytes=_int_env(
            "KALIYA_VIDEO_LINK_MAX_BYTES",
            100 * 1024 * 1024,
            minimum=1024 * 1024,
        ),
        video_link_timeout_seconds=_int_env(
            "KALIYA_VIDEO_LINK_TIMEOUT_SECONDS",
            120,
            minimum=10,
        ),
        max_history_messages=_int_env("KALIYA_MAX_HISTORY_MESSAGES", 12, minimum=0),
        reply_to_groups=_bool_env("KALIYA_REPLY_TO_GROUPS", False),
        autopost_enabled=_bool_env("KALIYA_AUTOPOST_ENABLED", False),
        autopost_interval_seconds=_int_env(
            "KALIYA_AUTOPOST_INTERVAL_SECONDS",
            3 * 60 * 60,
            minimum=60,
        ),
        autopost_initial_delay_seconds=_int_env(
            "KALIYA_AUTOPOST_INITIAL_DELAY_SECONDS",
            0,
            minimum=0,
        ),
        autopost_approval_timeout_seconds=_int_env(
            "KALIYA_AUTOPOST_APPROVAL_TIMEOUT_SECONDS",
            10 * 60,
            minimum=1,
        ),
        autopost_timezone=environ.get("KALIYA_AUTOPOST_TIMEZONE", "Asia/Tashkent").strip()
        or "Asia/Tashkent",
        autopost_review_chat_id=_optional_int_env("KALIYA_AUTOPOST_REVIEW_CHAT_ID"),
        gifrs_site_job_timeout_seconds=_int_env(
            "KALIYA_GIFRS_SITE_JOB_TIMEOUT_SECONDS",
            30 * 60,
            minimum=1,
        ),
        gifrs_site_poll_seconds=_int_env("KALIYA_GIFRS_SITE_POLL_SECONDS", 10, minimum=1),
        workspace_edit_enabled=_bool_env("KALIYA_WORKSPACE_EDIT_ENABLED", True),
        workspace_root=Path(
            environ.get("KALIYA_WORKSPACE_ROOT", str(DEFAULT_WORKSPACE_ROOT)).strip()
            or str(DEFAULT_WORKSPACE_ROOT)
        ),
        workspace_edit_max_file_bytes=_int_env(
            "KALIYA_WORKSPACE_EDIT_MAX_FILE_BYTES",
            1024 * 1024 * 1024,
            minimum=1024,
        ),
        generated_dir=Path(environ.get("KALIYA_GENERATED_DIR", "generated").strip() or "generated"),
        delete_confirmation_ttl_seconds=_int_env(
            "KALIYA_DELETE_CONFIRMATION_TTL_SECONDS",
            0,
            minimum=0,
        ),
        image_generation_enabled=_bool_env("KALIYA_IMAGE_GENERATION_ENABLED", True),
        image_model=environ.get("KALIYA_IMAGE_MODEL", "gpt-image-1.5").strip()
        or "gpt-image-1.5",
        image_size=environ.get("KALIYA_IMAGE_SIZE", "1024x1024").strip() or "1024x1024",
        system_prompt=environ.get("KALIYA_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT).strip()
        or DEFAULT_SYSTEM_PROMPT,
    )


def _bool_env(name: str, default: bool) -> bool:
    value = environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise RuntimeError(f"{name} must be true or false")


def _int_env(name: str, default: int, *, minimum: int) -> int:
    value = environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if parsed < minimum:
        raise RuntimeError(f"{name} must be >= {minimum}")
    return parsed


def _float_env(name: str, default: float, *, minimum: float) -> float:
    value = environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if parsed < minimum:
        raise RuntimeError(f"{name} must be >= {minimum}")
    return parsed


def _optional_path_env(name: str) -> Path | None:
    value = environ.get(name, "").strip()
    return Path(value) if value else None


def _optional_int_env(name: str) -> int | None:
    value = environ.get(name, "").strip()
    if not value:
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    return parsed


def _int_set_env(name: str) -> frozenset[int]:
    value = environ.get(name, "").strip()
    if not value:
        return frozenset()

    result: set[int] = set()
    for part in value.split(","):
        item = part.strip()
        if not item:
            continue
        try:
            parsed = int(item)
        except ValueError as exc:
            raise RuntimeError(f"{name} must contain only integer IDs") from exc
        if parsed <= 0:
            raise RuntimeError(f"{name} must contain only positive integer IDs")
        result.add(parsed)
    return frozenset(result)
