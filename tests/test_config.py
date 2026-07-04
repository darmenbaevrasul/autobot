from __future__ import annotations

import pytest

from kaliya.config import load_settings


def test_load_settings_requires_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("KALIYA_AI_PROVIDER", raising=False)

    with pytest.raises(RuntimeError, match="TELEGRAM_BOT_TOKEN"):
        load_settings(env_file=None)


def test_load_settings_reads_expected_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-token")
    monkeypatch.setenv("KALIYA_AI_PROVIDER", "openai-api")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.5")
    monkeypatch.setenv("KALIYA_CODEX_TIMEOUT_SECONDS", "0")
    monkeypatch.setenv("KALIYA_MAX_HISTORY_MESSAGES", "4")
    monkeypatch.setenv("KALIYA_REPLY_TO_GROUPS", "yes")
    monkeypatch.setenv("KALIYA_AUTOPOST_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_AUTOPOST_INTERVAL_SECONDS", "10800")
    monkeypatch.setenv("KALIYA_AUTOPOST_INITIAL_DELAY_SECONDS", "15")
    monkeypatch.setenv("KALIYA_AUTOPOST_APPROVAL_TIMEOUT_SECONDS", "600")
    monkeypatch.setenv("KALIYA_AUTOPOST_TIMEZONE", "Asia/Tashkent")
    monkeypatch.setenv("KALIYA_AUTOPOST_REVIEW_CHAT_ID", "123456789")
    monkeypatch.setenv("GIFRS_API_BASE_URL", "https://gifrs.uz")
    monkeypatch.setenv("GIFRS_BOT_INTERNAL_TOKEN", "bot-secret")
    monkeypatch.setenv("KALIYA_GIFRS_SITE_JOB_TIMEOUT_SECONDS", "1800")
    monkeypatch.setenv("KALIYA_GIFRS_SITE_POLL_SECONDS", "10")
    monkeypatch.setenv("KALIYA_ALLOWED_USER_IDS", "123456789, 42")
    monkeypatch.setenv("KALIYA_CODEX_SEARCH_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_LINK_FETCH_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_LINK_FETCH_TIMEOUT_SECONDS", "7")
    monkeypatch.setenv("KALIYA_LINK_FETCH_MAX_BYTES", "8192")
    monkeypatch.setenv("KALIYA_MARKDOWN_MEMORY_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_MARKDOWN_MEMORY_DIR", "memory-test")
    monkeypatch.setenv("KALIYA_MARKDOWN_MEMORY_MAX_CHARS", "12000")
    monkeypatch.setenv("KALIYA_KG_MEMORY_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_KG_AUTO_SAVE_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_KG_MAX_CONTEXT_CHARS", "7000")
    monkeypatch.setenv("KALIYA_KG_RETRIEVAL_TOP_K", "12")
    monkeypatch.setenv("KALIYA_KG_GRAPH_HOPS", "3")
    monkeypatch.setenv("KALIYA_KG_EMBEDDINGS_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_KG_EMBEDDING_MODEL", "test-embedding-model")
    monkeypatch.setenv("KALIYA_KG_EMBEDDING_DEVICE", "cuda")
    monkeypatch.setenv("KALIYA_KG_EMBEDDING_AUTO_DOWNLOAD", "no")
    monkeypatch.setenv("KALIYA_KG_EMBEDDING_BATCH_SIZE", "5")
    monkeypatch.setenv("KALIYA_KG_MODEL_CACHE_DIR", "/tmp/kaliya-models")
    monkeypatch.setenv("KALIYA_KG_LLM_EXTRACTION_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_KG_LLM_EXTRACTION_MIN_CONFIDENCE", "0.8")
    monkeypatch.setenv("KALIYA_KG_LLM_EXTRACTION_UNCERTAIN_CONFIDENCE", "0.6")
    monkeypatch.setenv("KALIYA_KG_LLM_EXTRACTION_MAX_CHARS", "7000")
    monkeypatch.setenv("KALIYA_VIDEO_FRAME_INTERVAL_SECONDS", "0.5")
    monkeypatch.setenv("KALIYA_VIDEO_MAX_FRAMES", "300")
    monkeypatch.setenv("KALIYA_VIDEO_CHUNK_SECONDS", "30")
    monkeypatch.setenv("KALIYA_VIDEO_OCR_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_VIDEO_OCR_LANGS", "rus+eng")
    monkeypatch.setenv("KALIYA_VIDEO_CACHE_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_VIDEO_LINK_PROXY", "socks5://127.0.0.1:1080")
    monkeypatch.setenv("KALIYA_VIDEO_LINK_PROXY_FALLBACK_DIRECT", "yes")
    monkeypatch.setenv("KALIYA_VIDEO_LINK_RETRIES", "3")
    monkeypatch.setenv("KALIYA_VIDEO_LINK_COOKIES_FILE", "/tmp/video-cookies.txt")
    monkeypatch.setenv("KALIYA_WORKSPACE_EDIT_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_WORKSPACE_ROOT", "/tmp/kaliya-workspace")
    monkeypatch.setenv("KALIYA_WORKSPACE_EDIT_MAX_FILE_BYTES", "4096")
    monkeypatch.setenv("KALIYA_GENERATED_DIR", "generated-test")
    monkeypatch.setenv("KALIYA_DELETE_CONFIRMATION_TTL_SECONDS", "0")
    monkeypatch.setenv("KALIYA_IMAGE_GENERATION_ENABLED", "yes")
    monkeypatch.setenv("KALIYA_IMAGE_MODEL", "gpt-image-1.5")
    monkeypatch.setenv("KALIYA_IMAGE_SIZE", "1024x1024")

    settings = load_settings(env_file=None)

    assert settings.telegram_bot_token == "telegram-token"
    assert settings.ai_provider == "openai-api"
    assert settings.openai_api_key == "openai-key"
    assert settings.openai_model == "gpt-5.5"
    assert settings.codex_timeout_seconds == 0
    assert settings.codex_search_enabled is True
    assert settings.allow_all_users is False
    assert settings.allowed_user_ids == frozenset({123456789, 42})
    assert settings.link_fetch_enabled is True
    assert settings.link_fetch_timeout_seconds == 7
    assert settings.link_fetch_max_bytes == 8192
    assert settings.markdown_memory_enabled is True
    assert settings.markdown_memory_dir.name == "memory-test"
    assert settings.markdown_memory_max_chars == 12000
    assert settings.kg_memory_enabled is True
    assert settings.kg_auto_save_enabled is True
    assert settings.kg_memory_max_context_chars == 7000
    assert settings.kg_memory_retrieval_top_k == 12
    assert settings.kg_memory_graph_hops == 3
    assert settings.kg_embeddings_enabled is True
    assert settings.kg_embedding_model == "test-embedding-model"
    assert settings.kg_embedding_device == "cuda"
    assert settings.kg_embedding_auto_download is False
    assert settings.kg_embedding_batch_size == 5
    assert str(settings.kg_model_cache_dir) == "/tmp/kaliya-models"
    assert settings.kg_llm_extraction_enabled is True
    assert settings.kg_llm_extraction_min_confidence == 0.8
    assert settings.kg_llm_extraction_uncertain_confidence == 0.6
    assert settings.kg_llm_extraction_max_chars == 7000
    assert settings.video_frame_interval_seconds == 0.5
    assert settings.video_max_frames == 300
    assert settings.video_chunk_seconds == 30
    assert settings.video_ocr_enabled is True
    assert settings.video_ocr_langs == "rus+eng"
    assert settings.video_cache_enabled is True
    assert settings.video_link_proxy == "socks5://127.0.0.1:1080"
    assert settings.video_link_proxy_fallback_direct is True
    assert settings.video_link_retries == 3
    assert str(settings.video_link_cookies_file) == "/tmp/video-cookies.txt"
    assert settings.workspace_edit_enabled is True
    assert str(settings.workspace_root) == "/tmp/kaliya-workspace"
    assert settings.workspace_edit_max_file_bytes == 4096
    assert settings.generated_dir.name == "generated-test"
    assert settings.delete_confirmation_ttl_seconds == 0
    assert settings.image_generation_enabled is True
    assert settings.image_model == "gpt-image-1.5"
    assert settings.image_size == "1024x1024"
    assert settings.max_history_messages == 4
    assert settings.reply_to_groups is True
    assert settings.autopost_enabled is True
    assert settings.autopost_interval_seconds == 10800
    assert settings.autopost_initial_delay_seconds == 15
    assert settings.autopost_approval_timeout_seconds == 600
    assert settings.autopost_timezone == "Asia/Tashkent"
    assert settings.autopost_review_chat_id == 123456789
    assert settings.gifrs_api_base_url == "https://gifrs.uz"
    assert settings.gifrs_bot_internal_token == "bot-secret"
    assert settings.gifrs_site_job_timeout_seconds == 1800
    assert settings.gifrs_site_poll_seconds == 10


def test_load_settings_codex_cli_does_not_require_openai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-token")
    monkeypatch.setenv("KALIYA_AI_PROVIDER", "codex-cli")
    monkeypatch.setenv("KALIYA_ALLOWED_USER_IDS", "123456789")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    settings = load_settings(env_file=None)

    assert settings.ai_provider == "codex-cli"
    assert settings.openai_api_key is None


def test_load_settings_requires_whitelist_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-token")
    monkeypatch.setenv("KALIYA_AI_PROVIDER", "codex-cli")
    monkeypatch.delenv("KALIYA_ALLOWED_USER_IDS", raising=False)
    monkeypatch.delenv("KALIYA_ALLOW_ALL_USERS", raising=False)

    with pytest.raises(RuntimeError, match="KALIYA_ALLOWED_USER_IDS"):
        load_settings(env_file=None)


def test_load_settings_allow_all_users_is_explicit_escape_hatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-token")
    monkeypatch.setenv("KALIYA_AI_PROVIDER", "codex-cli")
    monkeypatch.setenv("KALIYA_ALLOW_ALL_USERS", "true")
    monkeypatch.delenv("KALIYA_ALLOWED_USER_IDS", raising=False)

    settings = load_settings(env_file=None)

    assert settings.allow_all_users is True
    assert settings.allowed_user_ids == frozenset()


def test_kg_model_cache_dir_defaults_under_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "telegram-token")
    monkeypatch.setenv("KALIYA_AI_PROVIDER", "codex-cli")
    monkeypatch.setenv("KALIYA_ALLOWED_USER_IDS", "123456789")
    monkeypatch.setenv("KALIYA_DATA_DIR", "/tmp/kaliya-data")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("KALIYA_KG_MODEL_CACHE_DIR", raising=False)

    settings = load_settings(env_file=None)

    assert str(settings.kg_model_cache_dir) == "/tmp/kaliya-data/models"
