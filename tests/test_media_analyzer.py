from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from kaliya.config import Settings
from kaliya.media_analyzer import (
    CACHE_VERSION,
    OCRResult,
    TranscriptSegment,
    VideoDownloadAttempt,
    analysis_cache_key,
    analysis_cache_path,
    analyze_local_media,
    build_extract_frame_command,
    build_ocr_command,
    build_video_download_attempts,
    build_video_download_command,
    download_video_url,
    file_digest,
    format_media_analysis,
    format_transcript_segments,
    format_video_download_failure,
    is_explicit_video_analysis_request,
    is_instagram_photo_post_url,
    is_still_image_file,
    is_supported_video_link,
    should_sample_frames,
    video_frame_timestamps,
)


def test_is_supported_video_link() -> None:
    assert is_supported_video_link("https://www.youtube.com/watch?v=abc123")
    assert is_supported_video_link("https://youtube.com/shorts/abc123")
    assert is_supported_video_link("https://youtu.be/abc123")
    assert is_supported_video_link("https://www.instagram.com/reel/abc")
    assert is_supported_video_link("https://www.instagram.com/p/DY8VIVEiYZI/")
    assert not is_supported_video_link("https://www.tiktok.com/@user/video/123")
    assert not is_supported_video_link("https://example.com/video")


def test_instagram_photo_post_detection() -> None:
    assert is_instagram_photo_post_url("https://www.instagram.com/p/DY8VIVEiYZI/")
    assert is_instagram_photo_post_url("https://instagram.com/p/abc/?igsh=test")
    assert not is_instagram_photo_post_url("https://www.instagram.com/reel/abc")
    assert not is_instagram_photo_post_url("https://youtube.com/shorts/abc")


def test_still_image_file_detection() -> None:
    assert is_still_image_file(Path("post.JPG"))
    assert is_still_image_file(Path("post.webp"))
    assert not is_still_image_file(Path("clip.mp4"))


def test_should_sample_frames() -> None:
    assert should_sample_frames("", media_type="video")
    assert should_sample_frames("Это обычная длинная речь. " * 20, media_type="video")
    assert not should_sample_frames("Это голосовое сообщение", media_type="voice")


def test_video_frame_timestamps_every_half_second_with_limit() -> None:
    timestamps = video_frame_timestamps(3.0, interval_seconds=0.5, max_frames=300)

    assert timestamps == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]

    long_timestamps = video_frame_timestamps(999.0, interval_seconds=0.5, max_frames=300)

    assert len(long_timestamps) == 300
    assert long_timestamps[-1] == 149.5


def test_extract_frame_command_keeps_original_size() -> None:
    command = build_extract_frame_command(
        Path("video.mp4"),
        Path("frame.jpg"),
        0.5,
    )

    assert "-vf" not in command
    assert "scale=768:-1" not in command


def test_transcript_segments_format_with_timestamps() -> None:
    text = format_transcript_segments(
        [
            TranscriptSegment(start=3.5, end=6.2, text="привет"),
            TranscriptSegment(start=61.0, end=62.25, text="дальше"),
        ]
    )

    assert "00:03.5-00:06.2: привет" in text
    assert "01:01.0-01:02.2: дальше" in text


def test_ocr_command_uses_tesseract_langs() -> None:
    command = build_ocr_command(Path("frame.jpg"), "rus+eng")

    assert command == ["tesseract", "frame.jpg", "stdout", "-l", "rus+eng"]


def test_video_download_attempts_use_proxy_impersonate_then_direct() -> None:
    settings = Settings(
        telegram_bot_token="123:abc",
        video_link_proxy="socks5://127.0.0.1:1080",
        video_link_proxy_fallback_direct=True,
    )

    attempts = build_video_download_attempts(settings)

    assert [attempt.mode for attempt in attempts] == [
        "proxy",
        "proxy+impersonate",
        "direct",
    ]
    assert attempts[0].proxy == "socks5://127.0.0.1:1080"
    assert attempts[1].impersonate == "chrome"
    assert attempts[2].proxy == ""


def test_video_download_command_uses_proxy_retries_and_optional_cookies() -> None:
    settings = Settings(
        telegram_bot_token="123:abc",
        video_link_proxy="socks5://127.0.0.1:1080",
        video_link_retries=3,
        video_link_cookies_file=Path("/tmp/cookies.txt"),
    )

    command = build_video_download_command(
        "https://youtube.com/shorts/example",
        target_dir=Path("/tmp/downloads"),
        settings=settings,
        attempt=VideoDownloadAttempt(mode="proxy", proxy=settings.video_link_proxy),
    )

    assert "--proxy" in command
    assert "socks5://127.0.0.1:1080" in command
    assert command[command.index("--retries") + 1] == "3"
    assert command[command.index("--fragment-retries") + 1] == "3"
    assert command[command.index("--cookies") + 1] == "/tmp/cookies.txt"


def test_video_download_command_omits_empty_cookies() -> None:
    settings = Settings(telegram_bot_token="123:abc", video_link_cookies_file=None)

    command = build_video_download_command(
        "https://youtube.com/shorts/example",
        target_dir=Path("/tmp/downloads"),
        settings=settings,
        attempt=VideoDownloadAttempt(mode="direct", proxy=""),
    )

    assert "--cookies" not in command


def test_instagram_photo_download_command_does_not_force_video_format() -> None:
    settings = Settings(telegram_bot_token="123:abc")

    photo_command = build_video_download_command(
        "https://www.instagram.com/p/DY8VIVEiYZI/",
        target_dir=Path("/tmp/downloads"),
        settings=settings,
        attempt=VideoDownloadAttempt(mode="direct", proxy=""),
    )
    reel_command = build_video_download_command(
        "https://www.instagram.com/reel/abc",
        target_dir=Path("/tmp/downloads"),
        settings=settings,
        attempt=VideoDownloadAttempt(mode="direct", proxy=""),
    )

    assert "-f" not in photo_command
    assert "bv*+ba/best" not in photo_command
    assert "-f" in reel_command
    assert "bv*+ba/best" in reel_command


def test_download_video_url_falls_back_after_first_failure(tmp_path, monkeypatch) -> None:
    downloaded = tmp_path / "youtube_123.mp4"
    downloaded.write_bytes(b"video")
    calls: list[list[str]] = []

    async def fake_run_command(command, *, timeout):
        del timeout
        calls.append(command)
        if len(calls) == 1:
            return {"code": 1, "stdout": "", "stderr": "proxy blocked"}
        return {"code": 0, "stdout": str(downloaded), "stderr": ""}

    from kaliya import media_analyzer

    monkeypatch.setattr(media_analyzer, "run_command", fake_run_command)
    settings = Settings(
        telegram_bot_token="123:abc",
        video_link_proxy="socks5://127.0.0.1:1080",
        video_link_proxy_fallback_direct=False,
    )

    result = asyncio.run(
        download_video_url(
            "https://youtube.com/shorts/example",
            target_dir=tmp_path,
            settings=settings,
        )
    )

    assert result == downloaded
    assert len(calls) == 2
    assert "--impersonate" in calls[1]


def test_download_failure_message_is_safe_and_lists_modes() -> None:
    message = format_video_download_failure(
        [
            ("proxy", "failed --cookies /home/user/private-cookies.txt"),
            ("direct", "region locked"),
        ]
    )

    assert "proxy, direct" in message
    assert "region locked" in message
    assert "private-cookies" not in message
    assert "Кинь видео файлом" in message


def test_analysis_cache_key_changes_with_settings() -> None:
    base = Settings(telegram_bot_token="123:abc", video_ocr_langs="rus+eng")
    changed = Settings(telegram_bot_token="123:abc", video_ocr_langs="eng")

    assert analysis_cache_key(
        file_hash="abc",
        media_type="video",
        source_url=None,
        settings=base,
    ) != analysis_cache_key(
        file_hash="abc",
        media_type="video",
        source_url=None,
        settings=changed,
    )


def test_analyze_local_media_cache_hit_skips_commands(tmp_path, monkeypatch) -> None:
    source = tmp_path / "video.mp4"
    source.write_bytes(b"fake video bytes")
    settings = Settings(telegram_bot_token="123:abc", data_dir=tmp_path / "data")
    cache_key = analysis_cache_key(
        file_hash=file_digest(source),
        media_type="video",
        source_url=None,
        settings=settings,
    )
    work_dir = settings.data_dir / "analysis" / cache_key
    frame = work_dir / "frames" / "frame_000.jpg"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"jpg")
    cache_path = analysis_cache_path(settings, cache_key)
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text(
        json.dumps(
            {
                "version": CACHE_VERSION,
                "metadata": {
                    "duration": 1.0,
                    "has_audio": True,
                    "has_video": True,
                    "chunk_seconds": 30,
                },
                "audio_path": None,
                "frames": [{"path": "frames/frame_000.jpg", "timestamp": 0.0}],
                "transcript": "cached",
                "transcript_segments": [
                    {"start": 0.0, "end": 1.0, "text": "cached"},
                ],
                "ocr_results": [
                    {"path": "frames/frame_000.jpg", "timestamp": 0.0, "text": "hello"},
                ],
            }
        ),
        encoding="utf-8",
    )

    async def fail_ffprobe(_path):
        raise AssertionError("ffprobe should not run on cache hit")

    from kaliya import media_analyzer

    monkeypatch.setattr(media_analyzer, "ffprobe", fail_ffprobe)

    analysis = asyncio.run(analyze_local_media(source, media_type="video", settings=settings))

    assert analysis.cache_hit is True
    assert analysis.transcript == "cached"
    assert analysis.frame_paths == [frame]
    assert analysis.ocr_results[0].text == "hello"


def test_analyze_local_media_treats_downloaded_image_as_visual_context(
    tmp_path,
    monkeypatch,
) -> None:
    source = tmp_path / "instagram_post.jpg"
    source.write_bytes(b"fake image bytes")
    settings = Settings(
        telegram_bot_token="123:abc",
        data_dir=tmp_path / "data",
        video_cache_enabled=False,
    )

    async def fail_ffprobe(_path):
        raise AssertionError("ffprobe should not run for still images")

    async def fake_ocr(frame_paths, frame_timestamps, *, settings):
        del settings
        return [
            OCRResult(
                timestamp=frame_timestamps[0],
                path=frame_paths[0],
                text="сонный герой",
            )
        ]

    from kaliya import media_analyzer

    monkeypatch.setattr(media_analyzer, "ffprobe", fail_ffprobe)
    monkeypatch.setattr(media_analyzer, "ocr_video_frames", fake_ocr)

    analysis = asyncio.run(
        analyze_local_media(
            source,
            media_type="video_link",
            settings=settings,
            source_url="https://www.instagram.com/p/DY8VIVEiYZI/",
        )
    )

    assert analysis.metadata["is_image"] is True
    assert analysis.frame_paths == [source]
    assert analysis.frame_timestamps == [0.0]
    assert analysis.image_paths == [source]
    assert analysis.ocr_results[0].text == "сонный герой"

    formatted = format_media_analysis(analysis)
    assert "Media URL: https://www.instagram.com/p/DY8VIVEiYZI/" in formatted
    assert "Downloaded image is attached as visual context." in formatted
    assert "Sampled video frames" not in formatted


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("проанализируй видео", True),
        ("что тут происходит?", True),
        ("найди ошибку на видео", True),
        ("https://www.instagram.com/reel/abc", False),
        ("ахах смотри", False),
    ],
)
def test_explicit_video_analysis_detector(text: str, expected: bool) -> None:
    assert is_explicit_video_analysis_request(text) is expected
