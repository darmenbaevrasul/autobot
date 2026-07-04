from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from faster_whisper import WhisperModel

from kaliya.config import Settings

VIDEO_LINK_HOST_RE = re.compile(
    (
        r"(^|\.)("
        r"youtube\.com|youtu\.be|youtube-nocookie\.com|"
        r"instagram\.com|instagr\.am"
        r")$"
    ),
    re.IGNORECASE,
)
STILL_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
EXPLICIT_VIDEO_ANALYSIS_HINTS = (
    "проанализ",
    "анализ",
    "что тут",
    "что там",
    "что на видео",
    "что в видео",
    "что происходит",
    "объясни",
    "обьясни",
    "разбери",
    "найди ошиб",
    "посмотри что",
)
CACHE_VERSION = 2

_WHISPER_MODEL: WhisperModel | None = None
_WHISPER_MODEL_KEY: tuple[str, str, str] | None = None


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class OCRResult:
    timestamp: float
    path: Path
    text: str


@dataclass(frozen=True)
class VideoDownloadAttempt:
    mode: str
    proxy: str
    impersonate: str | None = None


@dataclass(frozen=True)
class MediaAnalysis:
    media_type: str
    source_path: Path | None = None
    source_url: str | None = None
    downloaded_path: Path | None = None
    audio_path: Path | None = None
    frame_paths: list[Path] = field(default_factory=list)
    frame_timestamps: list[float] = field(default_factory=list)
    transcript: str = ""
    transcript_segments: list[TranscriptSegment] = field(default_factory=list)
    ocr_results: list[OCRResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    cache_hit: bool = False

    @property
    def image_paths(self) -> list[Path]:
        return self.frame_paths


def is_supported_video_link(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return bool(host and VIDEO_LINK_HOST_RE.search(host))


def is_instagram_photo_post_url(url: str) -> bool:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    path_parts = [part for part in parsed.path.lower().split("/") if part]
    return bool(path_parts and path_parts[0] == "p" and _is_instagram_host(host))


def is_still_image_file(path: Path) -> bool:
    return path.suffix.lower() in STILL_IMAGE_SUFFIXES


def is_explicit_video_analysis_request(text: str) -> bool:
    lowered = text.lower()
    return any(hint in lowered for hint in EXPLICIT_VIDEO_ANALYSIS_HINTS)


async def analyze_local_media(
    path: Path,
    *,
    media_type: str,
    settings: Settings,
    source_url: str | None = None,
) -> MediaAnalysis:
    if not settings.video_analysis_enabled:
        return MediaAnalysis(media_type=media_type, source_path=path, source_url=source_url)

    file_hash = await asyncio.to_thread(file_digest, path)
    cache_key = analysis_cache_key(
        file_hash=file_hash,
        media_type=media_type,
        source_url=source_url,
        settings=settings,
    )
    work_dir = settings.data_dir / "analysis" / cache_key
    cache_path = analysis_cache_path(settings, cache_key)
    if settings.video_cache_enabled:
        cached = load_cached_analysis(
            cache_path,
            work_dir=work_dir,
            media_type=media_type,
            source_path=path,
            source_url=source_url,
        )
        if cached is not None:
            return cached

    work_dir.mkdir(parents=True, exist_ok=True)
    if is_still_image_file(path):
        metadata = {
            "duration": 0.0,
            "has_audio": False,
            "has_video": False,
            "is_image": True,
            "analysis_cache_key": cache_key,
            "chunk_seconds": settings.video_chunk_seconds,
            "file_hash": file_hash,
        }
        frame_paths = [path]
        frame_timestamps = [0.0]
        ocr_results: list[OCRResult] = []
        if settings.video_ocr_enabled:
            ocr_results = await ocr_video_frames(
                frame_paths,
                frame_timestamps,
                settings=settings,
            )
        analysis = MediaAnalysis(
            media_type=media_type,
            source_path=path,
            source_url=source_url,
            frame_paths=frame_paths,
            frame_timestamps=frame_timestamps,
            ocr_results=ocr_results,
            metadata=metadata,
        )
        if settings.video_cache_enabled:
            save_cached_analysis(cache_path, analysis, work_dir=work_dir)
        return analysis

    metadata = await ffprobe(path)
    metadata["analysis_cache_key"] = cache_key
    metadata["chunk_seconds"] = settings.video_chunk_seconds
    metadata["file_hash"] = file_hash
    has_video = bool(metadata.get("has_video"))
    has_audio = bool(metadata.get("has_audio"))

    audio_path: Path | None = None
    transcript_segments: list[TranscriptSegment] = []
    transcript = ""
    if has_audio and settings.transcribe_enabled:
        audio_path = work_dir / "audio.wav"
        await extract_audio(path, audio_path)
        transcript_segments = await transcribe_audio_segments(audio_path, settings=settings)
        transcript = transcript_text(transcript_segments)

    frame_paths: list[Path] = []
    frame_timestamps: list[float] = []
    if has_video and should_sample_frames(transcript, media_type=media_type):
        frame_paths, frame_timestamps = await extract_video_frames(
            path,
            work_dir=work_dir,
            settings=settings,
        )

    ocr_results: list[OCRResult] = []
    if frame_paths and settings.video_ocr_enabled:
        ocr_results = await ocr_video_frames(
            frame_paths,
            frame_timestamps,
            settings=settings,
        )

    analysis = MediaAnalysis(
        media_type=media_type,
        source_path=path,
        source_url=source_url,
        audio_path=audio_path,
        frame_paths=frame_paths,
        frame_timestamps=frame_timestamps,
        transcript=transcript,
        transcript_segments=transcript_segments,
        ocr_results=ocr_results,
        metadata=metadata,
    )
    if settings.video_cache_enabled:
        save_cached_analysis(cache_path, analysis, work_dir=work_dir)
    return analysis


async def analyze_video_url(url: str, *, settings: Settings) -> MediaAnalysis:
    if not settings.video_link_download_enabled:
        return MediaAnalysis(media_type="video_link", source_url=url)
    try:
        target_dir = settings.data_dir / "media" / "links"
        target_dir.mkdir(parents=True, exist_ok=True)
        downloaded_path = await download_video_url(url, target_dir=target_dir, settings=settings)
        nested = await analyze_local_media(
            downloaded_path,
            media_type="video_link",
            settings=settings,
            source_url=url,
        )
        return MediaAnalysis(
            media_type="video_link",
            source_url=url,
            downloaded_path=downloaded_path,
            audio_path=nested.audio_path,
            frame_paths=nested.frame_paths,
            frame_timestamps=nested.frame_timestamps,
            transcript=nested.transcript,
            transcript_segments=nested.transcript_segments,
            ocr_results=nested.ocr_results,
            metadata=nested.metadata,
            error=nested.error,
            cache_hit=nested.cache_hit,
        )
    except RuntimeError as exc:
        return MediaAnalysis(media_type="video_link", source_url=url, error=str(exc))


async def download_video_url(url: str, *, target_dir: Path, settings: Settings) -> Path:
    attempts = build_video_download_attempts(settings)
    failures: list[tuple[str, str]] = []
    for attempt in attempts:
        command = build_video_download_command(
            url,
            target_dir=target_dir,
            settings=settings,
            attempt=attempt,
        )
        result = await run_command(command, timeout=settings.video_link_timeout_seconds)
        if result["code"] != 0:
            failures.append((attempt.mode, _short_yt_dlp_error(result)))
            continue

        path = downloaded_path_from_yt_dlp_stdout(str(result["stdout"]))
        if path is not None:
            return path
        failures.append((attempt.mode, "yt-dlp finished but did not return a file path"))

    raise RuntimeError(format_video_download_failure(failures))


def build_video_download_attempts(settings: Settings) -> list[VideoDownloadAttempt]:
    attempts: list[VideoDownloadAttempt] = []
    if settings.video_link_proxy:
        attempts.append(VideoDownloadAttempt(mode="proxy", proxy=settings.video_link_proxy))
        attempts.append(
            VideoDownloadAttempt(
                mode="proxy+impersonate",
                proxy=settings.video_link_proxy,
                impersonate="chrome",
            )
        )
    if not settings.video_link_proxy or settings.video_link_proxy_fallback_direct:
        attempts.append(VideoDownloadAttempt(mode="direct", proxy=""))
    return attempts or [VideoDownloadAttempt(mode="direct", proxy="")]


def build_video_download_command(
    url: str,
    *,
    target_dir: Path,
    settings: Settings,
    attempt: VideoDownloadAttempt,
) -> list[str]:
    output_template = str(target_dir / "%(extractor)s_%(id)s.%(ext)s")
    command = [
        "yt-dlp",
        "--no-playlist",
        "--max-filesize",
        str(settings.video_link_max_bytes),
        "--socket-timeout",
        "20",
        "--retries",
        str(settings.video_link_retries),
        "--fragment-retries",
        str(settings.video_link_retries),
        "--retry-sleep",
        "linear=1::3",
        "-o",
        output_template,
        "--print",
        "after_move:filepath",
    ]
    if not is_instagram_photo_post_url(url):
        command.extend(["-f", "bv*+ba/best"])
    if attempt.proxy:
        command.extend(["--proxy", attempt.proxy])
    if attempt.impersonate:
        command.extend(["--impersonate", attempt.impersonate])
    if settings.video_link_cookies_file is not None:
        command.extend(["--cookies", str(settings.video_link_cookies_file)])
    command.append(url)
    return command


def downloaded_path_from_yt_dlp_stdout(stdout: str) -> Path | None:
    candidates = [Path(line.strip()) for line in stdout.splitlines() if line.strip()]
    for candidate in reversed(candidates):
        if candidate.exists():
            return candidate
    return None


def format_video_download_failure(failures: list[tuple[str, str]]) -> str:
    modes = ", ".join(mode for mode, _error in failures) or "none"
    last_error = _redact_sensitive_text(failures[-1][1]) if failures else "yt-dlp did not run"
    return (
        "Не смогла скачать видео по ссылке. "
        f"Пробовала режимы: {modes}. "
        f"Последняя ошибка: {last_error}. "
        "Кинь видео файлом в Telegram, и я посмотрю его напрямую."
    )


def _short_yt_dlp_error(result: dict[str, str | int]) -> str:
    detail = str(result["stderr"] or result["stdout"] or "yt-dlp failed")
    detail = _redact_sensitive_text(" ".join(detail.split()))
    return detail[-500:] if len(detail) > 500 else detail


def _redact_sensitive_text(text: str) -> str:
    text = re.sub(r"(?i)(--cookies\s+)\S+", r"\1[redacted]", text)
    text = re.sub(r"(?i)(cookies? file\s+)\S+", r"\1[redacted]", text)
    return text


async def ffprobe(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(path),
    ]
    result = await run_command(command, timeout=30)
    if result["code"] != 0:
        return {"error": result["stderr"]}
    data = json.loads(str(result["stdout"] or "{}"))
    streams = data.get("streams", [])
    duration = _float(data.get("format", {}).get("duration"))
    return {
        "duration": duration,
        "has_audio": any(stream.get("codec_type") == "audio" for stream in streams),
        "has_video": any(stream.get("codec_type") == "video" for stream in streams),
        "format_name": data.get("format", {}).get("format_name", ""),
    }


async def extract_audio(source: Path, target: Path) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(target),
    ]
    result = await run_command(command, timeout=120)
    if result["code"] != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {str(result['stderr'])[-1000:]}")


async def extract_video_frames(
    source: Path,
    *,
    work_dir: Path,
    settings: Settings,
) -> tuple[list[Path], list[float]]:
    metadata = await ffprobe(source)
    timestamps = video_frame_timestamps(
        float(metadata.get("duration") or 0),
        interval_seconds=settings.video_frame_interval_seconds,
        max_frames=settings.video_max_frames,
    )
    if not timestamps:
        return [], []

    frame_dir = work_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    frame_timestamps: list[float] = []
    for index, timestamp in enumerate(timestamps):
        target = frame_dir / f"frame_{index:03d}.jpg"
        result = await run_command(
            build_extract_frame_command(source, target, timestamp),
            timeout=30,
        )
        if result["code"] == 0 and target.exists():
            frames.append(target)
            frame_timestamps.append(timestamp)
    return frames, frame_timestamps


def build_extract_frame_command(source: Path, target: Path, timestamp: float) -> list[str]:
    return [
        "ffmpeg",
        "-y",
        "-ss",
        f"{timestamp:.2f}",
        "-i",
        str(source),
        "-frames:v",
        "1",
        str(target),
    ]


def video_frame_timestamps(
    duration_seconds: float,
    *,
    interval_seconds: float,
    max_frames: int,
) -> list[float]:
    if max_frames <= 0:
        return []
    if duration_seconds <= 0:
        return [0.0]
    count = max(1, math.ceil(duration_seconds / interval_seconds))
    count = min(max_frames, count)
    return [round(index * interval_seconds, 3) for index in range(count)]


async def ocr_video_frames(
    frame_paths: list[Path],
    frame_timestamps: list[float],
    *,
    settings: Settings,
) -> list[OCRResult]:
    results: list[OCRResult] = []
    for path, timestamp in zip(frame_paths, frame_timestamps, strict=False):
        result = await run_command(build_ocr_command(path, settings.video_ocr_langs), timeout=30)
        if result["code"] != 0:
            continue
        text = " ".join(str(result["stdout"]).split())
        if text:
            results.append(OCRResult(timestamp=timestamp, path=path, text=text))
    return results


def build_ocr_command(path: Path, langs: str) -> list[str]:
    return ["tesseract", str(path), "stdout", "-l", langs]


async def transcribe_audio(path: Path, *, settings: Settings) -> str:
    if not settings.transcribe_enabled:
        return ""
    segments = await transcribe_audio_segments(path, settings=settings)
    return transcript_text(segments)


async def transcribe_audio_segments(
    path: Path,
    *,
    settings: Settings,
) -> list[TranscriptSegment]:
    if not settings.transcribe_enabled:
        return []
    return await asyncio.to_thread(_transcribe_audio_segments_sync, path, settings)


def _transcribe_audio_segments_sync(path: Path, settings: Settings) -> list[TranscriptSegment]:
    global _WHISPER_MODEL, _WHISPER_MODEL_KEY

    key = (settings.whisper_model, settings.whisper_device, settings.whisper_compute_type)
    if _WHISPER_MODEL is None or _WHISPER_MODEL_KEY != key:
        _WHISPER_MODEL = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )
        _WHISPER_MODEL_KEY = key

    segments, _info = _WHISPER_MODEL.transcribe(str(path), vad_filter=True)
    result: list[TranscriptSegment] = []
    for segment in segments:
        text = segment.text.strip()
        if text:
            result.append(
                TranscriptSegment(
                    start=float(segment.start),
                    end=float(segment.end),
                    text=text,
                )
            )
    return result


async def run_command(command: list[str], *, timeout: int) -> dict[str, str | int]:
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except TimeoutError:
        process.kill()
        await process.communicate()
        raise RuntimeError(f"Command timed out: {command[0]}") from None
    return {
        "code": process.returncode or 0,
        "stdout": stdout.decode("utf-8", errors="replace"),
        "stderr": stderr.decode("utf-8", errors="replace"),
    }


def should_sample_frames(transcript: str, *, media_type: str) -> bool:
    del transcript
    return media_type not in {"voice", "audio"}


def format_media_analysis(analysis: MediaAnalysis) -> str:
    parts: list[str] = []
    is_image = bool(analysis.metadata.get("is_image"))
    if analysis.source_url:
        label = "Media URL" if is_image else "Video URL"
        parts.append(f"{label}: {analysis.source_url}")
    if analysis.downloaded_path:
        label = "Downloaded image" if is_image else "Downloaded video"
        parts.append(f"{label}: {analysis.downloaded_path}")
    if analysis.source_path:
        parts.append(f"Local media: {analysis.source_path}")
    if analysis.cache_hit:
        parts.append("Analysis cache: hit")
    if analysis.metadata:
        duration = analysis.metadata.get("duration")
        if duration:
            parts.append(f"Duration: {duration:.1f}s")
        parts.append(
            f"Has audio: {analysis.metadata.get('has_audio')}; "
            f"has video: {analysis.metadata.get('has_video')}"
        )
    if analysis.transcript_segments:
        parts.append(
            "Full audio transcript timeline:\n"
            + format_transcript_segments(analysis.transcript_segments)
        )
    elif analysis.transcript:
        parts.append(f"Full audio transcript:\n{analysis.transcript}")
    elif analysis.audio_path:
        parts.append("Audio was extracted, but no speech transcript was detected.")
    if analysis.frame_paths and is_image:
        parts.append("Downloaded image is attached as visual context.")
    elif analysis.frame_paths:
        parts.append(f"Sampled video frames: {len(analysis.frame_paths)}")
    if analysis.ocr_results:
        parts.append("OCR text from sampled frames:\n" + format_ocr_results(analysis.ocr_results))
    chunks = format_video_chunks(analysis)
    if chunks:
        parts.append("Video chunks:\n" + chunks)
    if analysis.error:
        parts.append(f"Analysis error: {analysis.error}")
    return "\n\n".join(parts)


def format_transcript_segments(segments: list[TranscriptSegment]) -> str:
    return "\n".join(
        f"{format_timestamp(segment.start)}-{format_timestamp(segment.end)}: {segment.text}"
        for segment in segments
    )


def format_ocr_results(results: list[OCRResult]) -> str:
    return "\n".join(
        f"{format_timestamp(result.timestamp)} {result.path.name}: {result.text}"
        for result in results
    )


def format_video_chunks(analysis: MediaAnalysis) -> str:
    duration = _float(analysis.metadata.get("duration"))
    chunk_seconds = int(analysis.metadata.get("chunk_seconds") or 0)
    if duration <= 0 or chunk_seconds <= 0 or duration <= chunk_seconds:
        return ""

    lines: list[str] = []
    chunk_count = math.ceil(duration / chunk_seconds)
    for index in range(chunk_count):
        start = float(index * chunk_seconds)
        end = min(duration, start + chunk_seconds)
        frame_count = sum(start <= timestamp < end for timestamp in analysis.frame_timestamps)
        transcript_count = sum(
            start <= segment.start < end for segment in analysis.transcript_segments
        )
        ocr_count = sum(start <= item.timestamp < end for item in analysis.ocr_results)
        lines.append(
            f"- {format_timestamp(start)}-{format_timestamp(end)}: "
            f"frames={frame_count}, transcript_segments={transcript_count}, ocr_hits={ocr_count}"
        )
    return "\n".join(lines)


def transcript_text(segments: list[TranscriptSegment]) -> str:
    return " ".join(segment.text for segment in segments).strip()


def file_digest(path: Path) -> str:
    digest = hashlib.blake2b(digest_size=16)
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analysis_cache_key(
    *,
    file_hash: str,
    media_type: str,
    source_url: str | None,
    settings: Settings,
) -> str:
    payload = {
        "version": CACHE_VERSION,
        "file_hash": file_hash,
        "media_type": media_type,
        "source_url": source_url or "",
        "frame_interval_seconds": settings.video_frame_interval_seconds,
        "max_frames": settings.video_max_frames,
        "chunk_seconds": settings.video_chunk_seconds,
        "ocr_enabled": settings.video_ocr_enabled,
        "ocr_langs": settings.video_ocr_langs,
        "transcribe_enabled": settings.transcribe_enabled,
        "whisper_model": settings.whisper_model,
        "whisper_device": settings.whisper_device,
        "whisper_compute_type": settings.whisper_compute_type,
    }
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def analysis_cache_path(settings: Settings, cache_key: str) -> Path:
    return settings.data_dir / "analysis" / "cache" / f"{cache_key}.json"


def load_cached_analysis(
    cache_path: Path,
    *,
    work_dir: Path,
    media_type: str,
    source_path: Path,
    source_url: str | None,
) -> MediaAnalysis | None:
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("version") != CACHE_VERSION:
        return None

    frame_paths: list[Path] = []
    frame_timestamps: list[float] = []
    for item in payload.get("frames", []):
        path = _cache_path_to_path(work_dir, item.get("path"))
        if not path.exists():
            return None
        frame_paths.append(path)
        frame_timestamps.append(_float(item.get("timestamp")))

    audio_path = _optional_cache_path(work_dir, payload.get("audio_path"))
    transcript_segments = [
        TranscriptSegment(
            start=_float(item.get("start")),
            end=_float(item.get("end")),
            text=str(item.get("text") or ""),
        )
        for item in payload.get("transcript_segments", [])
        if item.get("text")
    ]
    ocr_results = [
        OCRResult(
            timestamp=_float(item.get("timestamp")),
            path=_cache_path_to_path(work_dir, item.get("path")),
            text=str(item.get("text") or ""),
        )
        for item in payload.get("ocr_results", [])
        if item.get("text")
    ]
    return MediaAnalysis(
        media_type=media_type,
        source_path=source_path,
        source_url=source_url,
        audio_path=audio_path,
        frame_paths=frame_paths,
        frame_timestamps=frame_timestamps,
        transcript=str(payload.get("transcript") or transcript_text(transcript_segments)),
        transcript_segments=transcript_segments,
        ocr_results=ocr_results,
        metadata=dict(payload.get("metadata") or {}),
        cache_hit=True,
    )


def save_cached_analysis(cache_path: Path, analysis: MediaAnalysis, *, work_dir: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CACHE_VERSION,
        "metadata": analysis.metadata,
        "audio_path": _path_to_cache_path(work_dir, analysis.audio_path),
        "frames": [
            {
                "path": _path_to_cache_path(work_dir, path),
                "timestamp": timestamp,
            }
            for path, timestamp in zip(
                analysis.frame_paths,
                analysis.frame_timestamps,
                strict=False,
            )
        ],
        "transcript": analysis.transcript,
        "transcript_segments": [
            {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
            }
            for segment in analysis.transcript_segments
        ],
        "ocr_results": [
            {
                "path": _path_to_cache_path(work_dir, result.path),
                "timestamp": result.timestamp,
                "text": result.text,
            }
            for result in analysis.ocr_results
        ],
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def format_timestamp(seconds: float) -> str:
    value = max(0.0, float(seconds))
    hours = int(value // 3600)
    minutes = int((value % 3600) // 60)
    remaining = value % 60
    if hours:
        return f"{hours:02d}:{minutes:02d}:{remaining:04.1f}"
    return f"{minutes:02d}:{remaining:04.1f}"


def _path_to_cache_path(work_dir: Path, path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(work_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


def _cache_path_to_path(work_dir: Path, value: Any) -> Path:
    path = Path(str(value or ""))
    if path.is_absolute():
        return path
    return work_dir / path


def _optional_cache_path(work_dir: Path, value: Any) -> Path | None:
    if not value:
        return None
    path = _cache_path_to_path(work_dir, value)
    return path if path.exists() else None


def _is_instagram_host(host: str) -> bool:
    return host in {"instagram.com", "instagr.am"} or host.endswith(
        (".instagram.com", ".instagr.am")
    )


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
