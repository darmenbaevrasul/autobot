from __future__ import annotations

import base64
import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

from kaliya.config import Settings

IMAGE_CREATE_VERBS = (
    "сгенерируй",
    "генерируй",
    "нарисуй",
    "создай",
    "сделай",
    "преврати",
    "перерисуй",
    "обработай",
    "стилизуй",
    "измени",
    "generate",
    "draw",
    "create",
    "edit",
)
IMAGE_HINTS = (
    "фото",
    "картин",
    "изображен",
    "иллюстрац",
    "обложк",
    "аватар",
    "арт",
    "аниме",
    "анимеш",
    "стил",
    "мульт",
    "image",
    "picture",
    "style",
    "cartoon",
)
IMAGE_ONLY_VERBS = ("нарисуй", "draw")


class ImageGenerationError(RuntimeError):
    pass


@dataclass(frozen=True)
class GeneratedImage:
    path: Path
    prompt: str
    input_paths: tuple[Path, ...] = ()


class ImageGenerator:
    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        self._settings = settings
        self._client = client

    async def generate(
        self,
        prompt: str,
        *,
        input_images: list[Path] | None = None,
    ) -> GeneratedImage:
        if not self._settings.image_generation_enabled:
            raise ImageGenerationError("Фото-генерация выключена в настройках.")
        if not self._settings.openai_api_key and self._client is None:
            raise ImageGenerationError(
                "Фото-генерация не настроена: добавь OPENAI_API_KEY в .env."
            )

        target_dir = generated_images_dir(self._settings)
        target_dir.mkdir(parents=True, exist_ok=True)
        clean_prompt = _image_prompt(prompt)
        input_paths = tuple(path for path in input_images or [] if path.is_file())
        client = self._client or AsyncOpenAI(api_key=self._settings.openai_api_key)

        try:
            if input_paths:
                response = await self._edit_image(client, clean_prompt, input_paths)
            else:
                response = await client.images.generate(
                    model=self._settings.image_model,
                    prompt=clean_prompt,
                    size=self._settings.image_size,
                    n=1,
                    output_format="png",
                    response_format="b64_json",
                )
        except Exception as exc:
            raise ImageGenerationError(f"OpenAI Images API error: {exc}") from exc

        image_bytes = await _response_image_bytes(response)
        if not image_bytes:
            raise ImageGenerationError("OpenAI Images API не вернул изображение.")

        path = target_dir / _image_filename(clean_prompt)
        path.write_bytes(image_bytes)
        return GeneratedImage(path=path, prompt=clean_prompt, input_paths=input_paths)

    async def _edit_image(
        self,
        client: Any,
        prompt: str,
        input_paths: tuple[Path, ...],
    ) -> Any:
        files = [path.open("rb") for path in input_paths]
        try:
            image: Any = files[0] if len(files) == 1 else files
            return await client.images.edit(
                model=self._settings.image_model,
                image=image,
                prompt=prompt,
                size=self._settings.image_size,
                n=1,
                output_format="png",
                response_format="b64_json",
                input_fidelity="high",
            )
        finally:
            for file in files:
                file.close()


def is_image_generation_request(text: str) -> bool:
    lowered = text.lower()
    if any(verb in lowered for verb in IMAGE_ONLY_VERBS):
        return True
    return any(verb in lowered for verb in IMAGE_CREATE_VERBS) and any(
        hint in lowered for hint in IMAGE_HINTS
    )


def generated_images_dir(settings: Settings) -> Path:
    workspace_root = settings.workspace_root.resolve()
    generated_dir = settings.generated_dir
    base = generated_dir if generated_dir.is_absolute() else workspace_root / generated_dir
    target = (base / "images").resolve()
    if not _is_inside(workspace_root, target):
        raise ImageGenerationError("KALIYA_GENERATED_DIR должен быть внутри workspace.")
    return target


async def _response_image_bytes(response: Any) -> bytes:
    data = _response_data(response)
    if not data:
        return b""
    first = data[0]
    b64_json = _get_field(first, "b64_json")
    if b64_json:
        return base64.b64decode(b64_json)
    url = _get_field(first, "url")
    if url:
        async with httpx.AsyncClient(timeout=60) as client:
            http_response = await client.get(url)
            http_response.raise_for_status()
            return http_response.content
    return b""


def _response_data(response: Any) -> list[Any]:
    if isinstance(response, dict):
        value = response.get("data")
    else:
        value = getattr(response, "data", None)
    return list(value or [])


def _get_field(value: Any, key: str) -> str | None:
    if isinstance(value, dict):
        result = value.get(key)
    else:
        result = getattr(value, key, None)
    return result if isinstance(result, str) and result else None


def _image_prompt(text: str) -> str:
    prompt = text.strip()
    for verb in IMAGE_CREATE_VERBS:
        prompt = re.sub(rf"(?i)\b{re.escape(verb)}\b", "", prompt, count=1).strip()
    return prompt or text.strip() or "image"


def _image_filename(prompt: str) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    digest = hashlib.blake2b(prompt.encode("utf-8"), digest_size=4).hexdigest()
    slug = _ascii_slug(prompt) or "image"
    return f"{timestamp}-{digest}-{slug}.png"


def _ascii_slug(text: str) -> str:
    lowered = text.lower().encode("ascii", errors="ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    return slug[:40].strip("-")


def _is_inside(root: Path, path: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True
