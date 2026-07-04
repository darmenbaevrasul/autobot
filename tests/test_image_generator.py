from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace

import pytest

from kaliya.config import Settings
from kaliya.image_generator import (
    ImageGenerationError,
    ImageGenerator,
    is_image_generation_request,
)
from kaliya.telegram_bot import _send_output_files


def test_image_generation_request_detection() -> None:
    assert is_image_generation_request("сгенерируй фото кота")
    assert is_image_generation_request("нарисуй красивый дом")
    assert is_image_generation_request("generate image of a robot")
    assert is_image_generation_request("сделай меня в анимешном стиле")
    assert is_image_generation_request("перерисуй в стиле мультика")
    assert not is_image_generation_request("создай png файл")
    assert not is_image_generation_request("проанализируй это фото")


def test_image_generation_saves_png_and_can_be_sent(tmp_path) -> None:
    png_bytes = b"\x89PNG\r\n"

    class FakeImages:
        def __init__(self) -> None:
            self.kwargs = {}

        async def generate(self, **kwargs):
            self.kwargs = kwargs
            b64 = base64.b64encode(png_bytes).decode("ascii")
            return SimpleNamespace(data=[SimpleNamespace(b64_json=b64)])

    class FakeClient:
        def __init__(self) -> None:
            self.images = FakeImages()

    class FakeMessage:
        def __init__(self) -> None:
            self.documents: list[tuple[str, bytes]] = []

        async def reply_document(self, *, document, filename: str):
            self.documents.append((filename, document.read()))

    fake_client = FakeClient()
    settings = Settings(
        telegram_bot_token="123:abc",
        openai_api_key="openai-key",
        workspace_root=tmp_path,
    )
    image = asyncio.run(ImageGenerator(settings, client=fake_client).generate("сгенерируй фото"))

    assert image.path.parent == tmp_path / "generated" / "images"
    assert image.path.suffix == ".png"
    assert image.path.read_bytes() == png_bytes
    assert fake_client.images.kwargs["model"] == "gpt-image-1.5"
    assert fake_client.images.kwargs["size"] == "1024x1024"
    assert fake_client.images.kwargs["output_format"] == "png"

    message = FakeMessage()
    sent, skipped = asyncio.run(_send_output_files(message, [image.path]))

    assert skipped == []
    assert sent == [image.path.resolve()]
    assert message.documents == [(image.path.name, png_bytes)]


def test_image_generation_without_openai_key_reports_configuration_error(tmp_path) -> None:
    settings = Settings(telegram_bot_token="123:abc", workspace_root=tmp_path)

    with pytest.raises(ImageGenerationError, match="OPENAI_API_KEY"):
        asyncio.run(ImageGenerator(settings).generate("сгенерируй фото кота"))


def test_image_generation_with_input_photo_uses_edit_and_saves_png(tmp_path) -> None:
    png_bytes = b"\x89PNG\r\nedited"
    input_photo = tmp_path / "source.jpg"
    input_photo.write_bytes(b"source")

    class FakeImages:
        def __init__(self) -> None:
            self.generate_called = False
            self.edit_kwargs = {}
            self.closed_during_call = False

        async def generate(self, **kwargs):
            del kwargs
            self.generate_called = True

        async def edit(self, **kwargs):
            self.edit_kwargs = kwargs
            self.closed_during_call = kwargs["image"].closed
            b64 = base64.b64encode(png_bytes).decode("ascii")
            return SimpleNamespace(data=[SimpleNamespace(b64_json=b64)])

    class FakeClient:
        def __init__(self) -> None:
            self.images = FakeImages()

    fake_client = FakeClient()
    settings = Settings(
        telegram_bot_token="123:abc",
        openai_api_key="openai-key",
        workspace_root=tmp_path,
    )

    image = asyncio.run(
        ImageGenerator(settings, client=fake_client).generate(
            "сделай меня в анимешном стиле",
            input_images=[input_photo],
        )
    )

    assert fake_client.images.generate_called is False
    assert fake_client.images.edit_kwargs["model"] == "gpt-image-1.5"
    assert fake_client.images.edit_kwargs["input_fidelity"] == "high"
    assert fake_client.images.edit_kwargs["output_format"] == "png"
    assert fake_client.images.closed_during_call is False
    assert image.input_paths == (input_photo,)
    assert image.path.parent == tmp_path / "generated" / "images"
    assert image.path.read_bytes() == png_bytes
