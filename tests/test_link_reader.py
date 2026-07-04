from __future__ import annotations

import asyncio

import pytest

from kaliya.link_reader import _summary_from_body, _validated_url, format_link_context


def test_validated_url_blocks_localhost() -> None:
    with pytest.raises(ValueError, match="Local"):
        asyncio.run(_validated_url("http://localhost:8000"))


def test_summary_from_html_extracts_title_description_and_text() -> None:
    summary = _summary_from_body(
        original_url="https://example.com",
        final_url="https://example.com",
        status_code=200,
        content_type="text/html",
        body=(
            b"<html><head><title>Demo</title>"
            b"<meta name='description' content='Small page'></head>"
            b"<body><script>bad()</script><main>Hello world</main></body></html>"
        ),
    )

    assert summary.title == "Demo"
    assert summary.description == "Small page"
    assert "Hello world" in summary.text
    assert "bad" not in summary.text


def test_format_link_context_includes_errors() -> None:
    context = format_link_context(
        [
            _summary_from_body(
                original_url="https://example.com",
                final_url="https://example.com",
                status_code=200,
                content_type="text/plain",
                body=b"hello",
            )
        ]
    )

    assert "https://example.com" in context
    assert "hello" in context
