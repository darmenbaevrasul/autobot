from __future__ import annotations

import html
import re
from collections.abc import Iterator
from dataclasses import dataclass

MAX_TELEGRAM_MESSAGE_LENGTH = 4096
SAFE_TELEGRAM_HTML_LENGTH = 3900

INLINE_MARKUP_RE = re.compile(
    r"(\[[^\]\n]{1,256}\]\(https?://[^\s<>()]+?\)|"
    r"`[^`\n]+`|"
    r"\|\|.+?\|\||"
    r"\*\*.+?\*\*|"
    r"https?://[^\s<>()]+)",
    re.DOTALL | re.IGNORECASE,
)
MARKDOWN_LINK_RE = re.compile(
    r"\[([^\]\n]{1,256})\]\((https?://[^\s<>()]+?)\)",
    re.IGNORECASE,
)
URL_TRAILING_PUNCTUATION = ".,!?;:]}»"
DEFAULT_LINK_LABEL = "ссылка"


@dataclass(frozen=True)
class TelegramTextSegment:
    kind: str
    text: str
    language: str = ""


def telegram_html_chunks(
    text: str,
    *,
    limit: int = SAFE_TELEGRAM_HTML_LENGTH,
) -> Iterator[str]:
    if limit <= 0 or limit > MAX_TELEGRAM_MESSAGE_LENGTH:
        raise ValueError("limit must be between 1 and Telegram's message limit")

    current = ""
    for segment in _parse_segments(text.strip()):
        for piece in _render_segment_pieces(segment, limit=limit):
            if not piece:
                continue
            if current and len(current) + len(piece) > limit:
                yield current
                current = piece
            else:
                current += piece
    if current:
        yield current


def _parse_segments(text: str) -> Iterator[TelegramTextSegment]:
    position = 0
    while position < len(text):
        start = text.find("```", position)
        if start < 0:
            yield TelegramTextSegment(kind="plain", text=text[position:])
            return

        if start > position:
            yield TelegramTextSegment(kind="plain", text=text[position:start])

        language_start = start + 3
        newline = text.find("\n", language_start)
        end = text.find("```", language_start if newline < 0 else newline + 1)
        if end < 0:
            yield TelegramTextSegment(kind="code", text=text[language_start:], language="")
            return

        if newline >= 0 and newline < end:
            language = text[language_start:newline].strip()
            code = text[newline + 1 : end]
        else:
            language = ""
            code = text[language_start:end]

        yield TelegramTextSegment(
            kind="code",
            text=code.strip("\n"),
            language=_clean_code_language(language),
        )
        position = end + 3


def _render_segment_pieces(segment: TelegramTextSegment, *, limit: int) -> Iterator[str]:
    if segment.kind == "code":
        yield from _render_code_pieces(segment.text, segment.language, limit=limit)
        return
    yield from _render_plain_pieces(segment.text, limit=limit)


def _render_plain_pieces(text: str, *, limit: int) -> Iterator[str]:
    for raw_piece in _adaptive_raw_pieces(text, _render_inline_markup, limit=limit):
        rendered = _render_inline_markup(raw_piece)
        if rendered:
            yield rendered


def _render_code_pieces(text: str, language: str, *, limit: int) -> Iterator[str]:
    def render(value: str) -> str:
        escaped = html.escape(value, quote=False)
        if language:
            return f'<pre><code class="language-{language}">{escaped}</code></pre>'
        return f"<pre>{escaped}</pre>"

    for raw_piece in _adaptive_raw_pieces(text, render, limit=limit):
        rendered = render(raw_piece)
        if rendered:
            yield rendered


def _adaptive_raw_pieces(
    text: str,
    renderer,
    *,
    limit: int,
) -> Iterator[str]:
    pending = [text]
    while pending:
        value = pending.pop(0)
        if not value:
            continue
        rendered = renderer(value)
        if len(rendered) <= limit:
            yield value
            continue

        split_at = _split_index(value)
        if split_at <= 0 or split_at >= len(value):
            split_at = max(1, min(len(value) - 1, limit // 6))
        first = value[:split_at]
        rest = value[split_at:]
        if rest:
            pending.insert(0, rest)
        if first:
            pending.insert(0, first)


def _split_index(text: str) -> int:
    midpoint = max(1, len(text) // 2)
    split_at = max(
        text.rfind("\n", 0, midpoint),
        text.rfind(". ", 0, midpoint),
        text.rfind(" ", 0, midpoint),
    )
    if split_at < midpoint // 2:
        split_at = midpoint
    return split_at


def _render_inline_markup(text: str) -> str:
    parts: list[str] = []
    position = 0
    for match in INLINE_MARKUP_RE.finditer(text):
        parts.append(html.escape(text[position : match.start()], quote=False))
        token = match.group(0)
        markdown_link = MARKDOWN_LINK_RE.fullmatch(token)
        if markdown_link:
            label, url = markdown_link.groups()
            parts.append(_render_html_link(label, url))
        elif token.startswith("`"):
            parts.append(f"<code>{html.escape(token[1:-1], quote=False)}</code>")
        elif token.startswith("||"):
            parts.append(
                f'<span class="tg-spoiler">{html.escape(token[2:-2], quote=False)}</span>'
            )
        elif token.startswith("**"):
            parts.append(f"<b>{html.escape(token[2:-2], quote=False)}</b>")
        else:
            url, trailing = _split_url_trailing_punctuation(token)
            parts.append(_render_html_link(DEFAULT_LINK_LABEL, url))
            parts.append(html.escape(trailing, quote=False))
        position = match.end()
    parts.append(html.escape(text[position:], quote=False))
    return "".join(parts)


def _render_html_link(label: str, url: str) -> str:
    clean_label = label.strip() or DEFAULT_LINK_LABEL
    clean_url, trailing = _split_url_trailing_punctuation(url.strip())
    if not re.match(r"(?i)^https?://", clean_url):
        return html.escape(label, quote=False)
    return (
        f'<a href="{html.escape(clean_url, quote=True)}">'
        f"{html.escape(clean_label, quote=False)}</a>"
        f"{html.escape(trailing, quote=False)}"
    )


def _split_url_trailing_punctuation(url: str) -> tuple[str, str]:
    trailing = ""
    while url and url[-1] in URL_TRAILING_PUNCTUATION:
        trailing = url[-1] + trailing
        url = url[:-1]
    return url, trailing


def _clean_code_language(language: str) -> str:
    value = language.strip().lower().split(maxsplit=1)[0] if language.strip() else ""
    if value in {"plain", "text", "txt"}:
        return ""
    if re.fullmatch(r"[a-z0-9_+#.-]{1,32}", value):
        return value
    return ""
