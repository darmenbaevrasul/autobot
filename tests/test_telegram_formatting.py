from __future__ import annotations

from kaliya.telegram_formatting import telegram_html_chunks


def test_telegram_html_chunks_render_copyable_plain_code_block() -> None:
    text = "Промпт:\n\n```text\ncopy <this> & use it\n```"

    chunks = list(telegram_html_chunks(text))

    rendered = "".join(chunks)
    assert "```" not in rendered
    assert "language-text" not in rendered
    assert "<pre>copy &lt;this&gt; &amp; use it</pre>" in rendered


def test_telegram_html_chunks_render_bold_inline_code_and_spoiler() -> None:
    text = "**Жирный** `код` ||скрыто|| <raw>"

    rendered = "".join(telegram_html_chunks(text))

    assert "<b>Жирный</b>" in rendered
    assert "<code>код</code>" in rendered
    assert '<span class="tg-spoiler">скрыто</span>' in rendered
    assert "&lt;raw&gt;" in rendered


def test_telegram_html_chunks_render_markdown_link() -> None:
    text = "Вот [пример сайта](https://demo.gifrs.uz/?a=1&b=2)"

    rendered = "".join(telegram_html_chunks(text))

    assert (
        '<a href="https://demo.gifrs.uz/?a=1&amp;b=2">пример сайта</a>'
        in rendered
    )
    assert "[пример сайта]" not in rendered


def test_telegram_html_chunks_hide_bare_url_in_plain_text() -> None:
    text = "Вот пример: https://demo.gifrs.uz/path."

    rendered = "".join(telegram_html_chunks(text))

    assert rendered == 'Вот пример: <a href="https://demo.gifrs.uz/path">ссылка</a>.'


def test_telegram_html_chunks_keep_raw_url_inside_code_block() -> None:
    text = "Скопируй:\n``` \nhttps://demo.gifrs.uz/path?a=1&b=2\n```"

    rendered = "".join(telegram_html_chunks(text))

    assert (
        "<pre>https://demo.gifrs.uz/path?a=1&amp;b=2</pre>"
        in rendered
    )
    assert '<a href=' not in rendered


def test_telegram_html_chunks_split_long_code_without_raw_fences() -> None:
    text = "```python\n" + ("print('&')\n" * 1000) + "```"

    chunks = list(telegram_html_chunks(text, limit=500))

    assert len(chunks) > 1
    assert all(len(chunk) <= 500 for chunk in chunks)
    assert all("```" not in chunk for chunk in chunks)
    assert all(chunk.startswith('<pre><code class="language-python">') for chunk in chunks)
