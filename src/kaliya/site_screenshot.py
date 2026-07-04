from __future__ import annotations

import hashlib
import re
import shutil
import asyncio
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, ImageFilter, ImageStat

from kaliya.config import Settings

SCREENSHOT_WIDTH = 390
SCREENSHOT_HEIGHT = 844
SCREENSHOT_TIMEOUT_MS = 35_000


class SiteScreenshotError(RuntimeError):
    pass


@dataclass(frozen=True)
class SiteScreenshot:
    path: Path
    url: str


async def capture_site_screenshot(url: str, settings: Settings) -> SiteScreenshot:
    clean_url = _validate_public_url(url)
    target_dir = generated_screenshots_dir(settings)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / _screenshot_filename(clean_url)

    try:
        await _capture_with_node_playwright(clean_url, path)
        return SiteScreenshot(path=path, url=clean_url)
    except SiteScreenshotError:
        raise
    except Exception:
        pass

    try:
        await _capture_with_playwright(clean_url, path)
        return SiteScreenshot(path=path, url=clean_url)
    except ImportError:
        pass
    except Exception:
        pass

    await _capture_with_system_browser(clean_url, path)
    return SiteScreenshot(path=path, url=clean_url)


async def _capture_with_playwright(url: str, path: Path) -> None:
    from playwright.async_api import async_playwright

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        page = await browser.new_page(
            viewport={"width": SCREENSHOT_WIDTH, "height": SCREENSHOT_HEIGHT},
            device_scale_factor=2,
            is_mobile=True,
        )
        try:
            await page.goto(
                url,
                wait_until="networkidle",
                timeout=SCREENSHOT_TIMEOUT_MS,
            )
            await page.wait_for_timeout(1200)
            await page.screenshot(path=str(path), full_page=False, type="png")
        finally:
            await page.close()
            await browser.close()


async def _capture_with_system_browser(url: str, path: Path) -> None:
    browser = _find_system_browser()
    if browser is None:
        raise SiteScreenshotError(
            "Не нашла headless-браузер для скриншота. Нужен firefox, chromium или chrome."
        )

    kind, executable = browser
    if kind == "firefox":
        command = [
            executable,
            "--headless",
            "--screenshot",
            str(path),
            "--window-size",
            f"{SCREENSHOT_WIDTH},{SCREENSHOT_HEIGHT}",
            url,
        ]
    else:
        command = [
            executable,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--screenshot={path}",
            f"--window-size={SCREENSHOT_WIDTH},{SCREENSHOT_HEIGHT}",
            url,
        ]

    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=SCREENSHOT_TIMEOUT_MS / 1000 + 10,
        )
    except TimeoutError as exc:
        raise SiteScreenshotError("Браузер слишком долго снимал скриншот.") from exc

    if process.returncode != 0:
        details = stderr.decode("utf-8", errors="replace").strip()
        raise SiteScreenshotError(f"Браузер не смог снять скриншот: {details}")
    if not path.is_file() or path.stat().st_size == 0:
        raise SiteScreenshotError("Браузер не создал файл скриншота.")


async def _capture_with_node_playwright(url: str, path: Path) -> None:
    node_modules = _find_node_playwright_modules()
    if node_modules is None or shutil.which("node") is None:
        raise ImportError("Node Playwright is not available")

    browser = _find_system_browser()
    chrome_path = browser[1] if browser and browser[0] == "chrome" else ""
    candidates_dir = path.parent / f"{path.stem}-candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    script = _node_playwright_script()
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as file:
        file.write(script)
        script_path = Path(file.name)

    env = os.environ.copy()
    env["NODE_PATH"] = node_modules
    env["GIFRS_SCREENSHOT_URL"] = url
    env["GIFRS_SCREENSHOT_DIR"] = str(candidates_dir)
    env["GIFRS_SCREENSHOT_WIDTH"] = str(SCREENSHOT_WIDTH)
    env["GIFRS_SCREENSHOT_HEIGHT"] = str(SCREENSHOT_HEIGHT)
    if chrome_path:
        env["GIFRS_CHROME_PATH"] = chrome_path

    try:
        process = await asyncio.create_subprocess_exec(
            "node",
            str(script_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=SCREENSHOT_TIMEOUT_MS / 1000 + 25,
        )
    finally:
        script_path.unlink(missing_ok=True)

    if process.returncode != 0:
        details = stderr.decode("utf-8", errors="replace").strip()
        raise SiteScreenshotError(f"Интерактивный скриншот не получился: {details}")

    candidates = [
        Path(line.strip())
        for line in stdout.decode("utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    candidates = [candidate for candidate in candidates if candidate.is_file()]
    if not candidates:
        raise SiteScreenshotError("Интерактивный скриншот не создал ни одного кадра.")

    best = _best_screenshot_candidate(candidates)
    shutil.copy2(best, path)
    for candidate in candidates:
        with contextlib_suppress_os_error():
            candidate.unlink()
    with contextlib_suppress_os_error():
        candidates_dir.rmdir()


def _node_playwright_script() -> str:
    return r"""
const { chromium } = require('playwright');
const path = require('path');

const url = process.env.GIFRS_SCREENSHOT_URL;
const outDir = process.env.GIFRS_SCREENSHOT_DIR;
const width = Number(process.env.GIFRS_SCREENSHOT_WIDTH || 390);
const height = Number(process.env.GIFRS_SCREENSHOT_HEIGHT || 844);
const chromePath = process.env.GIFRS_CHROME_PATH || undefined;

async function save(page, name, outputs) {
  const file = path.join(outDir, `${String(outputs.length + 1).padStart(2, '0')}-${name}.png`);
  await page.screenshot({ path: file, fullPage: false, type: 'png' });
  outputs.push(file);
}

async function clickFirstVisibleControl(page) {
  const selectors = 'button, [role=button], a, input[type=button], input[type=submit], [onclick]';
  for (const frame of page.frames()) {
    const items = frame.locator(selectors);
    const count = await items.count().catch(() => 0);
    for (let i = 0; i < Math.min(count, 20); i += 1) {
      const item = items.nth(i);
      const visible = await item.isVisible().catch(() => false);
      if (!visible) continue;
      const box = await item.boundingBox().catch(() => null);
      if (!box || box.width < 12 || box.height < 12) continue;
      await item.scrollIntoViewIfNeeded().catch(() => {});
      await item.click({ timeout: 2500, force: true }).catch(() => {});
      return true;
    }
  }
  return false;
}

async function clickViewportPoints(page, outputs) {
  const points = [
    [width / 2, height * 0.50],
    [width / 2, height * 0.32],
    [width * 0.25, height * 0.55],
    [width * 0.75, height * 0.55],
    [width / 2, height * 0.74],
  ];
  for (let i = 0; i < points.length; i += 1) {
    const [x, y] = points[i];
    await page.mouse.click(x, y).catch(() => {});
    await page.waitForTimeout(900);
    await save(page, `point-${i + 1}`, outputs);
  }
}

(async () => {
  const browser = await chromium.launch({
    executablePath: chromePath,
    args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });
  const page = await browser.newPage({
    viewport: { width, height },
    deviceScaleFactor: 2,
    isMobile: true,
    hasTouch: true,
  });
  page.setDefaultTimeout(4000);
  const outputs = [];
  try {
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 35000 });
    await page.waitForLoadState('networkidle', { timeout: 15000 }).catch(() => {});
    await page.waitForTimeout(3000);
    await save(page, 'loaded', outputs);

    for (let i = 0; i < 3; i += 1) {
      const clicked = await clickFirstVisibleControl(page);
      if (!clicked) break;
      await page.waitForTimeout(1600);
      await save(page, `button-${i + 1}`, outputs);
    }

    await clickViewportPoints(page, outputs);
  } finally {
    await browser.close();
  }
  for (const output of outputs) console.log(output);
})().catch(error => {
  console.error(error && error.stack ? error.stack : String(error));
  process.exit(1);
});
"""


def _best_screenshot_candidate(paths: list[Path]) -> Path:
    return max(paths, key=_screenshot_score)


def _screenshot_score(path: Path) -> float:
    try:
        image = Image.open(path).convert("RGB")
    except OSError:
        return -1.0
    image.thumbnail((240, 520))
    gray = image.convert("L")
    stat = ImageStat.Stat(gray)
    mean = stat.mean[0]
    variance = stat.var[0]
    edge_mean = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0]
    color_variance = sum(ImageStat.Stat(image).var)
    exposure_penalty = abs(mean - 120) * 0.7
    return variance + edge_mean * 18 + color_variance * 0.05 - exposure_penalty


def _find_node_playwright_modules() -> str | None:
    candidates = [
        Path.cwd() / "node_modules" / "playwright" / "package.json",
        Path.home() / ".npm" / "_npx",
    ]
    local_package = candidates[0]
    if local_package.is_file():
        return str(local_package.parent.parent)

    npx_root = candidates[1]
    if npx_root.is_dir():
        for package in sorted(npx_root.glob("*/node_modules/playwright/package.json")):
            return str(package.parent.parent)
    return None


def _find_system_browser() -> tuple[str, str] | None:
    chrome_candidates = (
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        str(Path.home() / ".cache/ms-playwright/chromium-1223/chrome-linux64/chrome"),
    )
    for candidate in chrome_candidates:
        executable = shutil.which(candidate) or (candidate if Path(candidate).is_file() else None)
        if executable:
            return ("chrome", executable)

    firefox = shutil.which("firefox")
    if firefox:
        return ("firefox", firefox)
    return None


class contextlib_suppress_os_error:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, traceback):
        return exc_type is not None and issubclass(exc_type, OSError)


def generated_screenshots_dir(settings: Settings) -> Path:
    workspace_root = settings.workspace_root.resolve()
    generated_dir = settings.generated_dir
    base = generated_dir if generated_dir.is_absolute() else workspace_root / generated_dir
    target = (base / "screenshots").resolve()
    if not _is_inside(workspace_root, target):
        raise SiteScreenshotError("KALIYA_GENERATED_DIR должен быть внутри workspace.")
    return target


def _validate_public_url(url: str) -> str:
    clean_url = url.strip()
    parsed = urlparse(clean_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise SiteScreenshotError("Нужна публичная http/https ссылка на мини-сайт.")
    return clean_url


def _screenshot_filename(url: str) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    digest = hashlib.blake2b(url.encode("utf-8"), digest_size=4).hexdigest()
    slug = _ascii_slug(urlparse(url).netloc + "-" + urlparse(url).path) or "site"
    return f"{timestamp}-{digest}-{slug}.png"


def _ascii_slug(text: str) -> str:
    lowered = text.lower().encode("ascii", errors="ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    return slug[:48].strip("-")


def _is_inside(root: Path, path: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True
