from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import httpx

from kaliya.config import Settings


@dataclass(frozen=True)
class GifrsAdvancedAiJob:
    id: str
    status: str
    phase: str
    site_id: str | None = None
    slug: str | None = None
    preview_url: str | None = None
    public_url: str | None = None
    error: str | None = None


class GifrsApiClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def create_advanced_ai_job(
        self,
        *,
        prompt: str,
        locale: str = "ru",
        artifact_type: str = "gift_site_2d",
    ) -> GifrsAdvancedAiJob:
        payload = {"prompt": prompt, "locale": locale, "artifact_type": artifact_type}
        data = await self._request("POST", "/v1/internal/gifrs-bot/advanced-ai/jobs", json=payload)
        return _job_from_payload(data)

    async def get_advanced_ai_job(self, job_id: str) -> GifrsAdvancedAiJob:
        data = await self._request("GET", f"/v1/internal/gifrs-bot/advanced-ai/jobs/{job_id}")
        return _job_from_payload(data)

    async def publish_advanced_ai_job(self, job_id: str) -> GifrsAdvancedAiJob:
        data = await self._request(
            "POST",
            f"/v1/internal/gifrs-bot/advanced-ai/jobs/{job_id}/publish",
        )
        return _job_from_payload(data)

    async def create_publish_site(
        self,
        *,
        prompt: str,
        locale: str = "ru",
        artifact_type: str = "gift_site_2d",
    ) -> GifrsAdvancedAiJob:
        job = await self.create_advanced_ai_job(
            prompt=prompt,
            locale=locale,
            artifact_type=artifact_type,
        )
        deadline = time.monotonic() + self._settings.gifrs_site_job_timeout_seconds
        while job.status not in {"success", "failed"}:
            if time.monotonic() >= deadline:
                raise RuntimeError("GifRS Advanced AI job timed out.")
            await asyncio.sleep(self._settings.gifrs_site_poll_seconds)
            job = await self.get_advanced_ai_job(job.id)

        if job.status != "success":
            detail = job.error or job.phase or "Advanced AI job failed."
            raise RuntimeError(detail)

        published = await self.publish_advanced_ai_job(job.id)
        if not published.public_url:
            raise RuntimeError("GifRS API did not return public_url after publish.")
        return published

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        base_url = (self._settings.gifrs_api_base_url or "").strip().rstrip("/")
        token = (self._settings.gifrs_bot_internal_token or "").strip()
        if not base_url or not token:
            raise RuntimeError("GIFRS_API_BASE_URL and GIFRS_BOT_INTERNAL_TOKEN are required.")

        timeout = httpx.Timeout(30.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.request(
                method,
                f"{base_url}{path}",
                headers={"x-gifrs-bot-token": token},
                json=json,
            )
        if response.status_code >= 400:
            raise RuntimeError(_error_detail(response))
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("GifRS API returned an invalid response.")
        return payload


def _job_from_payload(payload: dict[str, Any]) -> GifrsAdvancedAiJob:
    return GifrsAdvancedAiJob(
        id=str(payload.get("id") or ""),
        site_id=_optional_str(payload.get("site_id")),
        status=str(payload.get("status") or ""),
        phase=str(payload.get("phase") or ""),
        slug=_optional_str(payload.get("slug")),
        preview_url=_optional_str(payload.get("preview_url")),
        public_url=_optional_str(payload.get("public_url")),
        error=_optional_str(payload.get("error")),
    )


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return f"GifRS API returned HTTP {response.status_code}."
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return f"GifRS API returned HTTP {response.status_code}."
