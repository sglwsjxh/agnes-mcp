"""HTTP client adapter for the Agnes API."""

from __future__ import annotations

import asyncio
import base64
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .config import AgnesSettings
from .errors import APIError, TimeoutError, ValidationError
from .models import (
    MIME_MAP,
    Base64MediaInput,
    MediaInputItem,
    PathMediaInput,
    TaskEnvelope,
    UrlMediaInput,
    resolve_mode,
)

IMAGE_MODEL = "agnes-image-2.1-flash"
MAX_IMAGE_BYTES = 20 * 1024 * 1024


class AgnesClient:
    """Async HTTP client for Agnes generation endpoints."""

    VIDEO_MODEL = "agnes-video-v2.0"

    def __init__(self, settings: AgnesSettings):
        self.settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.AGNES_BASE_URL,
            headers={"Authorization": f"Bearer {settings.AGNES_API_KEY}"},
            timeout=settings.AGNES_TIMEOUT_SECONDS,
        )

    async def create_image(
        self,
        prompt: str,
        images: list[MediaInputItem] | None = None,
        size: str | None = None,
        negative_prompt: str | None = None,
        seed: int | None = None,
    ) -> dict:
        """Generate an image from text, optionally guided by input images."""

        normalized_images = self._normalize_images(images or [])
        payload: dict[str, Any] = {
            "model": IMAGE_MODEL,
            "prompt": prompt,
            "extra_body": {"response_format": "url"},
        }

        if size is not None:
            payload["size"] = size
        if negative_prompt is not None:
            payload["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["seed"] = seed
        if normalized_images:
            payload["extra_body"]["image"] = normalized_images

        try:
            response = await self._client.post("images/generations", json=payload)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise TimeoutError("Agnes image generation request timed out") from exc
        except httpx.HTTPStatusError as exc:
            raise APIError(
                "Agnes API image generation failed",
                exc.response.status_code,
                exc.response.text,
            ) from exc

        return response.json()

    async def create_video(
        self,
        prompt: str,
        images: list | None = None,
        mode: str | None = None,
        width: int | None = None,
        height: int | None = None,
        num_frames: int | None = None,
        frame_rate: float | None = None,
        negative_prompt: str | None = None,
        seed: int | None = None,
    ) -> dict:
        """Submit a video creation task without polling for completion."""

        normalized_images = self._normalize_images(images or [])
        resolved_mode = self._resolve_video_mode(mode, len(normalized_images))
        payload: dict[str, Any] = {
            "model": self.VIDEO_MODEL,
            "prompt": prompt,
            "width": width if width is not None else 1152,
            "height": height if height is not None else 768,
            "num_frames": num_frames if num_frames is not None else 121,
            "frame_rate": frame_rate if frame_rate is not None else 24,
        }

        if negative_prompt is not None:
            payload["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["seed"] = seed

        if resolved_mode == "i2v" and normalized_images:
            payload["image"] = normalized_images[0]
        elif resolved_mode == "frames2v" and normalized_images:
            payload["extra_body"] = {
                "image": normalized_images,
                "mode": resolve_mode("frames2v"),
            }

        try:
            response = await self._client.post("/videos", json=payload)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise TimeoutError("Agnes video creation request timed out") from exc
        except httpx.HTTPStatusError as exc:
            raise APIError(
                "Agnes API video creation failed",
                exc.response.status_code,
                exc.response.text,
            ) from exc

        data = response.json()
        return data

    async def get_video_task(self, task_id: str) -> dict:
        """Fetch the latest status for a video generation task."""

        try:
            response = await self._client.get(f"/videos/{task_id}")
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise TimeoutError("Agnes video task status request timed out") from exc
        except httpx.HTTPStatusError as exc:
            raise APIError(
                "Agnes API video task lookup failed",
                exc.response.status_code,
                exc.response.text,
            ) from exc

        return response.json()

    async def wait_for_video(
        self,
        task_id: str,
        timeout: int = 120,
        poll_interval: float = 2.0,
    ) -> dict:
        """Poll a video task until it completes, fails, or times out."""

        started_at = datetime.now(timezone.utc)
        start_time = time.monotonic()
        poll_count = 0

        while True:
            elapsed_seconds = time.monotonic() - start_time
            remaining = timeout - elapsed_seconds
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for video task {task_id}")

            try:
                resp = await asyncio.wait_for(
                    self.get_video_task(task_id),
                    timeout=min(remaining, 30),
                )
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"Video task {task_id} status request timed out"
                ) from exc
            poll_count += 1
            elapsed_seconds = time.monotonic() - start_time
            status = resp.get("status", "queued")

            if status == "completed":
                video_url = resp.get("video_url") or resp.get("remixed_from_video_id")
                envelope = TaskEnvelope(
                    task_id=task_id,
                    task_type="video",
                    status="completed",
                    result={"video_url": video_url},
                    created_at=started_at,
                    completed_at=datetime.now(timezone.utc),
                    response=resp,
                    elapsed_seconds=elapsed_seconds,
                    poll_count=poll_count,
                )
                return {
                    "task_id": envelope.task_id,
                    "status": envelope.status,
                    "video_url": video_url,
                    "elapsed_seconds": envelope.elapsed_seconds,
                    "poll_count": envelope.poll_count,
                    "response": envelope.response,
                }

            if status in {"failed", "error", "cancelled"}:
                details = resp.get("error") or resp.get("message") or resp
                raise APIError(
                    f"Agnes video task {task_id} ended with status {status}: {details}",
                    200,
                    str(resp),
                )

            await asyncio.sleep(poll_interval)

    def _normalize_images(self, images: list) -> list[str]:
        """Normalize URL and base64 image inputs into Agnes payload strings."""

        normalized: list[str] = []
        for image in images:
            if isinstance(image, str):
                stripped = image.strip()
                if image.startswith(("http://", "https://")):
                    normalized.append(image)
                elif image.startswith("data:") or re.match(
                    r"^[A-Za-z0-9+/]*={0,2}$", stripped
                ):
                    Base64MediaInput(type="base64", data=image)
                    self._ensure_under_image_limit(image)
                    normalized.append(image)
                else:
                    raise ValidationError(
                        "Invalid image string: must be a URL or base64 data"
                    )
            elif isinstance(image, UrlMediaInput):
                normalized.append(image.url)
            elif isinstance(image, Base64MediaInput):
                normalized.append(
                    self._normalize_base64_image(image.data, image.media_type)
                )
            elif isinstance(image, PathMediaInput):
                normalized.append(self._normalize_path_image(image.path))
            elif isinstance(image, dict):
                normalized.append(self._normalize_image_dict(image))
            else:
                raise ValidationError(
                    "image must be a URL, base64 input, or media dict"
                )
        return normalized

    async def close(self):
        await self._client.aclose()

    def _resolve_video_mode(self, mode: str | None, image_count: int) -> str:
        if mode is not None:
            if mode not in {"t2v", "i2v", "frames2v"}:
                raise ValidationError(f"Unsupported video mode: {mode}")
            return mode
        if image_count == 0:
            return "t2v"
        if image_count == 1:
            return "i2v"
        return "frames2v"

    def _normalize_image_dict(self, image: dict[str, Any]) -> str:
        image_type = image.get("type")
        if image_type == "url":
            return UrlMediaInput.model_validate(image).url
        if image_type == "base64":
            media = Base64MediaInput.model_validate(image)
            return self._normalize_base64_image(media.data, media.media_type)
        if image_type == "path":
            media = PathMediaInput.model_validate(image)
            return self._normalize_path_image(media.path)
        raise ValidationError("image dict type must be 'url', 'base64', or 'path'")

    def _normalize_base64_image(self, data: str, media_type: str) -> str:
        self._ensure_under_image_limit(data)
        if data.startswith("data:"):
            return data
        return f"data:{media_type};base64,{data}"

    def _normalize_path_image(self, path: str) -> str:
        image_path = Path(path).expanduser()
        if not image_path.is_file():
            raise ValidationError(f"path file not found: {image_path.name}")

        if image_path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValidationError(
                f"Image file exceeds the 20MB size limit: {image_path.name}"
            )

        mime = MIME_MAP.get(image_path.suffix.lower())
        if mime is None:
            raise ValidationError(f"Unsupported image extension: {image_path.name}")

        encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        return f"data:{mime};base64,{encoded}"

    def _ensure_under_image_limit(self, data: str) -> None:
        b64_data = data.partition(";base64,")[2] if data.startswith("data:") else data
        compact = "".join(b64_data.split())
        padding = len(compact) - len(compact.rstrip("="))
        estimated_size = (len(compact) * 3 // 4) - padding

        if estimated_size > MAX_IMAGE_BYTES:
            raise ValidationError("Image input exceeds the 20MB decoded size limit")


__all__ = ["AgnesClient"]
