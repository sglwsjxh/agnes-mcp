"""FastMCP server definition for agnes-mcp."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any

from mcp.server.fastmcp import FastMCP

from .task_store import ImageTaskRegistry

mcp = FastMCP("agnes-mcp")
image_registry = ImageTaskRegistry()


def create_app() -> FastMCP:
    """Return the configured FastMCP application."""
    return mcp


def _make_client():
    from .client import AgnesClient
    from .config import AgnesSettings

    return AgnesClient(AgnesSettings())


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def _run_image_background(
    task_id: str,
    prompt: str,
    images: list | None,
    size: str | None,
    negative_prompt: str | None,
    seed: int | None,
) -> None:
    started_at = time.perf_counter()
    client = _make_client()
    try:
        resp = await client.create_image(
            prompt=prompt,
            images=images,
            size=size,
            negative_prompt=negative_prompt,
            seed=seed,
        )
        elapsed_seconds = time.perf_counter() - started_at
        image_registry.update_task(
            task_id,
            status="completed",
            image_url=resp.get("data", [{}])[0].get("url"),
            error=None,
            completed_at=_utc_now_iso(),
            elapsed_seconds=elapsed_seconds,
            response=resp,
        )
    except BaseException as exc:
        elapsed_seconds = time.perf_counter() - started_at
        image_registry.update_task(
            task_id,
            status="failed",
            error=str(exc),
            completed_at=_utc_now_iso(),
            elapsed_seconds=elapsed_seconds,
        )
    finally:
        await client.close()


@mcp.tool()
async def create_video_task(
    prompt: str,
    images: list | None = None,
    mode: str | None = None,
    width: int | None = None,
    height: int | None = None,
    num_frames: int | None = None,
    frame_rate: float | None = None,
    negative_prompt: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    client = _make_client()
    try:
        result = await client.create_video(
            prompt=prompt,
            images=images,
            mode=mode,
            width=width,
            height=height,
            num_frames=num_frames,
            frame_rate=frame_rate,
            negative_prompt=negative_prompt,
            seed=seed,
        )
    finally:
        await client.close()

    return result


@mcp.tool()
async def create_image_task(
    prompt: str,
    images: list | None = None,
    size: str | None = None,
    negative_prompt: str | None = None,
    seed: int | None = None,
    wait: bool = True,
    timeout: int = 120,
) -> dict[str, Any]:
    task_id = image_registry.generate_id()
    if not wait:
        image_registry.create_task(task_id, status="queued")
        asyncio.create_task(
            _run_image_background(task_id, prompt, images, size, negative_prompt, seed)
        )
        return {
            "success": True,
            "task_id": task_id,
            "task_type": "image",
            "status": "queued",
        }

    started_at = time.perf_counter()
    client = _make_client()
    try:
        resp = await asyncio.wait_for(
            client.create_image(
                prompt=prompt,
                images=images,
                size=size,
                negative_prompt=negative_prompt,
                seed=seed,
            ),
            timeout=timeout,
        )
    finally:
        await client.close()

    elapsed_seconds = time.perf_counter() - started_at
    image_registry.create_task(
        task_id,
        status="completed",
        image_url=resp.get("data", [{}])[0].get("url"),
        completed_at=_utc_now_iso(),
        elapsed_seconds=elapsed_seconds,
        response=resp,
    )

    return resp


@mcp.tool()
async def get_task(
    task_id: str,
    task_type: str,
    wait: bool = False,
    timeout: int = 120,
    poll_interval: float = 2.0,
) -> dict[str, Any]:
    normalized_type = task_type.lower()
    if normalized_type == "image":
        started_at = time.monotonic()
        result = image_registry.get(task_id)
        if wait and result is not None:
            while result.get("status") == "queued":
                elapsed_seconds = time.monotonic() - started_at
                if elapsed_seconds > timeout:
                    return {"task_id": task_id, "status": "timeout", "error": f"Timed out waiting for image task {task_id}"}

                await asyncio.sleep(poll_interval)
                result = image_registry.get(task_id)

        if result is None:
            return {"task_id": task_id, "status": "not_found", "error": "This image task is not in the local registry."}

        return result.get("response", result)

    if normalized_type != "video":
        return {"task_id": task_id, "error": "task_type must be 'video' or 'image'.", "task_type": task_type}

    client = _make_client()
    try:
        if wait:
            resp = await client.wait_for_video(task_id, timeout=timeout, poll_interval=poll_interval)
            return resp.get("response", resp)
        return await client.get_video_task(task_id)
    finally:
        await client.close()


__all__ = ["create_app", "image_registry", "mcp"]
