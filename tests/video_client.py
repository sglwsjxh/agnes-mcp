"""Tests for Agnes video client payload mapping."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import respx

from agnes_mcp.client import AgnesClient
from agnes_mcp.config import AgnesSettings
from agnes_mcp.errors import APIError, TimeoutError

BASE_URL = "https://agnes.test/v1"


def make_client() -> AgnesClient:
    settings = AgnesSettings(
        AGNES_API_KEY="test-key",
        AGNES_BASE_URL=BASE_URL,
        _env_file=None,
    )
    return AgnesClient(settings)


def mock_video_response(task_id: str = "task_video_123") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": task_id,
            "object": "video",
            "model": "agnes-video-v2.0",
            "status": "queued",
            "progress": 0,
        },
    )


def last_payload(route: respx.Route) -> dict:
    return json.loads(route.calls.last.request.content)


@pytest.mark.asyncio
@respx.mock
async def test_t2v_payload_has_prompt_and_no_image_fields():
    route = respx.post(f"{BASE_URL}/videos").mock(return_value=mock_video_response())
    client = make_client()

    try:
        result = await client.create_video("a quiet lake")
    finally:
        await client.close()

    payload = last_payload(route)
    assert payload["model"] == "agnes-video-v2.0"
    assert payload["prompt"] == "a quiet lake"
    assert "image" not in payload
    assert "extra_body" not in payload
    assert result["id"] == "task_video_123"


@pytest.mark.asyncio
@respx.mock
async def test_i2v_one_url_image_uses_top_level_image():
    route = respx.post(f"{BASE_URL}/videos").mock(return_value=mock_video_response())
    image_url = "https://example.com/start.png"
    client = make_client()

    try:
        await client.create_video("animate it", images=[{"type": "url", "url": image_url}])
    finally:
        await client.close()

    payload = last_payload(route)
    assert payload["image"] == image_url
    assert "extra_body" not in payload


@pytest.mark.asyncio
@respx.mock
async def test_i2v_one_base64_image_uses_data_uri():
    route = respx.post(f"{BASE_URL}/videos").mock(return_value=mock_video_response())
    client = make_client()

    try:
        await client.create_video(
            "animate it",
            images=[{"type": "base64", "data": "dGVzdA==", "media_type": "image/jpeg"}],
        )
    finally:
        await client.close()

    payload = last_payload(route)
    assert payload["image"] == "data:image/jpeg;base64,dGVzdA=="
    assert "extra_body" not in payload


@pytest.mark.asyncio
@respx.mock
async def test_frames2v_two_images_use_extra_body_keyframes():
    route = respx.post(f"{BASE_URL}/videos").mock(return_value=mock_video_response())
    images = [
        {"type": "url", "url": "https://example.com/first.png"},
        {"type": "url", "url": "https://example.com/last.png"},
    ]
    client = make_client()

    try:
        await client.create_video("connect the moments", images=images)
    finally:
        await client.close()

    payload = last_payload(route)
    assert "image" not in payload
    assert payload["extra_body"] == {
        "image": ["https://example.com/first.png", "https://example.com/last.png"],
        "mode": "keyframes",
    }


@pytest.mark.asyncio
@respx.mock
async def test_http_error_raises_api_error():
    respx.post(f"{BASE_URL}/videos").mock(
        return_value=httpx.Response(500, text="boom")
    )
    client = make_client()

    try:
        with pytest.raises(APIError) as exc_info:
            await client.create_video("broken")
    finally:
        await client.close()

    assert exc_info.value.status_code == 500
    assert exc_info.value.response_body == "boom"


@pytest.mark.asyncio
@respx.mock
async def test_create_video_timeout_raises_custom_timeout_error():
    respx.post(f"{BASE_URL}/videos").mock(
        side_effect=httpx.ReadTimeout("request timed out")
    )
    client = make_client()

    try:
        with pytest.raises(TimeoutError):
            await client.create_video("slow")
    finally:
        await client.close()


@pytest.mark.asyncio
@respx.mock
async def test_missing_mode_defaults_from_image_count():
    route = respx.post(f"{BASE_URL}/videos").mock(return_value=mock_video_response())
    client = make_client()

    try:
        await client.create_video(
            "use one image",
            images=[{"type": "url", "url": "https://example.com/only.png"}],
            mode=None,
        )
    finally:
        await client.close()

    payload = last_payload(route)
    assert payload["image"] == "https://example.com/only.png"
    assert "extra_body" not in payload


@pytest.mark.asyncio
@respx.mock
async def test_response_id_is_extracted_as_task_id():
    respx.post(f"{BASE_URL}/videos").mock(
        return_value=mock_video_response("task_custom_456")
    )
    client = make_client()

    try:
        result = await client.create_video("extract this id")
    finally:
        await client.close()

    assert result["id"] == "task_custom_456"
    assert result["status"] == "queued"


@pytest.mark.asyncio
@respx.mock
async def test_get_video_task_fetches_single_status():
    respx.get(f"{BASE_URL}/videos/task_1").mock(
        return_value=httpx.Response(
            200,
            json={"id": "task_1", "status": "in_progress", "progress": 50},
        )
    )
    client = make_client()

    try:
        result = await client.get_video_task("task_1")
    finally:
        await client.close()

    assert result == {"id": "task_1", "status": "in_progress", "progress": 50}


@pytest.mark.asyncio
@respx.mock
async def test_wait_for_video_polls_until_completed():
    route = respx.get(f"{BASE_URL}/videos/task_1").mock(
        side_effect=[
            httpx.Response(200, json={"id": "task_1", "status": "queued", "progress": 0}),
            httpx.Response(
                200,
                json={
                    "id": "task_1",
                    "status": "in_progress",
                    "progress": 50,
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "task_1",
                    "status": "completed",
                    "video_url": "https://example.com/out.mp4",
                    "progress": 100,
                },
            ),
        ]
    )
    client = make_client()

    try:
        result = await client.wait_for_video("task_1", timeout=30, poll_interval=0.01)
    finally:
        await client.close()

    assert route.call_count == 3
    assert result["task_id"] == "task_1"
    assert result["status"] == "completed"
    assert result["video_url"] == "https://example.com/out.mp4"
    assert result["poll_count"] == 3
    assert result["elapsed_seconds"] is not None
    assert result["response"]["progress"] == 100


@pytest.mark.asyncio
@respx.mock
async def test_wait_for_video_timeout_exceeded():
    respx.get(f"{BASE_URL}/videos/task_timeout").mock(
        return_value=httpx.Response(
            200,
            json={"id": "task_timeout", "status": "queued", "progress": 0},
        )
    )
    client = make_client()

    try:
        with pytest.raises(TimeoutError):
            await client.wait_for_video("task_timeout", timeout=0, poll_interval=0.01)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_wait_for_video_status_request_timeout(monkeypatch):
    client = make_client()

    async def slow_get_video_task(task_id: str) -> dict:
        await asyncio.sleep(1)
        return {"id": task_id, "status": "queued"}

    monkeypatch.setattr(client, "get_video_task", slow_get_video_task)

    try:
        with pytest.raises(TimeoutError, match="status request timed out"):
            await client.wait_for_video("task_slow", timeout=0.01, poll_interval=0.01)
    finally:
        await client.close()


@pytest.mark.asyncio
@respx.mock
async def test_wait_for_video_failed_status_raises_api_error():
    respx.get(f"{BASE_URL}/videos/task_failed").mock(
        return_value=httpx.Response(
            200,
            json={"id": "task_failed", "status": "failed", "error": "render failed"},
        )
    )
    client = make_client()

    try:
        with pytest.raises(APIError) as exc_info:
            await client.wait_for_video("task_failed", timeout=30, poll_interval=0.01)
    finally:
        await client.close()

    assert "failed" in str(exc_info.value)
    assert "render failed" in str(exc_info.value)
