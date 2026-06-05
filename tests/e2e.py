"""End-to-end tests through MCP tool functions with mocked Agnes HTTP."""

import httpx
import pytest

from agnes_mcp import server
from agnes_mcp.task_store import ImageTaskRegistry

BASE_URL = "https://apihub.agnes-ai.com/v1"


@pytest.mark.asyncio
async def test_full_image_creation_flow(respx_mock, monkeypatch):
    monkeypatch.setenv("AGNES_API_KEY", "test-key")
    monkeypatch.setattr(server, "image_registry", ImageTaskRegistry())
    respx_mock.post(f"{BASE_URL}/images/generations").mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/out.png"}]},
        )
    )

    created = await server.create_image_task("画一只猫", images=["https://example.com/in.png"])
    stored = server.image_registry.get("img_task_0001")
    fetched = await server.get_task("img_task_0001", task_type="image")

    assert created["data"][0]["url"] == "https://example.com/out.png"
    assert stored is not None
    assert stored["image_url"] == "https://example.com/out.png"
    assert fetched["data"][0]["url"] == "https://example.com/out.png"


@pytest.mark.asyncio
async def test_full_background_image_creation_flow(respx_mock, monkeypatch):
    monkeypatch.setenv("AGNES_API_KEY", "test-key")
    monkeypatch.setattr(server, "image_registry", ImageTaskRegistry())
    respx_mock.post(f"{BASE_URL}/images/generations").mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/background.png"}]},
        )
    )

    created = await server.create_image_task("画一只狗", wait=False)
    fetched = await server.get_task(
        "img_task_0001",
        task_type="image",
        wait=True,
        timeout=1,
        poll_interval=0.01,
    )

    assert created["status"] == "queued"
    assert created["task_id"] == "img_task_0001"
    assert fetched["data"][0]["url"] == "https://example.com/background.png"


@pytest.mark.asyncio
async def test_full_video_creation_flow_without_wait(respx_mock, monkeypatch):
    monkeypatch.setenv("AGNES_API_KEY", "test-key")
    respx_mock.post(f"{BASE_URL}/videos").mock(
        return_value=httpx.Response(
            200,
            json={"id": "video_task_001", "status": "queued"},
        )
    )
    respx_mock.get(f"{BASE_URL}/videos/video_task_001").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "video_task_001",
                "status": "completed",
                "video_url": "https://example.com/out.mp4",
            },
        )
    )

    created = await server.create_video_task("一片安静的湖")
    fetched = await server.get_task("video_task_001", task_type="video", wait=False)

    assert created["id"] == "video_task_001"
    assert created["status"] == "queued"
    assert fetched["status"] == "completed"
    assert fetched["video_url"] == "https://example.com/out.mp4"
