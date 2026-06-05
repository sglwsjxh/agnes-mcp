"""Smoke tests for the Agnes MCP server module."""

import asyncio
import inspect

import pytest

from agnes_mcp import server
from agnes_mcp.server import create_app, create_image_task, get_task, image_registry, mcp
from agnes_mcp.task_store import ImageTaskRegistry


class FakeImageClient:
    def __init__(self, image_url="https://example.com/out.png", gate=None):
        self.image_url = image_url
        self.gate = gate
        self.closed = False

    async def create_image(self, **_kwargs):
        if self.gate is not None:
            await self.gate.wait()
        return {"data": [{"url": self.image_url}]}

    async def close(self):
        self.closed = True


def test_server_imports_and_exports_mcp():
    assert mcp is not None


def test_exactly_three_tools_are_registered():
    tools = mcp._tool_manager._tools

    assert set(tools.keys()) == {"create_video_task", "create_image_task", "get_task"}
    assert len(tools) == 3
    assert "task_type" in inspect.signature(get_task).parameters


def test_get_task_requires_task_type():
    task_type = inspect.signature(get_task).parameters["task_type"]

    assert task_type.default is inspect.Parameter.empty


def test_image_registry_is_image_task_registry():
    assert isinstance(image_registry, ImageTaskRegistry)


def test_create_app_returns_mcp_instance():
    assert create_app() is mcp


@pytest.mark.asyncio
async def test_image_task_wait_true(monkeypatch):
    monkeypatch.setattr(server, "image_registry", ImageTaskRegistry())
    monkeypatch.setattr(server, "_make_client", lambda: FakeImageClient())

    result = await create_image_task("画一只猫", wait=True, timeout=1)

    assert result["data"][0]["url"] == "https://example.com/out.png"


@pytest.mark.asyncio
async def test_image_task_wait_false(monkeypatch):
    gate = asyncio.Event()
    monkeypatch.setattr(server, "image_registry", ImageTaskRegistry())
    monkeypatch.setattr(server, "_make_client", lambda: FakeImageClient(gate=gate))

    result = await asyncio.wait_for(create_image_task("画一只猫", wait=False), timeout=0.1)
    stored = server.image_registry.get("img_task_0001")

    assert result["task_id"] == "img_task_0001"
    assert result["status"] == "queued"
    assert stored is not None
    assert stored["status"] == "queued"

    gate.set()
    completed = await get_task(
        "img_task_0001",
        task_type="image",
        wait=True,
        timeout=1,
        poll_interval=0.01,
    )
    assert completed["data"][0]["url"] == "https://example.com/out.png"


@pytest.mark.asyncio
async def test_image_poll_until_done(monkeypatch):
    registry = ImageTaskRegistry()
    registry.create_task("img_task_0001", status="queued")
    monkeypatch.setattr(server, "image_registry", registry)

    async def complete_task():
        await asyncio.sleep(0.02)
        registry.update_task(
            "img_task_0001",
            status="completed",
            image_url="https://example.com/out.png",
            elapsed_seconds=0.02,
            response={"data": [{"url": "https://example.com/out.png"}]},
        )

    asyncio.create_task(complete_task())

    result = await get_task(
        "img_task_0001",
        task_type="image",
        wait=True,
        timeout=1,
        poll_interval=0.01,
    )

    assert result["data"][0]["url"] == "https://example.com/out.png"


@pytest.mark.asyncio
async def test_image_poll_timeout(monkeypatch):
    registry = ImageTaskRegistry()
    registry.create_task("img_task_0001", status="queued")
    monkeypatch.setattr(server, "image_registry", registry)

    result = await get_task(
        "img_task_0001",
        task_type="image",
        wait=True,
        timeout=0.01,
        poll_interval=0.01,
    )

    assert result["status"] == "timeout"
    assert result["task_id"] == "img_task_0001"
