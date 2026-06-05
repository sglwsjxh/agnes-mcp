"""Tests for the in-memory image task registry."""

from agnes_mcp.task_store import ImageTaskRegistry


def test_register_and_retrieve_image_task():
    registry = ImageTaskRegistry()
    result = {"image_url": "https://example.com/out.png"}

    registry.register("img_task_0001", result)

    stored = registry.get("img_task_0001")

    assert stored is not None
    assert stored["task_id"] == "img_task_0001"
    assert stored["status"] == "completed"
    assert stored["image_url"] == "https://example.com/out.png"


def test_missing_image_task_returns_none():
    registry = ImageTaskRegistry()

    assert registry.get("img_task_missing") is None


def test_generate_id_produces_unique_prefixed_ids():
    registry = ImageTaskRegistry()

    first_id = registry.generate_id()
    second_id = registry.generate_id()

    assert first_id == "img_task_0001"
    assert second_id == "img_task_0002"
    assert first_id != second_id


def test_create_task_then_update_completed_with_result():
    registry = ImageTaskRegistry()

    created = registry.create_task("img_task_0001", status="queued")
    updated = registry.update_task(
        "img_task_0001",
        status="completed",
        image_url="https://example.com/out.png",
        elapsed_seconds=1.25,
        response={"data": [{"url": "https://example.com/out.png"}]},
    )

    assert created["status"] == "queued"
    assert updated is not None
    assert updated["status"] == "completed"
    assert updated["image_url"] == "https://example.com/out.png"
    assert updated["elapsed_seconds"] == 1.25


def test_create_task_then_update_failed_with_error():
    registry = ImageTaskRegistry()

    registry.create_task("img_task_0001", status="queued")
    updated = registry.update_task(
        "img_task_0001",
        status="failed",
        error="boom",
    )

    assert updated is not None
    assert updated["status"] == "failed"
    assert updated["error"] == "boom"


def test_update_task_preserves_unmodified_fields():
    registry = ImageTaskRegistry()

    registry.create_task(
        "img_task_0001",
        status="queued",
        image_url="https://example.com/out.png",
        response={"ok": True},
    )

    registry.update_task("img_task_0001", status="completed")

    record = registry.get("img_task_0001")
    assert record is not None
    assert record["status"] == "completed"
    assert record["image_url"] == "https://example.com/out.png"
    assert record["response"] == {"ok": True}
