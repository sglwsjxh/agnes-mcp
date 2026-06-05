"""In-memory task registry for local Agnes image tasks."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ImageTaskRegistry:
    """Thread-safe registry for image generation task records."""

    def __init__(self):
        self._store: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._counter = 0

    def create_task(self, task_id: str, status: str, **fields: Any) -> dict[str, Any]:
        record = {
            "task_id": task_id,
            "status": status,
            "image_url": None,
            "error": None,
            "created_at": _utc_now_iso(),
            "completed_at": None,
            "elapsed_seconds": None,
            "response": None,
        }
        record.update(fields)

        with self._lock:
            self._store[task_id] = record

        return record.copy()

    def update_task(self, task_id: str, **changes: Any) -> dict[str, Any] | None:
        with self._lock:
            record = self._store.get(task_id)
            if record is None:
                return None

            record.update(changes)
            return record.copy()

    def register(self, task_id: str, result: dict) -> None:
        fields = {key: value for key, value in result.items() if key not in {"task_id", "status"}}
        self.create_task(task_id, result.get("status", "completed"), **fields)

    def get(self, task_id: str) -> dict | None:
        with self._lock:
            record = self._store.get(task_id)
            if record is None:
                return None

            return record.copy()

    def generate_id(self) -> str:
        with self._lock:
            self._counter += 1
            return f"img_task_{self._counter:04d}"


__all__ = ["ImageTaskRegistry"]
