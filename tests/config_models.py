"""Tests for config, errors, and models modules."""

from datetime import datetime, timezone

import pytest
from pydantic import TypeAdapter
from pydantic import ValidationError as PydanticValidationError

from agnes_mcp.config import AgnesSettings
from agnes_mcp.errors import ConfigError
from agnes_mcp.errors import ValidationError as AgnesValidationError
from agnes_mcp.models import (
    MODE_MAPPER,
    Base64MediaInput,
    ImageResult,
    MediaInputItem,
    PathMediaInput,
    TaskEnvelope,
    UrlMediaInput,
    VideoCreateResult,
    resolve_mode,
)

# ── AgnesSettings ─────────────────────────────────────────────────────


class TestAgnesSettings:
    """Tests for ``AgnesSettings`` configuration loading."""

    def test_reads_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("AGNES_API_KEY", "test-key-123")
        settings = AgnesSettings(_env_file=None)
        assert settings.AGNES_API_KEY == "test-key-123"
        assert settings.AGNES_BASE_URL == "https://apihub.agnes-ai.com/v1"
        assert settings.AGNES_TIMEOUT_SECONDS == 120

    def test_missing_api_key_raises_config_error(self, monkeypatch):
        monkeypatch.delenv("AGNES_API_KEY", raising=False)
        with pytest.raises(ConfigError):
            AgnesSettings(_env_file=None)

    def test_custom_base_url(self, monkeypatch):
        monkeypatch.setenv("AGNES_API_KEY", "test-key")
        monkeypatch.setenv("AGNES_BASE_URL", "https://custom.example.com")
        settings = AgnesSettings(_env_file=None)
        assert settings.AGNES_BASE_URL == "https://custom.example.com"

    def test_custom_timeout(self, monkeypatch):
        monkeypatch.setenv("AGNES_API_KEY", "test-key")
        monkeypatch.setenv("AGNES_TIMEOUT_SECONDS", "300")
        settings = AgnesSettings(_env_file=None)
        assert settings.AGNES_TIMEOUT_SECONDS == 300


# ── MediaInputItem ────────────────────────────────────────────────────


class TestMediaInputItem:
    """Tests for ``MediaInputItem`` discriminated union and validators."""

    def test_url_media(self):
        item = UrlMediaInput(type="url", url="https://example.com/image.png")
        assert item.type == "url"
        assert item.url == "https://example.com/image.png"

    def test_url_media_rejects_invalid_url(self):
        with pytest.raises(AgnesValidationError):
            UrlMediaInput(type="url", url="not-a-url")

    def test_base64_media_raw(self):
        item = Base64MediaInput(type="base64", data="dGVzdCBkYXRh")
        assert item.type == "base64"
        assert item.data == "dGVzdCBkYXRh"
        assert item.media_type == "image/png"

    def test_base64_media_data_uri(self):
        uri = "data:image/jpeg;base64,/9j/4AAQSkZJRg=="
        item = Base64MediaInput(type="base64", data=uri)
        assert item.data == uri

    def test_base64_media_custom_media_type(self):
        item = Base64MediaInput(
            type="base64",
            data="dGVzdA==",
            media_type="image/jpeg",
        )
        assert item.media_type == "image/jpeg"

    def test_base64_rejects_invalid_chars(self):
        with pytest.raises(AgnesValidationError):
            Base64MediaInput(type="base64", data="invalid!!!base64!!")

    def test_base64_rejects_malformed_data_uri(self):
        with pytest.raises(AgnesValidationError):
            Base64MediaInput(type="base64", data="data:image/png,raw-data")

    def test_base64_rejects_data_uri_empty_base64_part(self):
        with pytest.raises(AgnesValidationError):
            Base64MediaInput(type="base64", data="data:image/png;base64,")

    def test_base64_rejects_data_uri_invalid_base64_part(self):
        with pytest.raises(AgnesValidationError):
            Base64MediaInput(type="base64", data="data:image/png;base64,abcd=")

    def test_path_media_valid_existing_file(self, tmp_path):
        image_path = tmp_path / "image.png"
        image_path.write_bytes(b"png")

        item = PathMediaInput(type="path", path=str(image_path))

        assert item.type == "path"
        assert item.path == str(image_path)

    def test_path_media_missing_file_raises_validation_error(self, tmp_path):
        with pytest.raises(AgnesValidationError):
            PathMediaInput(type="path", path=str(tmp_path / "missing.png"))

    def test_discriminated_union_url(self):
        adapter = TypeAdapter(MediaInputItem)
        item = adapter.validate_python(
            {"type": "url", "url": "https://example.com/img.png"}
        )
        assert isinstance(item, UrlMediaInput)
        assert item.url == "https://example.com/img.png"

    def test_discriminated_union_base64(self):
        adapter = TypeAdapter(MediaInputItem)
        item = adapter.validate_python(
            {"type": "base64", "data": "dGVzdA=="}
        )
        assert isinstance(item, Base64MediaInput)
        assert item.data == "dGVzdA=="

    def test_discriminated_union_path(self, tmp_path):
        image_path = tmp_path / "image.png"
        image_path.write_bytes(b"png")
        adapter = TypeAdapter(MediaInputItem)

        item = adapter.validate_python({"type": "path", "path": str(image_path)})

        assert isinstance(item, PathMediaInput)
        assert item.path == str(image_path)

    def test_discriminated_union_invalid_type(self):
        adapter = TypeAdapter(MediaInputItem)
        with pytest.raises(PydanticValidationError):
            adapter.validate_python({"type": "invalid"})


# ── Mode mapper ───────────────────────────────────────────────────────


class TestModeMapper:
    """Tests for ``MODE_MAPPER`` and ``resolve_mode``."""

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [
            ("t2v", "ti2vid"),
            ("i2v", "ti2vid"),
            ("frames2v", "keyframes"),
            ("t2i", None),
            ("i2i", None),
        ],
    )
    def test_resolve_mode(self, mode, expected):
        assert resolve_mode(mode) == expected

    def test_unknown_mode_returns_none(self):
        assert resolve_mode("unknown_mode") is None

    def test_mapper_dict_values(self):
        assert MODE_MAPPER["t2v"] == "ti2vid"
        assert MODE_MAPPER["i2v"] == "ti2vid"
        assert MODE_MAPPER["frames2v"] == "keyframes"
        assert MODE_MAPPER["t2i"] is None
        assert MODE_MAPPER["i2i"] is None


# ── TaskEnvelope ──────────────────────────────────────────────────────


class TestTaskEnvelope:
    """Tests for ``TaskEnvelope`` serialization and validation."""

    def test_minimal_construction(self):
        now = datetime.now(timezone.utc)
        envelope = TaskEnvelope(
            task_id="task-123",
            task_type="video",
            status="queued",
            created_at=now,
        )
        assert envelope.task_id == "task-123"
        assert envelope.task_type == "video"
        assert envelope.status == "queued"
        assert envelope.created_at == now

    def test_full_construction(self):
        now = datetime.now(timezone.utc)
        later = datetime.now(timezone.utc)
        envelope = TaskEnvelope(
            task_id="task-456",
            task_type="image",
            status="completed",
            result={"url": "https://example.com/out.png"},
            created_at=now,
            completed_at=later,
            elapsed_seconds=5.2,
            poll_count=3,
        )
        assert envelope.result == {"url": "https://example.com/out.png"}
        assert envelope.elapsed_seconds == 5.2
        assert envelope.poll_count == 3

    def test_serialization_round_trip(self):
        now = datetime.now(timezone.utc)
        envelope = TaskEnvelope(
            task_id="task-789",
            task_type="image",
            status="failed",
            error="something went wrong",
            created_at=now,
        )
        data = envelope.model_dump()
        restored = TaskEnvelope.model_validate(data)
        assert restored.task_id == "task-789"
        assert restored.error == "something went wrong"
        assert restored.status == "failed"

    def test_invalid_task_type(self):
        now = datetime.now(timezone.utc)
        with pytest.raises(PydanticValidationError):
            TaskEnvelope(
                task_id="bad",
                task_type="audio",  # type: ignore[arg-type]
                status="queued",
                created_at=now,
            )


# ── ImageResult / VideoCreateResult ───────────────────────────────────


class TestImageResult:
    def test_url_only(self):
        result = ImageResult(image_url="https://example.com/img.png")
        assert result.image_url == "https://example.com/img.png"
        assert result.data is None

    def test_data_only(self):
        result = ImageResult(data=[{"url": "https://example.com/img.png"}])
        assert result.data == [{"url": "https://example.com/img.png"}]
        assert result.image_url is None


class TestVideoCreateResult:
    def test_construction(self):
        result = VideoCreateResult(
            task_id="vtask-1",
            status="queued",
            response={"id": "vtask-1", "status": "queued"},
        )
        assert result.response["id"] == "vtask-1"
