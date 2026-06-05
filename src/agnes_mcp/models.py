import base64
import binascii
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator

from .errors import ValidationError

# ── Literal type aliases ──────────────────────────────────────────────

TaskType = Literal["video", "image"]
TaskStatus = Literal["queued", "in_progress", "completed", "failed", "timeout"]
VideoMode = Literal["t2v", "i2v", "frames2v"]
ImageMode = Literal["t2i", "i2i"]

# ── Mode mapper ───────────────────────────────────────────────────────

MODE_MAPPER: Dict[str, Optional[str]] = {
    "t2v": "ti2vid",
    "i2v": "ti2vid",
    "frames2v": "keyframes",
    "t2i": None,
    "i2i": None,
}

MIME_MAP: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


def resolve_mode(mode: str) -> Optional[str]:
    """Resolve a user-facing mode name to the Agnes API mode string.

    Returns ``None`` for modes (t2i, i2i) that don't require an explicit
    ``mode`` field in the API payload.
    """
    return MODE_MAPPER.get(mode)


# ── Media input (discriminated union) ────────────────────────────────


class UrlMediaInput(BaseModel):
    """Media item provided as a public URL."""

    type: Literal["url"] = "url"
    url: str

    @field_validator("url")
    @classmethod
    def _validate_url(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValidationError("url must start with http:// or https://")
        return v


class Base64MediaInput(BaseModel):
    """Media item provided as a base64-encoded string."""

    type: Literal["base64"] = "base64"
    data: str
    media_type: str = "image/png"

    @field_validator("data")
    @classmethod
    def _validate_base64(cls, v: str) -> str:
        def validate_raw_base64(value: str) -> None:
            stripped = value.strip()
            if not stripped:
                raise ValidationError("empty base64 string")
            try:
                base64.b64decode(stripped, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValidationError("bad base64") from exc

        # Accept data URIs: data:{mime};base64,{data}
        if v.startswith("data:"):
            if ";base64," not in v:
                raise ValidationError("malformed data URI")
            _prefix, _sep, b64_part = v.partition(";base64,")
            if not b64_part:
                raise ValidationError("empty base64 data in URI")
            if not re.match(r"^[A-Za-z0-9+/]*={0,2}$", b64_part.strip()):
                raise ValidationError("invalid base64 chars")
            validate_raw_base64(b64_part)
            return v

        # Raw base64 — validate by decoding strictly.
        validate_raw_base64(v)
        return v


class PathMediaInput(BaseModel):
    """Media item provided as a local filesystem path."""

    type: Literal["path"] = "path"
    path: str

    @field_validator("path")
    @classmethod
    def _validate_path(cls, v: str) -> str:
        if not Path(v).expanduser().is_file():
            raise ValidationError(f"path file not found: {Path(v).name}")
        return v


MediaInputItem = Annotated[
    Union[UrlMediaInput, Base64MediaInput, PathMediaInput],
    Field(discriminator="type"),
]

# ── Task envelope ─────────────────────────────────────────────────────


class TaskEnvelope(BaseModel):
    """Standard wrapper for any task tracked by the system."""

    task_id: str
    task_type: TaskType
    status: TaskStatus
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None
    response: Optional[Dict[str, Any]] = None
    elapsed_seconds: Optional[float] = None
    poll_count: Optional[int] = None


# ── Result models ─────────────────────────────────────────────────────


class ImageResult(BaseModel):
    """Result envelope for an image generation task."""

    image_url: Optional[str] = None
    data: Optional[list[dict]] = None


class VideoCreateResult(BaseModel):
    """Immediate response after submitting a video generation task."""

    task_id: str
    status: str
    response: Dict[str, Any]


# ── Public exports ────────────────────────────────────────────────────

__all__ = [
    "Base64MediaInput",
    "ImageMode",
    "ImageResult",
    "MIME_MAP",
    "MODE_MAPPER",
    "MediaInputItem",
    "PathMediaInput",
    "TaskEnvelope",
    "TaskStatus",
    "TaskType",
    "UrlMediaInput",
    "VideoCreateResult",
    "VideoMode",
    "resolve_mode",
]
