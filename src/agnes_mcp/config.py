"""Application settings for agnes-mcp via pydantic-settings.

Settings are loaded from environment variables or a ``.env`` file (in that
order of precedence).
"""

from pydantic import ValidationError as _PydanticValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigError


class AgnesSettings(BaseSettings):
    """Application-level configuration.

    Usage::

        settings = AgnesSettings()
        api_key = settings.AGNES_API_KEY
    """

    AGNES_API_KEY: str
    AGNES_BASE_URL: str = "https://apihub.agnes-ai.com/v1"
    AGNES_TIMEOUT_SECONDS: int = 120

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    def __init__(self, **kwargs):  # noqa: PLW1071
        try:
            super().__init__(**kwargs)
        except _PydanticValidationError as exc:
            # Re-raise pydantic validation errors as domain-appropriate
            # ConfigError so callers don't need to know about pydantic.
            raise ConfigError(str(exc)) from exc
