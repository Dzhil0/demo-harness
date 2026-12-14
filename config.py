from pathlib import Path

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent


class MissingAPIKeyError(RuntimeError):
    """Raised when no API key is configured."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    api_key: str | None = None
    base_url: str = "https://opencode.ai/inference/go/openai/v1"
    postgres_password: str | None = None

    @computed_field
    @property
    def postgres_uri(self) -> str:
        pwd = self.postgres_password or ""
        return f"postgresql://harness_user:{pwd}@localhost:5432/harness?sslmode=disable"
    
    optimizer_model: str | None = None
    brain_model: str | None = None
    builder_model: str | None = None
    tester_model: str | None = None
    

    project_root: Path = PROJECT_ROOT / "generated_project"

    max_steps: int = Field(default=20, ge=1)
    max_repair_attempts: int = Field(default=3, ge=0)
    token_budget: int = Field(default=200_000, ge=1)
    test_output_limit: int = Field(default=2_000, ge=1)
    test_timeout_seconds: int = Field(default=120, ge=1)
    request_timeouts: tuple[int, int, int, int] = (10, 20, 40, 80)


settings = Settings()


def get_api_key() -> str:
    """Return the configured API key or raise a clear configuration error."""
    key = (settings.api_key or "").strip()
    if not key or key.lower() in {"key here", "your_api_key", "<your_api_key>"}:
        raise MissingAPIKeyError(
            "No usable API key found. Set API_KEY in the project's .env file."
        )
    return key


def get_model_name(role: str) -> str:
    """Return a configured model name for one of the four harness roles."""
    if role not in {"optimizer", "brain", "builder", "tester"}:
        raise ValueError(f"Unknown model role: {role}")

    model_name = getattr(settings, f"{role}_model")
    if not model_name or not model_name.strip():
        raise ValueError(f"The {role.upper()}_MODEL setting is missing in .env")
    return model_name.strip()
