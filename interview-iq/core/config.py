import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    groq_api_key: SecretStr
    llm_model: str = Field(min_length=1)

    temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=2.0,
    )

    timeout_seconds: int = Field(
        default=30,
        gt=0,
    )

    max_retries: int = Field(
        default=2,
        ge=0,
    )


def load_settings() -> Settings:
    env_path = Path(__file__).resolve().parent.parent / ".env"

    load_dotenv(dotenv_path=env_path, override=False)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    if not api_key:
        raise ValueError("GROQ_API_KEY is required")

    if not model:
        raise ValueError("LLM_MODEL is required")

    return Settings(
        groq_api_key=api_key,
        llm_model=model,
        temperature=os.getenv("LLM_TEMPERATURE", "0.3"),
        timeout_seconds=os.getenv("LLM_TIMEOUT_SECONDS", "30"),
        max_retries=os.getenv("LLM_MAX_RETRIES", "2"),
    )
