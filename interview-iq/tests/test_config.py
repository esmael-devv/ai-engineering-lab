import pytest
from pydantic import ValidationError

from core.config import Settings, load_settings


@pytest.fixture
def isolated_environment(monkeypatch):
    monkeypatch.setattr(
        "core.config.load_dotenv",
        lambda **kwargs: None,
    )

    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    monkeypatch.delenv("LLM_TEMPERATURE", raising=False)
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("LLM_MAX_RETRIES", raising=False)


def test_valid_settings():
    settings = Settings(
        groq_api_key="dummy-key",
        llm_model="test-model",
    )

    assert settings.llm_model == "test-model"
    assert settings.temperature == 0.3
    assert settings.timeout_seconds == 30
    assert settings.max_retries == 2


@pytest.mark.parametrize(
    "temperature",
    [-1, -0.1, 2.1, 5, 100],
)
def test_invalid_temperature(temperature):
    with pytest.raises(ValidationError):
        Settings(
            groq_api_key="dummy-key",
            llm_model="test-model",
            temperature=temperature,
        )


@pytest.mark.parametrize(
    "temperature",
    [0.0, 0.1, 1.0, 1.9, 2.0],
)
def test_valid_temperature(temperature):
    settings = Settings(
        groq_api_key="dummy-key",
        llm_model="test-model",
        temperature=temperature,
    )

    assert settings.temperature == temperature


def test_settings_are_immutable():
    settings = Settings(
        groq_api_key="dummy-key",
        llm_model="test-model",
    )

    with pytest.raises(ValidationError) as exc_info:
        settings.temperature = 0.9

    assert exc_info.value.errors()[0]["type"] == "frozen_instance"


def test_missing_api_key(isolated_environment, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")

    with pytest.raises(ValueError, match="GROQ_API_KEY is required"):
        load_settings()


def test_missing_model(isolated_environment, monkeypatch):
    monkeypatch.delenv("LLM_MODEL")

    with pytest.raises(ValueError, match="LLM_MODEL is required"):
        load_settings()


def test_load_settings_defaults(isolated_environment):
    settings = load_settings()

    assert settings.temperature == 0.3
    assert settings.timeout_seconds == 30
    assert settings.max_retries == 2


def test_custom_environment_values(isolated_environment, monkeypatch):
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("LLM_MAX_RETRIES", "5")

    settings = load_settings()

    assert settings.temperature == 0.7
    assert settings.timeout_seconds == 60
    assert settings.max_retries == 5
