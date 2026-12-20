from openai import OpenAI

from core.config import Settings


class LLMClient:
    def __init__(self, settings: Settings):
        self._settings = settings

        self._client = OpenAI(
            api_key=settings.groq_api_key.get_secret_value(),
            base_url="https://api.groq.com/openai/v1",
            timeout=settings.timeout_seconds,
            max_retries=settings.max_retries,
        )

    def generate(self, messages: list[dict]) -> str:
        response = self._client.chat.completions.create(
            model=self._settings.llm_model,
            messages=messages,
            temperature=self._settings.temperature,
        )

        content = response.choices[0].message.content

        if not content or not content.strip():
            raise ValueError("LLM returned an empty response")

        return content.strip()