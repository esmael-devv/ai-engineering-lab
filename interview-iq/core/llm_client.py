from langsmith.wrappers import wrap_openai
from openai import OpenAI

from core.config import Settings


class LLMClient:
    def __init__(self, settings: Settings):
        self._settings = settings

        client = OpenAI(
            api_key=settings.groq_api_key.get_secret_value(),
            base_url="https://api.groq.com/openai/v1",
            timeout=settings.timeout_seconds,
            max_retries=settings.max_retries,
        )

        self._client = wrap_openai(client)

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ):
        request = {
            "model": self._settings.llm_model,
            "messages": messages,
            "temperature": self._settings.temperature,
        }

        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"

        response = self._client.chat.completions.create(**request)

        return response.choices[0].message

    def generate(self, messages: list[dict]) -> str:
        message = self.chat(messages)

        if not message.content or not message.content.strip():
            raise ValueError("LLM returned an empty response")

        return message.content.strip()

    def transcribe(self, audio: bytes) -> str:
        response = self._client.audio.transcriptions.create(
            file=("answer.wav", audio, "audio/wav"),
            model="whisper-large-v3-turbo",
            response_format="json",
        )
        return response.text

    def close(self):
        self._client.close()
