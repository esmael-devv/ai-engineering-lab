from core.config import load_settings
from core.llm_client import LLMClient


def main():
    settings = load_settings()
    client = LLMClient(settings)

    messages = [
        {
            "role": "system",
            "content": (
                "You are InterviewIQ, an experienced technical "
                "interview coach. Provide concise feedback."
            ),
        },
        {
            "role": "user",
            "content": (
                "Explain how to handle duplicate Kafka messages "
                "in under 100 words."
            ),
        },
    ]

    response = client.generate(messages)

    print("\n=== InterviewIQ ===\n")
    print(response)


if __name__ == "__main__":
    main()