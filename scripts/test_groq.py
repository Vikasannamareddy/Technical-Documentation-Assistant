import logging
from time import perf_counter
from groq import Groq
from app.core.config import get_settings
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
def main():
    settings = get_settings()
    client = Groq(
        api_key=settings.GROQ_API_KEY.get_secret_value(),
        timeout=settings.GROQ_TIMEOUT,
        max_retries=settings.GROQ_MAX_RETRIES
    )
    start_time = perf_counter()
    response = client.chat.completions.create(
        model=settings.GROQ_CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a technical documentation "
                    "assistant. Give concise answers."
                )
            },
            {
                "role": "user",
                "content": (
                    "What is FastAPI? "
                    "Explain in two sentences."
                )
            }
        ],
        temperature=0.2,
        max_completion_tokens=512
    )
    elapsed_time = perf_counter() - start_time
    answer = response.choices[0].message.content
    print("\n========== GROQ API TEST ==========")
    print("Model:", settings.GROQ_CHAT_MODEL)
    print("\nAnswer:")
    print(answer)
    print("\nLatency:", round(elapsed_time, 3), "seconds")
    if response.usage:
        print(
            "Input tokens:",
            response.usage.prompt_tokens
        )
        print(
            "Output tokens:",
            response.usage.completion_tokens
        )
        print(
            "Total tokens:",
            response.usage.total_tokens
        )
    assert answer and answer.strip(), "Empty response"
    print("\nGroq API connectivity: PASSED")
if __name__ == "__main__":
    main()