import os
from dotenv import load_dotenv
from groq import Groq, APIStatusError, APIConnectionError

from src.llm.base import BaseLLMProvider, ProviderTemporaryError


class GroqProvider(BaseLLMProvider):

    def __init__(self):
        super().__init__()

        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        self.model = os.getenv("GROQ_MODEL")

        if not api_key:
            raise ValueError("GROQ_API_KEY is missing from .env")
        if not self.model:
            raise ValueError("GROQ_MODEL is missing from .env")

        self.client = Groq(api_key=api_key)

    def generate_response(self, messages: list[dict[str, str]]) -> str:
        self.reset_usage()

        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages
            )
        except APIConnectionError as error:
            raise ProviderTemporaryError(
                "Groq connection failed temporarily."
            ) from error
        except APIStatusError as error:
            temporary_status_codes = {408, 429, 500, 502, 503, 504}
            if error.status_code in temporary_status_codes:
                raise ProviderTemporaryError(
                    f"Groq temporarily unavailable. HTTP status: {error.status_code}"
                ) from error
            raise

        usage = response.usage

        if usage:
            self.last_usage = {
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            }

        generated_text = response.choices[0].message.content
        return generated_text or ""
