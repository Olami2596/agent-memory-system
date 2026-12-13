import os
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

from src.llm.base import BaseLLMProvider, ProviderTemporaryError


class GeminiProvider(BaseLLMProvider):

    def __init__(self):
        super().__init__()

        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        self.model = os.getenv("GEMINI_MODEL")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing from .env")
        if not self.model:
            raise ValueError("GEMINI_MODEL is missing from .env")

        self.client = genai.Client(api_key=api_key)

    def generate_response(self, messages: list[dict[str, str]]) -> str:
        self.reset_usage()

        gemini_messages = []
        system_instruction = None

        for message in messages:
            role = message["role"]
            content = message["content"]

            if role == "system":
                system_instruction = content
                continue

            if role == "assistant":
                role = "model"

            gemini_message = types.Content(
                role=role, parts=[types.Part.from_text(text=content)]
            )
            gemini_messages.append(gemini_message)

        config = types.GenerateContentConfig(system_instruction=system_instruction)

        try:
            response = self.client.models.generate_content(
                model=self.model, contents=gemini_messages, config=config
            )
        except APIError as error:
            temporary_status_codes = {408, 429, 500, 502, 503, 504}
            if error.code in temporary_status_codes:
                raise ProviderTemporaryError(
                    f"Gemini temporarily unavailable. HTTP status: {error.code}"
                ) from error
            raise
        except httpx.TransportError as error:
            raise ProviderTemporaryError(
                f"Temporary Gemini network error: {error}"
            ) from error

        usage = response.usage_metadata

        if usage:
            self.last_usage = {
                "input_tokens": usage.prompt_token_count,
                "output_tokens": usage.candidates_token_count,
                "total_tokens": usage.total_token_count,
            }

        return response.text
