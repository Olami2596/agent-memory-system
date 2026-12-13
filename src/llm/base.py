from abc import ABC, abstractmethod


class ProviderTemporaryError(Exception):
    """Represents a temporary provider failure."""

    pass


class BaseLLMProvider(ABC):

    def __init__(self):
        self.last_usage = {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }

    def reset_usage(self) -> None:
        """Reset usage metadata before a new request."""
        self.last_usage = {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }

    @abstractmethod
    def generate_response(self, messages: list[dict[str, str]]) -> str:
        pass
