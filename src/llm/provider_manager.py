import time

from src.llm.base import BaseLLMProvider, ProviderTemporaryError


class ProviderManager:

    def __init__(self, primary: BaseLLMProvider, fallback: BaseLLMProvider):
        self.primary = primary
        self.fallback = fallback

        self.last_metrics = self._empty_metrics()

    def _empty_metrics(self) -> dict:
        return {
            "provider_used": None,
            "model": None,
            "fallback_used": False,
            "primary_latency_ms": None,
            "fallback_latency_ms": None,
            "total_latency_ms": None,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }

    def _record_success(self, provider: BaseLLMProvider) -> None:
        self.last_metrics["provider_used"] = type(provider).__name__.removesuffix(
            "Provider"
        )
        self.last_metrics["model"] = getattr(provider, "model", None)

        usage = getattr(provider, "last_usage", None)

        if isinstance(usage, dict):
            self.last_metrics["input_tokens"] = usage.get("input_tokens")
            self.last_metrics["output_tokens"] = usage.get("output_tokens")
            self.last_metrics["total_tokens"] = usage.get("total_tokens")

    def generate_response(self, messages: list[dict[str, str]]) -> str:
        self.last_metrics = self._empty_metrics()
        total_start = time.perf_counter()

        try:
            try:
                primary_start = time.perf_counter()

                try:
                    response = self.primary.generate_response(messages)
                finally:
                    self.last_metrics["primary_latency_ms"] = (
                        time.perf_counter() - primary_start
                    ) * 1000

            except ProviderTemporaryError:
                self.last_metrics["fallback_used"] = True

                fallback_start = time.perf_counter()

                try:
                    response = self.fallback.generate_response(messages)
                finally:
                    self.last_metrics["fallback_latency_ms"] = (
                        time.perf_counter() - fallback_start
                    ) * 1000

                self._record_success(self.fallback)

            else:
                self._record_success(self.primary)

            return response

        finally:
            self.last_metrics["total_latency_ms"] = (
                time.perf_counter() - total_start
            ) * 1000
