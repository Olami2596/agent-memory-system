import pytest

from src.llm.base import BaseLLMProvider, ProviderTemporaryError
from src.llm.provider_manager import ProviderManager


class MockLLMProvider(BaseLLMProvider):

    def __init__(self, response="", error=None, usage=None, model="test-model"):
        super().__init__()

        self.response = response
        self.error = error
        self.model = model
        self.usage = usage
        self.called = False
        self.received_messages = None

    def generate_response(self, messages: list[dict[str, str]]) -> str:
        self.reset_usage()

        self.called = True
        self.received_messages = messages

        if self.error:
            raise self.error

        if self.usage is not None:
            self.last_usage = self.usage

        return self.response


def test_primary_provider_success(conversation_history):
    primary = MockLLMProvider(response="Response from Gemini")
    fallback = MockLLMProvider(response="Response from Groq")

    manager = ProviderManager(primary, fallback)

    response = manager.generate_response(conversation_history)

    assert response == "Response from Gemini"
    assert primary.called is True
    assert fallback.called is False


def test_temporary_error_triggers_fallback(conversation_history):
    primary = MockLLMProvider(
        error=ProviderTemporaryError("Gemini temporarily unavailable")
    )
    fallback = MockLLMProvider(response="Response from Groq")

    manager = ProviderManager(primary, fallback)

    response = manager.generate_response(conversation_history)

    assert response == "Response from Groq"
    assert primary.called is True
    assert fallback.called is True
    assert fallback.received_messages == conversation_history
    assert primary.received_messages == conversation_history


def test_non_temporary_error_does_not_trigger_fallback(conversation_history):
    primary = MockLLMProvider(error=ValueError("Invalid configuration"))
    fallback = MockLLMProvider(response="Response from Groq")

    manager = ProviderManager(primary, fallback)

    with pytest.raises(ValueError, match="Invalid configuration"):
        manager.generate_response(conversation_history)

    assert primary.called is True
    assert fallback.called is False


def test_fallback_error_propagates(conversation_history):
    primary = MockLLMProvider(error=ProviderTemporaryError("Gemini unavailable"))
    fallback = MockLLMProvider(error=RuntimeError("Groq also unavailable"))

    manager = ProviderManager(primary, fallback)

    with pytest.raises(RuntimeError, match="Groq also unavailable"):
        manager.generate_response(conversation_history)

    assert primary.called is True
    assert fallback.called is True


def test_conversation_history_reaches_primary_provider(conversation_history):
    primary = MockLLMProvider(response="Response from Gemini")
    fallback = MockLLMProvider(response="Response from Groq")

    manager = ProviderManager(primary, fallback)

    manager.generate_response(conversation_history)

    assert primary.received_messages == conversation_history


# --------------------------------------------------
# Metrics tests
# --------------------------------------------------


def test_primary_success_records_metrics(conversation_history):
    usage = {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }

    primary = MockLLMProvider(
        response="Response from Gemini",
        usage=usage,
        model="gemini-test-model",
    )
    fallback = MockLLMProvider(response="Response from Groq")

    manager = ProviderManager(primary, fallback)

    response = manager.generate_response(conversation_history)
    metrics = manager.last_metrics

    assert response == "Response from Gemini"
    assert metrics["provider_used"] == "MockLLM"
    assert metrics["model"] == "gemini-test-model"
    assert metrics["fallback_used"] is False

    assert metrics["input_tokens"] == 100
    assert metrics["output_tokens"] == 50
    assert metrics["total_tokens"] == 150

    assert metrics["primary_latency_ms"] >= 0
    assert metrics["fallback_latency_ms"] is None
    assert metrics["total_latency_ms"] >= 0


def test_fallback_success_records_metrics(conversation_history):
    usage = {
        "input_tokens": 200,
        "output_tokens": 80,
        "total_tokens": 280,
    }

    primary = MockLLMProvider(
        error=ProviderTemporaryError("Gemini unavailable"),
        model="gemini-test-model",
    )
    fallback = MockLLMProvider(
        response="Response from Groq",
        usage=usage,
        model="groq-test-model",
    )

    manager = ProviderManager(primary, fallback)

    response = manager.generate_response(conversation_history)
    metrics = manager.last_metrics

    assert response == "Response from Groq"
    assert metrics["provider_used"] == "MockLLM"
    assert metrics["model"] == "groq-test-model"
    assert metrics["fallback_used"] is True

    assert metrics["input_tokens"] == 200
    assert metrics["output_tokens"] == 80
    assert metrics["total_tokens"] == 280

    assert metrics["primary_latency_ms"] >= 0
    assert metrics["fallback_latency_ms"] >= 0
    assert metrics["total_latency_ms"] >= 0


def test_missing_usage_metadata_records_none(conversation_history):
    primary = MockLLMProvider(response="Response without usage metadata")
    fallback = MockLLMProvider(response="Response from Groq")

    manager = ProviderManager(primary, fallback)

    manager.generate_response(conversation_history)

    metrics = manager.last_metrics

    assert metrics["input_tokens"] is None
    assert metrics["output_tokens"] is None
    assert metrics["total_tokens"] is None


def test_failed_request_resets_previous_metrics(conversation_history):
    usage = {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }

    primary = MockLLMProvider(
        response="First successful response",
        usage=usage,
    )
    fallback = MockLLMProvider(response="Fallback response")

    manager = ProviderManager(primary, fallback)

    # First request succeeds and records usage.
    manager.generate_response(conversation_history)

    assert manager.last_metrics["total_tokens"] == 150

    # Make both providers fail on the next request.
    primary.error = ProviderTemporaryError("Gemini unavailable")
    fallback.error = RuntimeError("Groq unavailable")

    with pytest.raises(RuntimeError, match="Groq unavailable"):
        manager.generate_response(conversation_history)

    metrics = manager.last_metrics

    # Previous successful request data must not remain.
    assert metrics["provider_used"] is None
    assert metrics["model"] is None
    assert metrics["input_tokens"] is None
    assert metrics["output_tokens"] is None
    assert metrics["total_tokens"] is None

    # Timing information for the failed request should still exist.
    assert metrics["fallback_used"] is True
    assert metrics["primary_latency_ms"] >= 0
    assert metrics["fallback_latency_ms"] >= 0
    assert metrics["total_latency_ms"] >= 0
