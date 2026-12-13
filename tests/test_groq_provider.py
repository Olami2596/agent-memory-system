import httpx
import pytest
from unittest.mock import patch

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)

from src.llm.base import ProviderTemporaryError


def test_groq_rate_limit_error(groq_provider, conversation_history):
    request = httpx.Request("POST", "https://api.groq.com")
    response = httpx.Response(429, request=request)

    simulated_error = RateLimitError(
        "Rate limit exceeded",
        response=response,
        body=None,
    )

    with patch.object(
        groq_provider.client.chat.completions,
        "create",
        side_effect=simulated_error,
    ):
        with pytest.raises(ProviderTemporaryError):
            groq_provider.generate_response(conversation_history)


def test_groq_authentication_error(groq_provider, conversation_history):
    request = httpx.Request("POST", "https://api.groq.com")
    response = httpx.Response(401, request=request)

    simulated_error = APIStatusError(
        "Authentication failed",
        response=response,
        body=None,
    )

    with patch.object(
        groq_provider.client.chat.completions,
        "create",
        side_effect=simulated_error,
    ):
        with pytest.raises(APIStatusError) as error_info:
            groq_provider.generate_response(conversation_history)

        assert error_info.value is simulated_error
        assert not isinstance(error_info.value, ProviderTemporaryError)


def test_groq_connection_error(groq_provider, conversation_history):
    request = httpx.Request("POST", "https://api.groq.com")

    simulated_error = APIConnectionError(
        message="Connection failed",
        request=request,
    )

    with patch.object(
        groq_provider.client.chat.completions,
        "create",
        side_effect=simulated_error,
    ):
        with pytest.raises(ProviderTemporaryError):
            groq_provider.generate_response(conversation_history)


@pytest.mark.parametrize(
    "status_code",
    [408, 429, 500, 502, 503, 504],
)
def test_groq_temporary_status_codes(
    groq_provider,
    conversation_history,
    status_code,
):
    request = httpx.Request("POST", "https://api.groq.com")
    response = httpx.Response(status_code, request=request)

    simulated_error = APIStatusError(
        "Temporary API error",
        response=response,
        body=None,
    )

    with patch.object(
        groq_provider.client.chat.completions,
        "create",
        side_effect=simulated_error,
    ):
        with pytest.raises(ProviderTemporaryError):
            groq_provider.generate_response(conversation_history)


@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403],
)
def test_groq_permanent_status_codes(
    groq_provider,
    conversation_history,
    status_code,
):
    request = httpx.Request("POST", "https://api.groq.com")
    response = httpx.Response(status_code, request=request)

    simulated_error = APIStatusError(
        "Permanent API error",
        response=response,
        body=None,
    )

    with patch.object(
        groq_provider.client.chat.completions,
        "create",
        side_effect=simulated_error,
    ):
        with pytest.raises(APIStatusError) as error_info:
            groq_provider.generate_response(conversation_history)

        assert error_info.value is simulated_error


def test_groq_timeout_error(groq_provider, conversation_history):
    request = httpx.Request("POST", "https://api.groq.com")

    simulated_error = APITimeoutError(request=request)

    with patch.object(
        groq_provider.client.chat.completions,
        "create",
        side_effect=simulated_error,
    ):
        with pytest.raises(ProviderTemporaryError):
            groq_provider.generate_response(conversation_history)
