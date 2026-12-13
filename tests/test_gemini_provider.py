import httpx
from unittest.mock import patch

import pytest
from google.genai.errors import APIError

from src.llm.base import ProviderTemporaryError


def test_gemini_rate_limit_error(gemini_provider, conversation_history):
    simulated_error = APIError(code=429, response_json={})

    with patch.object(
        gemini_provider.client.models,
        "generate_content",
        side_effect=simulated_error,
    ):
        with pytest.raises(ProviderTemporaryError):
            gemini_provider.generate_response(conversation_history)


def test_gemini_authentication_error(gemini_provider, conversation_history):
    simulated_error = APIError(code=401, response_json={})

    with patch.object(
        gemini_provider.client.models,
        "generate_content",
        side_effect=simulated_error,
    ):
        with pytest.raises(APIError) as error_info:
            gemini_provider.generate_response(conversation_history)

        assert not isinstance(error_info.value, ProviderTemporaryError)


@pytest.mark.parametrize(
    "status_code",
    [408, 429, 500, 502, 503, 504],
)
def test_gemini_temporary_status_codes(
    gemini_provider,
    conversation_history,
    status_code,
):
    simulated_error = APIError(
        code=status_code,
        response_json={},
    )

    with patch.object(
        gemini_provider.client.models,
        "generate_content",
        side_effect=simulated_error,
    ):
        with pytest.raises(ProviderTemporaryError):
            gemini_provider.generate_response(conversation_history)


@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403],
)
def test_gemini_permanent_status_codes(
    gemini_provider,
    conversation_history,
    status_code,
):
    simulated_error = APIError(
        code=status_code,
        response_json={},
    )

    with patch.object(
        gemini_provider.client.models,
        "generate_content",
        side_effect=simulated_error,
    ):
        with pytest.raises(APIError) as error_info:
            gemini_provider.generate_response(conversation_history)

        assert error_info.value is simulated_error


@pytest.mark.parametrize(
    "network_error",
    [
        httpx.ConnectError("Connection failed"),
        httpx.ConnectTimeout("Connection timed out"),
        httpx.ReadTimeout("Read timed out"),
        httpx.WriteTimeout("Write timed out"),
        httpx.PoolTimeout("Connection pool timed out"),
    ],
)
def test_gemini_network_failures(
    gemini_provider,
    conversation_history,
    network_error,
):
    with patch.object(
        gemini_provider.client.models,
        "generate_content",
        side_effect=network_error,
    ):
        with pytest.raises(ProviderTemporaryError):
            gemini_provider.generate_response(conversation_history)
