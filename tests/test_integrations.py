import os

import pytest
from dotenv import load_dotenv
from pyairtable import Api

from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider

load_dotenv()


def require_environment_variable(name):
    value = os.getenv(name)

    if not value:
        pytest.skip(f"{name} is not configured")

    return value


@pytest.mark.integration
def test_gemini_connection():
    provider = GeminiProvider()

    response = provider.generate_response(
        [
            {
                "role": "user",
                "content": "Reply with: Gemini connection successful!",
            }
        ]
    )

    assert response
    print(response)


@pytest.mark.integration
def test_groq_connection():
    provider = GroqProvider()

    response = provider.generate_response(
        [
            {
                "role": "user",
                "content": "Reply with: Groq connection successful!",
            }
        ]
    )

    assert response
    print(response)


@pytest.mark.integration
def test_airtable_connection():
    api_key = require_environment_variable("AIRTABLE_API_KEY")
    base_id = require_environment_variable("AIRTABLE_BASE_ID")

    api = Api(api_key)
    base = api.base(base_id)

    tables = base.tables()

    assert tables is not None

    print("Successfully connected to Airtable!")

    for table in tables:
        print(f"- {table.name}")
