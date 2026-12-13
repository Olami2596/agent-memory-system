import os

import pytest
from dotenv import load_dotenv

from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider

load_dotenv()


@pytest.fixture
def conversation_history():
    return [
        {"role": "user", "content": "My name is Alex."},
        {"role": "assistant", "content": "Nice to meet you, Alex!"},
        {"role": "user", "content": "What is my name?"},
    ]


@pytest.fixture
def gemini_provider():
    return GeminiProvider()


@pytest.fixture
def groq_provider():
    return GroqProvider()


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run tests requiring real external API connections",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-integration"):
        return

    skip_integration = pytest.mark.skip(
        reason="Use --run-integration to run integration tests"
    )

    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)
