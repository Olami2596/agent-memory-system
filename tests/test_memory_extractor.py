import pytest
from unittest.mock import Mock
from pydantic import ValidationError

from src.llm.base import BaseLLMProvider, ProviderTemporaryError
from src.llm.provider_manager import ProviderManager
from src.memory.extractor import MemoryExtractor
from src.memory.schemas import Memory


def create_extractor(mock_response):
    provider_manager = Mock(spec=ProviderManager)
    provider_manager.generate_response.return_value = mock_response

    extractor = MemoryExtractor(provider_manager)

    return extractor, provider_manager


# Test A: Empty extraction
def test_empty_extraction():
    extractor, provider_manager = create_extractor('{"memories": []}')

    conversation_history = [{"role": "user", "content": "Hello!"}]

    result = extractor.extract_memories(conversation_history)

    assert result == []
    provider_manager.generate_response.assert_called_once()


# Test B: Invalid JSON
def test_invalid_json():
    extractor, provider_manager = create_extractor("This is not valid JSON.")

    conversation_history = [{"role": "user", "content": "Hello!"}]

    with pytest.raises(ValidationError):
        extractor.extract_memories(conversation_history)

    provider_manager.generate_response.assert_called_once()


# Test C: Invalid category
def test_invalid_category():
    extractor, provider_manager = create_extractor("""
        {
            "memories": [
                {
                    "content": "Alex enjoys photography.",
                    "category": "Hobbies"
                }
            ]
        }
        """)

    conversation_history = [{"role": "user", "content": "Hello!"}]

    with pytest.raises(ValidationError):
        extractor.extract_memories(conversation_history)

    provider_manager.generate_response.assert_called_once()


# Test D: Gemini failure and Groq fallback
def test_provider_fallback_during_extraction():
    gemini_provider = Mock(spec=BaseLLMProvider)
    groq_provider = Mock(spec=BaseLLMProvider)

    gemini_provider.generate_response.side_effect = ProviderTemporaryError(
        "Gemini is temporarily unavailable."
    )

    groq_provider.generate_response.return_value = """
    {
        "memories": [
            {
                "content": "Alex enjoys photography.",
                "category": "Interests"
            }
        ]
    }
    """

    provider_manager = ProviderManager(primary=gemini_provider, fallback=groq_provider)

    extractor = MemoryExtractor(provider_manager)

    conversation_history = [{"role": "user", "content": "I enjoy photography."}]

    result = extractor.extract_memories(conversation_history)

    assert len(result) == 1
    assert isinstance(result[0], Memory)
    assert result[0].content == "Alex enjoys photography."
    assert result[0].category == "Interests"

    gemini_provider.generate_response.assert_called_once()
    groq_provider.generate_response.assert_called_once()


def test_markdown_wrapped_json():
    from unittest.mock import MagicMock

    from src.memory.extractor import MemoryExtractor

    provider_manager = MagicMock()
    provider_manager.generate_response.return_value = """```json
{
    "memories": [
        {
            "content": "Alex is learning how to play the piano.",
            "category": "Skills"
        }
    ]
}
```"""

    extractor = MemoryExtractor(provider_manager)

    memories = extractor.extract_memories([
        {"role": "user", "content": "I recently started learning piano."}
    ])

    assert len(memories) == 1
    assert memories[0].content == (
        "Alex is learning how to play the piano."
    )
    assert memories[0].category == "Skills"


def test_raw_json_still_works():
    from unittest.mock import MagicMock

    from src.memory.extractor import MemoryExtractor

    provider_manager = MagicMock()
    provider_manager.generate_response.return_value = (
        '{"memories": []}'
    )

    extractor = MemoryExtractor(provider_manager)

    memories = extractor.extract_memories([
        {"role": "user", "content": "Hello."}
    ])

    assert memories == []


def test_invalid_json_raises_validation_error():
    from unittest.mock import MagicMock
    from pydantic import ValidationError

    from src.memory.extractor import MemoryExtractor

    provider_manager = MagicMock()
    provider_manager.generate_response.return_value = (
        "This is not valid JSON."
    )

    extractor = MemoryExtractor(provider_manager)

    with pytest.raises(ValidationError):
        extractor.extract_memories([
            {"role": "user", "content": "Hello."}
        ])

@pytest.mark.parametrize(
    "history",
    [
        pytest.param("not a list", id="not-a-list"),
        pytest.param([], id="empty-history"),
        pytest.param([None], id="non-dictionary-entry"),
        pytest.param([{"role": "user"}], id="missing-content"),
        pytest.param(
            [{"role": "user", "content": "Hello", "extra": "value"}],
            id="extra-field",
        ),
        pytest.param(
            [{"role": "system", "content": "Hello"}],
            id="invalid-role",
        ),
        pytest.param(
            [{"role": 123, "content": "Hello"}],
            id="non-string-role",
        ),
        pytest.param(
            [{"role": "user", "content": 123}],
            id="non-string-content",
        ),
        pytest.param(
            [{"role": "user", "content": "   "}],
            id="empty-content",
        ),
    ],
)
def test_invalid_conversation_history_is_rejected(history):
    extractor, provider_manager = create_extractor('{"memories": []}')

    with pytest.raises((TypeError, ValueError)):
        extractor.extract_memories(history)

    provider_manager.generate_response.assert_not_called()