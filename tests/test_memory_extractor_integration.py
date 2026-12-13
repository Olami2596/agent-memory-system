import pytest

from dotenv import load_dotenv

from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider
from src.llm.provider_manager import ProviderManager

from src.memory.extractor import MemoryExtractor
from src.memory.schemas import Memory

load_dotenv()


# Conversation used for both providers
conversation_history = [
    {"role": "user", "content": "My name is Alex and I work as a software developer."},
    {"role": "assistant", "content": "Nice to meet you, Alex!"},
    {
        "role": "user",
        "content": "I'm currently learning Python and building a Django application.",
    },
    {"role": "assistant", "content": "That sounds interesting!"},
    {
        "role": "user",
        "content": "I enjoy photography and prefer concise technical explanations.",
    },
]


# Helper to verify extracted memories


def verify_extracted_memories(memories):

    assert isinstance(memories, list)
    assert len(memories) > 0

    # Every result must be a validated Memory object
    for memory in memories:
        assert isinstance(memory, Memory)

    # Recognisable phrases supported by the conversation
    supported_phrases = [
        "name is alex",
        "alex is the user",
        "alex is the user's name",
        "software developer",
        "software development",
        "learning python",
        "studying python",
        "python programming",
        "django",
        "photography",
        "concise technical explanations",
        "concise technical explanation",
        "name: alex",
        "alex",
        "occupation: software developer",
        "prefers concise technical explanations",
    ]

    # Verify that every extracted memory is supported
    for memory in memories:

        content = memory.content.lower()

        assert any(
            phrase in content for phrase in supported_phrases
        ), f"Potentially unsupported memory: {memory.content}"

    print("\nExtracted memories:")

    for memory in memories:
        print(f"- {memory.content} [{memory.category}]")


# Test 1: Gemini extraction
def test_gemini_extraction():

    # Initialise both providers
    gemini_provider = GeminiProvider()
    groq_provider = GroqProvider()

    # Gemini is primary, Groq is fallback
    provider_manager = ProviderManager(primary=gemini_provider, fallback=groq_provider)

    # Initialise MemoryExtractor
    memory_extractor = MemoryExtractor(provider_manager=provider_manager)

    # Extract memories
    memories = memory_extractor.extract_memories(conversation_history)

    # Verify extracted memories
    verify_extracted_memories(memories)


# Test 2: Groq extraction
def test_groq_extraction():

    # Initialise both providers
    gemini_provider = GeminiProvider()
    groq_provider = GroqProvider()

    # Groq is primary, Gemini is fallback
    provider_manager = ProviderManager(primary=groq_provider, fallback=gemini_provider)

    # Initialise MemoryExtractor
    memory_extractor = MemoryExtractor(provider_manager=provider_manager)

    # Extract memories
    memories = memory_extractor.extract_memories(conversation_history)

    # Verify extracted memories
    verify_extracted_memories(memories)
