import pytest
from unittest.mock import Mock

from src.memory.embedding import EmbeddingEngine
from src.memory.duplicate_checker import DuplicateChecker
from src.llm.provider_manager import ProviderManager
from src.memory.schemas import Memory, ConflictResolution
from src.memory.conflict_resolver import ConflictResolver


# Helper function to initialise the resolver with mocked dependencies
def create_resolver():

    embedding_engine = Mock(spec=EmbeddingEngine)
    duplicate_checker = Mock(spec=DuplicateChecker)
    provider_manager = Mock(spec=ProviderManager)

    embedding_engine.generate_embedding.return_value = "mock_embedding"

    resolver = ConflictResolver(
        embedding_engine=embedding_engine,
        duplicate_checker=duplicate_checker,
        provider_manager=provider_manager,
    )

    return resolver, embedding_engine, duplicate_checker, provider_manager


# Test 1: LLM selects an unknown memory
def test_unknown_memory_selected_for_update():

    resolver, embedding_engine, duplicate_checker, provider_manager = create_resolver()

    # Existing memory supplied to the resolver
    existing_memories = [
        {
            "content": "Alex is learning Python.",
            "category": "Skills",
            "embedding": "python_embedding",
        }
    ]

    # DuplicateChecker returns one candidate
    duplicate_checker.find_similar_memories.return_value = [
        {"content": "Alex is learning Python.", "similarity": 0.95}
    ]

    # LLM selects a memory that was never supplied as a candidate
    provider_manager.generate_response.return_value = """
    {
        "action": "UPDATE",
        "memory_to_supersede": "Alex is learning JavaScript.",
        "reason": "The user's programming language has changed."
    }
    """

    new_memory = Memory(content="Alex is learning Java.", category="Skills")

    # Verify that the resolver rejects the unknown memory
    with pytest.raises(ValueError):
        resolver.resolve_conflicts(
            new_memory=new_memory, existing_memories=existing_memories
        )

    print("PASSED: Resolver rejected an unknown memory.")


# Test 2: No candidate memories found
def test_no_candidates_returns_new_memory():

    resolver, embedding_engine, duplicate_checker, provider_manager = create_resolver()

    # Existing memory
    existing_memories = [
        {
            "content": "Alex is learning Python.",
            "category": "Skills",
            "embedding": "python_embedding",
        }
    ]

    # DuplicateChecker finds no similar candidates
    duplicate_checker.find_similar_memories.return_value = []

    new_memory = Memory(content="Alex enjoys photography.", category="Interests")

    # Resolve the memory
    result = resolver.resolve_conflicts(
        new_memory=new_memory, existing_memories=existing_memories
    )

    # Verify the result
    assert isinstance(result, ConflictResolution)
    assert result.action == "NEW"
    assert result.new_memory == new_memory

    # Verify that the LLM was never called
    provider_manager.generate_response.assert_not_called()

    print("PASSED: New memory returned without calling the LLM.")


# Test 3: DUPLICATE classification
def test_duplicate_classification():

    resolver, embedding_engine, duplicate_checker, provider_manager = (
        create_resolver()
    )

    existing_memories = [
        {
            "content": "Alex is learning Python.",
            "category": "Skills",
            "embedding": "python_embedding"
        }
    ]

    duplicate_checker.find_similar_memories.return_value = [
        {
            "content": "Alex is learning Python.",
            "similarity": 0.95
        }
    ]

    provider_manager.generate_response.return_value = """
    {
        "action": "DUPLICATE",
        "memory_to_supersede": null,
        "reason": "Both memories describe the same underlying fact."
    }
    """

    new_memory = Memory(
        content="Alex is studying Python.",
        category="Skills"
    )

    result = resolver.resolve_conflicts(
        new_memory=new_memory,
        existing_memories=existing_memories
    )

    assert isinstance(result, ConflictResolution)
    assert result.action == "DUPLICATE"
    assert result.new_memory is None

    print("PASSED: Duplicate classification.")


# Test 4: UPDATE classification
def test_update_classification():

    resolver, embedding_engine, duplicate_checker, provider_manager = (
        create_resolver()
    )

    existing_memories = [
        {
            "content": "Alex is learning Python.",
            "category": "Skills",
            "embedding": "python_embedding"
        }
    ]

    duplicate_checker.find_similar_memories.return_value = [
        {
            "content": "Alex is learning Python.",
            "similarity": 0.95
        }
    ]

    provider_manager.generate_response.return_value = """
    {
        "action": "UPDATE",
        "memory_to_supersede": "Alex is learning Python.",
        "reason": "The user has stopped learning Python and is now learning JavaScript."
    }
    """

    new_memory = Memory(
        content="Alex has stopped learning Python and is now learning JavaScript.",
        category="Skills"
    )

    result = resolver.resolve_conflicts(
        new_memory=new_memory,
        existing_memories=existing_memories
    )

    assert isinstance(result, ConflictResolution)
    assert result.action == "UPDATE"
    assert result.memory_to_supersede.content == "Alex is learning Python."
    assert result.new_memory == new_memory

    print("PASSED: Update classification.")


# Test 5: NEW despite similar candidates
def test_new_classification_despite_similar_candidates():

    resolver, embedding_engine, duplicate_checker, provider_manager = (
        create_resolver()
    )

    existing_memories = [
        {
            "content": "Alex is learning Python.",
            "category": "Skills",
            "embedding": "python_embedding"
        }
    ]

    # Deliberately return a candidate even though the facts are unrelated
    duplicate_checker.find_similar_memories.return_value = [
        {
            "content": "Alex is learning Python.",
            "similarity": 0.72
        }
    ]

    provider_manager.generate_response.return_value = """
    {
        "action": "NEW",
        "memory_to_supersede": null,
        "reason": "Photography is new information and does not replace the existing skill."
    }
    """

    new_memory = Memory(
        content="Alex enjoys photography.",
        category="Interests"
    )

    result = resolver.resolve_conflicts(
        new_memory=new_memory,
        existing_memories=existing_memories
    )

    assert isinstance(result, ConflictResolution)
    assert result.action == "NEW"
    assert result.new_memory == new_memory
    assert result.memory_to_supersede is None

    print("PASSED: New classification despite similar candidates.")
