from unittest.mock import MagicMock

from src.memory.embedding import EmbeddingEngine
from src.memory.duplicate_checker import DuplicateChecker


def test_duplicate_checker_finds_similar_memories():
    # 1. Mock the embedding engine
    embedding_engine = MagicMock(spec=EmbeddingEngine)
    embedding_engine.embedding_dimension = 384

    new_embedding = [0.1] * 384
    existing_embedding = [0.1] * 384

    embedding_engine.generate_embedding.return_value = new_embedding
    embedding_engine.calculate_similarity.return_value = 0.95

    # 2. Initialise DuplicateChecker
    duplicate_checker = DuplicateChecker(
        embedding_engine=embedding_engine,
        similarity_threshold=0.90,
    )

    # 3. Define existing memories
    existing_memories = [
        {
            "record_id": "record-001",
            "memory_id": "memory-001",
            "content": "Alex is studying Python programming.",
            "category": "Skills",
            "embedding": existing_embedding,
        },
        {
            "record_id": "record-002",
            "memory_id": "memory-002",
            "content": "Alex enjoys photography.",
            "category": "Interests",
            "embedding": [0.2] * 384,
        },
    ]

    # 4. Check for similar memories
    matches = duplicate_checker.find_similar_memories(
        new_memory="Alex is learning Python programming.",
        existing_memories=existing_memories,
    )

    # 5. Verify the results
    assert len(matches) == 2
    assert matches[0]["content"] == "Alex is studying Python programming."
    assert matches[0]["similarity"] == 0.95

    # 6. Verify embedding generation
    embedding_engine.generate_embedding.assert_called_once_with(
        "Alex is learning Python programming."
    )

    # 7. Verify similarity calculations
    assert embedding_engine.calculate_similarity.call_count == 2


def test_duplicate_checker_respects_similarity_threshold():
    # 1. Mock the embedding engine
    embedding_engine = MagicMock(spec=EmbeddingEngine)
    embedding_engine.embedding_dimension = 384

    embedding_engine.generate_embedding.return_value = [0.1] * 384
    embedding_engine.calculate_similarity.return_value = 0.75

    # 2. Initialise DuplicateChecker
    duplicate_checker = DuplicateChecker(
        embedding_engine=embedding_engine,
        similarity_threshold=0.90,
    )

    # 3. Define an existing memory
    existing_memories = [
        {
            "content": "Alex is studying Python programming.",
            "embedding": [0.1] * 384,
        }
    ]

    # 4. Check for similar memories
    matches = duplicate_checker.find_similar_memories(
        new_memory="Alex enjoys photography.",
        existing_memories=existing_memories,
    )

    # 5. Verify that the memory is not considered similar
    assert matches == []


def test_duplicate_checker_sorts_matches_by_similarity():
    # 1. Mock the embedding engine
    embedding_engine = MagicMock(spec=EmbeddingEngine)
    embedding_engine.embedding_dimension = 384

    embedding_engine.generate_embedding.return_value = [0.1] * 384

    # Return different similarity scores for each comparison
    embedding_engine.calculate_similarity.side_effect = [
        0.75,
        0.95,
        0.85,
    ]

    # 2. Initialise DuplicateChecker
    duplicate_checker = DuplicateChecker(
        embedding_engine=embedding_engine,
        similarity_threshold=0.70,
    )

    # 3. Define existing memories
    existing_memories = [
        {"content": "Memory A", "embedding": [0.1] * 384},
        {"content": "Memory B", "embedding": [0.2] * 384},
        {"content": "Memory C", "embedding": [0.3] * 384},
    ]

    # 4. Find similar memories
    matches = duplicate_checker.find_similar_memories(
        new_memory="New memory",
        existing_memories=existing_memories,
    )

    # 5. Verify descending similarity order
    assert len(matches) == 3
    assert matches[0]["content"] == "Memory B"
    assert matches[1]["content"] == "Memory C"
    assert matches[2]["content"] == "Memory A"

    assert [match["similarity"] for match in matches] == [0.95, 0.85, 0.75]
