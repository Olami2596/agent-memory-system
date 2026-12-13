import pytest
import numpy as np

from unittest.mock import MagicMock

from src.memory.retriever import MemoryRetriever

# --------------------------------------------------
# Helper functions
# --------------------------------------------------


def create_retriever(memories=None, question_embedding=None, similarity_threshold=0.70):
    embedding_engine = MagicMock()
    embedding_engine.embedding_dimension = 384
    memory_storage = MagicMock()

    if question_embedding is None:
        question_embedding = np.ones(384)

    embedding_engine.generate_embedding.return_value = question_embedding

    # Use the first value of each mock memory embedding
    # as its similarity score.
    embedding_engine.calculate_similarity.side_effect = (
        lambda question, memory_embedding: float(memory_embedding[0])
    )

    memory_storage.get_memories_by_user.return_value = (
        memories if memories is not None else []
    )

    retriever = MemoryRetriever(
        embedding_engine=embedding_engine,
        memory_storage=memory_storage,
        similarity_threshold=similarity_threshold,
    )

    return retriever, embedding_engine, memory_storage


def create_memory(memory_id, content, category, similarity):
    return {
        "memory_id": memory_id,
        "content": content,
        "category": category,
        "embedding": np.full(384, similarity),
    }


# --------------------------------------------------
# Test 1: Successful retrieval
# --------------------------------------------------


def test_successful_retrieval():
    memories = [create_memory("mem-001", "Alex is learning Python.", "Skills", 0.89)]

    retriever, embedding_engine, memory_storage = create_retriever(memories=memories)

    result = retriever.retrieve_relevant_memories(
        question="  What programming language am I learning?  ", user_id="  alex-001  "
    )

    assert len(result) == 1
    assert result[0]["memory_id"] == "mem-001"
    assert result[0]["content"] == "Alex is learning Python."
    assert result[0]["category"] == "Skills"
    assert result[0]["similarity"] == pytest.approx(0.89)

    # Verify input normalization
    embedding_engine.generate_embedding.assert_called_once_with(
        "What programming language am I learning?"
    )

    memory_storage.get_memories_by_user.assert_called_once_with("alex-001")

    # Embeddings should not appear in the returned result
    assert "embedding" not in result[0]


# --------------------------------------------------
# Test 2: Filtering irrelevant memories
# --------------------------------------------------


def test_filtering_irrelevant_memories():
    memories = [
        create_memory("mem-001", "Alex is learning Python.", "Skills", 0.89),
        create_memory("mem-002", "Alex enjoys photography.", "Interests", 0.12),
        create_memory(
            "mem-003", "Alex is building a Django application.", "Projects", 0.76
        ),
        create_memory("mem-004", "Alex works as a software developer.", "Skills", 0.68),
    ]

    retriever, _, _ = create_retriever(memories=memories)

    result = retriever.retrieve_relevant_memories(
        question="What programming language am I learning?", user_id="alex-001"
    )

    assert len(result) == 2

    returned_ids = [memory["memory_id"] for memory in result]

    assert "mem-001" in returned_ids
    assert "mem-003" in returned_ids
    assert "mem-002" not in returned_ids
    assert "mem-004" not in returned_ids


# --------------------------------------------------
# Test 3: Descending similarity sorting
# --------------------------------------------------


def test_descending_similarity_sorting():
    memories = [
        create_memory("mem-001", "Memory A", "Skills", 0.75),
        create_memory("mem-002", "Memory B", "Skills", 0.95),
        create_memory("mem-003", "Memory C", "Skills", 0.82),
    ]

    retriever, _, _ = create_retriever(memories=memories)

    result = retriever.retrieve_relevant_memories(
        question="Tell me about my skills.", user_id="alex-001"
    )

    similarities = [memory["similarity"] for memory in result]

    assert similarities == sorted(similarities, reverse=True)

    assert similarities == pytest.approx([0.95, 0.82, 0.75])


# --------------------------------------------------
# Test 4: top_k limiting
# --------------------------------------------------


def test_top_k_limiting():
    memories = [
        create_memory("mem-001", "Memory A", "Skills", 0.95),
        create_memory("mem-002", "Memory B", "Skills", 0.90),
        create_memory("mem-003", "Memory C", "Skills", 0.85),
        create_memory("mem-004", "Memory D", "Skills", 0.80),
    ]

    retriever, _, _ = create_retriever(memories=memories)

    result = retriever.retrieve_relevant_memories(
        question="Tell me about my skills.", user_id="alex-001", top_k=2
    )

    assert len(result) == 2

    assert result[0]["similarity"] == pytest.approx(0.95)
    assert result[1]["similarity"] == pytest.approx(0.90)


# --------------------------------------------------
# Test 5: Empty memory storage
# --------------------------------------------------


def test_empty_memory_storage():
    retriever, embedding_engine, memory_storage = create_retriever(memories=[])

    result = retriever.retrieve_relevant_memories(
        question="What do you know about me?", user_id="alex-001"
    )

    assert result == []

    embedding_engine.generate_embedding.assert_called_once()

    memory_storage.get_memories_by_user.assert_called_once_with("alex-001")

    embedding_engine.calculate_similarity.assert_not_called()


# --------------------------------------------------
# Test 6: Invalid questions
# --------------------------------------------------


@pytest.mark.parametrize("question", ["", "   ", None, 123])
def test_invalid_questions(question):
    retriever, embedding_engine, memory_storage = create_retriever()

    with pytest.raises(ValueError, match="Question cannot be empty"):
        retriever.retrieve_relevant_memories(question=question, user_id="alex-001")

    embedding_engine.generate_embedding.assert_not_called()
    memory_storage.get_memories_by_user.assert_not_called()


# --------------------------------------------------
# Test 7: Invalid user IDs
# --------------------------------------------------


@pytest.mark.parametrize("user_id", ["", "   ", None, 123])
def test_invalid_user_ids(user_id):
    retriever, embedding_engine, memory_storage = create_retriever()

    with pytest.raises(ValueError, match="user_id cannot be empty"):
        retriever.retrieve_relevant_memories(
            question="What do you know about me?", user_id=user_id
        )

    embedding_engine.generate_embedding.assert_not_called()
    memory_storage.get_memories_by_user.assert_not_called()


# --------------------------------------------------
# Test 8: Invalid top_k values
# --------------------------------------------------


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5", None])
def test_invalid_top_k(top_k):
    retriever, embedding_engine, memory_storage = create_retriever()

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        retriever.retrieve_relevant_memories(
            question="What do you know about me?", user_id="alex-001", top_k=top_k
        )

    embedding_engine.generate_embedding.assert_not_called()
    memory_storage.get_memories_by_user.assert_not_called()


# --------------------------------------------------
# Test 9: Invalid similarity thresholds
# --------------------------------------------------


@pytest.mark.parametrize(
    "threshold", [-0.1, 1.1, "0.70", None, True, np.nan, np.inf, -np.inf]
)
def test_invalid_similarity_thresholds(threshold):
    embedding_engine = MagicMock()
    memory_storage = MagicMock()

    with pytest.raises(ValueError):
        MemoryRetriever(
            embedding_engine=embedding_engine,
            memory_storage=memory_storage,
            similarity_threshold=threshold,
        )


# --------------------------------------------------
# Test 10: Invalid question embeddings
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_embedding",
    [
        pytest.param(np.ones(256), id="incorrect-dimensions"),
        pytest.param(np.full(384, np.nan), id="nan-values"),
        pytest.param(np.full(384, np.inf), id="infinite-values"),
        pytest.param(np.zeros(384), id="zero-vector"),
    ],
)
def test_invalid_question_embeddings(invalid_embedding):
    retriever, embedding_engine, memory_storage = create_retriever(
        question_embedding=invalid_embedding
    )

    with pytest.raises(ValueError):
        retriever.retrieve_relevant_memories(
            question="What programming language am I learning?", user_id="alex-001"
        )

    embedding_engine.generate_embedding.assert_called_once()

    # Invalid embeddings should be rejected before Airtable retrieval
    memory_storage.get_memories_by_user.assert_not_called()

def test_malformed_records_are_skipped_without_blocking_valid_memories():
    valid_memory = create_memory(
        "mem-valid",
        "Alex is learning Python.",
        "Skills",
        0.90,
    )

    malformed_memories = [
        {"content": "Missing memory ID", "category": "Skills",
         "embedding": np.ones(384)},
        {"memory_id": "mem-002", "content": "Wrong dimensions",
         "category": "Skills", "embedding": np.ones(100)},
        {"memory_id": "mem-003", "content": "Contains NaN",
         "category": "Skills", "embedding": np.full(384, np.nan)},
        {"memory_id": "mem-004", "content": "Contains infinity",
         "category": "Skills", "embedding": np.full(384, np.inf)},
        {"memory_id": "mem-005", "content": "Missing embedding",
         "category": "Skills"},
        {"memory_id": "mem-006", "content": "Missing category",
         "embedding": np.ones(384)},
        None,
    ]

    retriever, _, _ = create_retriever(
        memories=malformed_memories + [valid_memory]
    )

    result = retriever.retrieve_relevant_memories(
        question="What am I learning?",
        user_id="alex-001",
    )

    assert len(result) == 1
    assert result[0]["memory_id"] == "mem-valid"