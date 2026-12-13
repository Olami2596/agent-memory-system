import numpy as np
import pytest

from src.memory.duplicate_checker import DuplicateChecker


class FakeEmbeddingEngine:
    """Small deterministic embedding engine for isolated unit tests."""

    embedding_dimension = 3

    def __init__(self):
        self.generate_calls = []

    def generate_embedding(self, text):
        self.generate_calls.append(text)
        return np.array([1.0, 0.0, 0.0])

    def calculate_similarity(self, embedding_a, embedding_b):
        vector_a = np.asarray(embedding_a, dtype=float)
        vector_b = np.asarray(embedding_b, dtype=float)
        return float(
            np.dot(vector_a, vector_b)
            / (np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
        )


@pytest.fixture
def embedding_engine():
    return FakeEmbeddingEngine()


@pytest.fixture
def checker(embedding_engine):
    return DuplicateChecker(
        embedding_engine=embedding_engine,
        similarity_threshold=0.70,
    )


def vector_with_similarity(score):
    """Return a unit vector whose cosine similarity to [1, 0, 0] is score."""
    return np.array([score, np.sqrt(1.0 - score**2), 0.0])


def test_exact_duplicate_is_returned(checker):
    memories = [
        {
            "content": "Alex is learning Python.",
            "embedding": np.array([1.0, 0.0, 0.0]),
        },
        {
            "content": "Alex enjoys video games.",
            "embedding": np.array([0.0, 1.0, 0.0]),
        },
    ]

    matches = checker.find_similar_memories("Alex is learning Python.", memories)

    assert len(matches) == 1
    assert matches[0]["content"] == "Alex is learning Python."
    assert matches[0]["similarity"] == pytest.approx(1.0)


def test_reworded_similar_memory_is_returned(checker):
    memories = [
        {
            "content": "Alex is learning Python.",
            "embedding": vector_with_similarity(0.85),
        }
    ]

    matches = checker.find_similar_memories(
        "Alex is studying Python programming.", memories
    )

    assert len(matches) == 1
    assert matches[0]["similarity"] == pytest.approx(0.85)


def test_unrelated_memory_below_threshold_is_not_returned(checker):
    memories = [
        {
            "content": "Alex is learning Python.",
            "embedding": vector_with_similarity(0.20),
        }
    ]

    matches = checker.find_similar_memories("The weather is beautiful today.", memories)

    assert matches == []


def test_multiple_matches_are_sorted_by_similarity(checker):
    memories = [
        {"content": "Memory one", "embedding": vector_with_similarity(0.80)},
        {"content": "Memory two", "embedding": vector_with_similarity(0.95)},
        {"content": "Memory three", "embedding": vector_with_similarity(0.75)},
    ]

    matches = checker.find_similar_memories("New memory", memories)

    assert [item["content"] for item in matches] == [
        "Memory two",
        "Memory one",
        "Memory three",
    ]


def test_configured_threshold_is_respected(embedding_engine):
    checker = DuplicateChecker(embedding_engine, similarity_threshold=0.90)

    assert checker.is_similar(0.95) is True
    assert checker.is_similar(0.85) is False


@pytest.mark.parametrize(
    "invalid_threshold",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, False, "0.7"],
)
def test_invalid_thresholds_are_rejected(embedding_engine, invalid_threshold):
    with pytest.raises(ValueError):
        DuplicateChecker(embedding_engine, invalid_threshold)


@pytest.mark.parametrize("valid_threshold", [0.0, 1.0])
def test_valid_threshold_boundaries_are_accepted(embedding_engine, valid_threshold):
    checker = DuplicateChecker(embedding_engine, valid_threshold)
    assert checker.similarity_threshold == valid_threshold


def test_supplied_embedding_is_reused(checker, embedding_engine):
    supplied_embedding = np.array([1.0, 0.0, 0.0])
    memories = [
        {
            "content": "Alex is learning Python.",
            "embedding": np.array([1.0, 0.0, 0.0]),
        }
    ]

    checker.find_similar_memories(
        new_memory="Alex is learning Python.",
        existing_memories=memories,
        new_embedding=supplied_embedding,
    )

    assert embedding_engine.generate_calls == []


def test_embedding_is_generated_when_not_supplied(checker, embedding_engine):
    checker.find_similar_memories(
        new_memory="A new fact",
        existing_memories=[],
    )

    assert embedding_engine.generate_calls == ["A new fact"]


def test_malformed_existing_memories_are_skipped(checker):
    memories = [
        None,
        "not a memory dictionary",
        {},
        {"content": "", "embedding": np.array([1.0, 0.0, 0.0])},
        {"content": "Missing embedding"},
        {"content": "String embedding", "embedding": "not-a-vector"},
        {"content": "Wrong dimensions", "embedding": np.array([1.0, 0.0])},
        {"content": "Zero vector", "embedding": np.zeros(3)},
        {
            "content": "Non-finite vector",
            "embedding": np.array([np.nan, 0.0, 0.0]),
        },
        {
            "content": "Valid memory",
            "embedding": np.array([1.0, 0.0, 0.0]),
        },
    ]

    matches = checker.find_similar_memories("New memory", memories)

    assert len(matches) == 1
    assert matches[0]["content"] == "Valid memory"


@pytest.mark.parametrize(
    "invalid_embedding",
    [
        np.array([1.0, 0.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([np.nan, 0.0, 0.0]),
    ],
)
def test_invalid_new_embeddings_are_rejected(checker, invalid_embedding):
    with pytest.raises(ValueError):
        checker.find_similar_memories(
            new_memory="New memory",
            existing_memories=[],
            new_embedding=invalid_embedding,
        )


def test_non_list_existing_memories_are_rejected(checker):
    with pytest.raises(TypeError):
        checker.find_similar_memories("New memory", existing_memories=())
