import numpy as np
from src.memory.embedding import EmbeddingEngine

# Initialise the embedding engine
engine = EmbeddingEngine()

# Define the three sentence pairs
test_pairs = [
    ("Alex is learning Python.", "Alex is learning Python."),
    ("Alex is learning Python.", "Alex is studying Python programming."),
    ("Alex is learning Python.", "The weather is beautiful today."),
]

# Generate embeddings and calculate similarity
for sentence_a, sentence_b in test_pairs:
    embedding_a = engine.generate_embedding(sentence_a)
    embedding_b = engine.generate_embedding(sentence_b)

    similarity = engine.calculate_similarity(embedding_a, embedding_b)

    print(f"\nSentence A: {sentence_a}")
    print(f"Sentence B: {sentence_b}")
    print(f"Similarity Score: {similarity:.4f}")

# Test zero-vector validation
try:
    engine.calculate_similarity(
        np.zeros(384),
        np.zeros(384)
    )
except ValueError as error:
    print("Zero vector test:", error)


# Test incompatible dimensions
try:
    engine.calculate_similarity(
        np.zeros(384),
        np.zeros(256)
    )
except ValueError as error:
    print("Dimension test:", error)


def test_generate_embedding_for_user_question():
    engine = EmbeddingEngine()

    question = "What programming language am I learning?"

    embedding = engine.generate_embedding(question)

    # Verify the returned object is a NumPy array
    assert isinstance(embedding, np.ndarray)

    # Verify the embedding has 384 dimensions
    assert embedding.shape == (384,)

    # Verify all values are finite
    assert np.all(np.isfinite(embedding))

    # Verify the embedding is not a zero vector
    assert np.linalg.norm(embedding) > 0
