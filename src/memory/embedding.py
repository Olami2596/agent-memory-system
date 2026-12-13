import os

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


class EmbeddingEngine:
    """Generate and compare embeddings using a configurable sentence-transformer."""

    DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str | None = None) -> None:
        load_dotenv()
        configured_model = model_name or os.getenv(
            "EMBEDDING_MODEL", self.DEFAULT_MODEL_NAME
        )
        self.model_name = configured_model.strip()
        if not self.model_name:
            raise ValueError("The embedding model name cannot be empty.")

        self.model = SentenceTransformer(self.model_name)
        dimension = self.model.get_embedding_dimension()
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("The embedding model returned an invalid dimension.")
        self.embedding_dimension = dimension

    def generate_embedding(self, text: str) -> np.ndarray:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text to embed must be a non-empty string.")
        embedding = np.asarray(self.model.encode(text.strip()), dtype=float)
        if embedding.shape != (self.embedding_dimension,):
            raise ValueError(
                "The embedding model returned an unexpected vector dimension."
            )
        if not np.all(np.isfinite(embedding)):
            raise ValueError("The generated embedding contains invalid values.")
        if np.linalg.norm(embedding) == 0:
            raise ValueError("The generated embedding is a zero vector.")
        return embedding

    def calculate_similarity(
        self, embedding_a: np.ndarray, embedding_b: np.ndarray
    ) -> float:
        vector_a = np.asarray(embedding_a, dtype=float)
        vector_b = np.asarray(embedding_b, dtype=float)
        if vector_a.shape != vector_b.shape:
            raise ValueError("Embeddings must have the same dimensions.")
        if vector_a.ndim != 1:
            raise ValueError("Embeddings must be one-dimensional vectors.")
        if not np.all(np.isfinite(vector_a)) or not np.all(np.isfinite(vector_b)):
            raise ValueError("Embeddings must contain only finite values.")
        norm_a = np.linalg.norm(vector_a)
        norm_b = np.linalg.norm(vector_b)
        if norm_a == 0 or norm_b == 0:
            raise ValueError("Cannot calculate similarity for a zero vector.")
        similarity = np.dot(vector_a, vector_b) / (norm_a * norm_b)
        return float(np.clip(similarity, -1.0, 1.0))
