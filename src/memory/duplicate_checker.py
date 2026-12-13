import numpy as np

from src.memory.embedding import EmbeddingEngine


class DuplicateChecker:
    def __init__(
        self, embedding_engine: EmbeddingEngine, similarity_threshold: float = 0.70
    ) -> None:
        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
            or not np.isfinite(similarity_threshold)
            or not 0.0 <= similarity_threshold <= 1.0
        ):
            raise ValueError(
                "Similarity threshold must be a finite number between 0 and 1."
            )
        self.embedding_engine = embedding_engine
        self.similarity_threshold = float(similarity_threshold)

    def is_similar(self, similarity_score: float) -> bool:
        return similarity_score >= self.similarity_threshold

    def find_similar_memories(
        self, new_memory: str, existing_memories: list[dict], new_embedding=None
    ) -> list[dict]:
        if not isinstance(new_memory, str) or not new_memory.strip():
            raise ValueError("new_memory must be a non-empty string.")
        if not isinstance(existing_memories, list):
            raise TypeError("existing_memories must be a list.")
        if new_embedding is None:
            new_embedding = self.embedding_engine.generate_embedding(new_memory)
        new_embedding = np.asarray(new_embedding, dtype=float)
        expected_shape = (self.embedding_engine.embedding_dimension,)
        if new_embedding.shape != expected_shape:
            raise ValueError("New memory embedding has an invalid dimension.")
        if not np.all(np.isfinite(new_embedding)) or np.linalg.norm(new_embedding) == 0:
            raise ValueError("New memory embedding must be finite and non-zero.")

        matches = []
        for memory in existing_memories:
            if not isinstance(memory, dict):
                continue
            content = memory.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            try:
                candidate = np.asarray(memory.get("embedding"), dtype=float)
                if candidate.shape != expected_shape:
                    continue
                if not np.all(np.isfinite(candidate)) or np.linalg.norm(candidate) == 0:
                    continue
                similarity = self.embedding_engine.calculate_similarity(
                    new_embedding, candidate
                )
            except (TypeError, ValueError):
                continue
            if np.isfinite(similarity) and self.is_similar(similarity):
                matches.append({"content": content, "similarity": float(similarity)})
        matches.sort(key=lambda item: item["similarity"], reverse=True)
        return matches
