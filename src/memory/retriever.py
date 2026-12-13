import numpy as np

from src.memory.embedding import EmbeddingEngine
from src.memory.storage import MemoryStorage
from src.memory.validators import validate_user_id


class MemoryRetriever:
    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        memory_storage: MemoryStorage,
        similarity_threshold: float = 0.70,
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
        self.memory_storage = memory_storage
        self.embedding_dimension = embedding_engine.embedding_dimension
        self.similarity_threshold = float(similarity_threshold)

    def retrieve_relevant_memories(
        self, question: str, user_id: str, top_k: int = 5
    ) -> list[dict]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")
        # Preserve the retriever's public ValueError contract for missing/non-string IDs.
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id cannot be empty.")
        user_id = validate_user_id(user_id)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        question_embedding = np.asarray(
            self.embedding_engine.generate_embedding(question.strip()), dtype=float
        )
        if question_embedding.shape != (self.embedding_dimension,):
            raise ValueError(
                f"Question embedding must have {self.embedding_dimension} dimensions."
            )
        if not np.all(np.isfinite(question_embedding)):
            raise ValueError("Question embedding contains invalid numerical values.")
        if np.linalg.norm(question_embedding) == 0:
            raise ValueError("Question embedding cannot be a zero vector.")

        existing_memories = self.memory_storage.get_memories_by_user(user_id)
        relevant_memories = []
        for memory in existing_memories:
            if not self._is_valid_memory(memory):
                continue
            memory_embedding = np.asarray(memory["embedding"], dtype=float)
            similarity = self.embedding_engine.calculate_similarity(
                question_embedding, memory_embedding
            )
            if np.isfinite(similarity) and similarity >= self.similarity_threshold:
                relevant_memories.append(
                    {
                        "memory_id": memory["memory_id"],
                        "content": memory["content"],
                        "category": memory["category"],
                        "similarity": similarity,
                    }
                )
        relevant_memories.sort(key=lambda item: item["similarity"], reverse=True)
        return relevant_memories[:top_k]

    def _is_valid_memory(self, memory: dict) -> bool:
        if not isinstance(memory, dict):
            return False
        for field in ("memory_id", "content", "category"):
            value = memory.get(field)
            if not isinstance(value, str) or not value.strip():
                return False
        try:
            embedding = np.asarray(memory.get("embedding"), dtype=float)
        except (TypeError, ValueError):
            return False
        if embedding.shape != (self.embedding_dimension,):
            return False
        if not np.all(np.isfinite(embedding)):
            return False
        return bool(np.linalg.norm(embedding) > 0)
