import json
import os

import numpy as np
from datetime import datetime, timezone
from uuid import uuid4

from dotenv import load_dotenv
from pyairtable import Api

from src.memory.schemas import Memory
from src.memory.embedding import EmbeddingEngine
from src.memory.conflict_resolver import ConflictResolver
from src.memory.validators import validate_user_id


class MemoryStorage:
    def __init__(
        self, embedding_engine: EmbeddingEngine, conflict_resolver: ConflictResolver
    ) -> None:
        load_dotenv()
        api_key = os.getenv("AIRTABLE_API_KEY")
        base_id = os.getenv("AIRTABLE_BASE_ID")
        if not api_key:
            raise ValueError("AIRTABLE_API_KEY is missing from .env")
        if not base_id:
            raise ValueError("AIRTABLE_BASE_ID is missing from .env")

        self.api = Api(api_key)
        self.base = self.api.base(base_id)
        self.memories_table = self.base.table("Memories")
        self.embedding_engine = embedding_engine
        self.conflict_resolver = conflict_resolver
        self.embedding_dimension = embedding_engine.embedding_dimension
        self.embedding_model = embedding_engine.model_name

    def _validate_embedding(self, embedding) -> np.ndarray:
        embedding_array = np.asarray(embedding, dtype=float)
        if embedding_array.shape != (self.embedding_dimension,):
            raise ValueError(
                f"Embedding must have {self.embedding_dimension} dimensions."
            )
        if not np.all(np.isfinite(embedding_array)):
            raise ValueError("Embedding contains invalid numerical values.")
        if np.linalg.norm(embedding_array) == 0:
            raise ValueError("Embedding cannot be a zero vector.")
        return embedding_array

    def save_memories(self, memories: list[Memory], user_id: str) -> list[str]:
        user_id = validate_user_id(user_id)
        if not isinstance(memories, list):
            raise TypeError("memories must be a list.")
        if any(not isinstance(memory, Memory) for memory in memories):
            raise TypeError("Every item in memories must be a Memory instance.")

        saved_memory_ids = []
        for memory in memories:
            existing_memories = self.get_memories_by_user(user_id)
            resolution = self.conflict_resolver.resolve_conflicts(
                new_memory=memory, existing_memories=existing_memories
            )
            if resolution.action == "DUPLICATE":
                continue
            if resolution.action not in ("NEW", "UPDATE"):
                raise ValueError(f"Unsupported resolution action: {resolution.action}")
            new_memory = resolution.new_memory
            if new_memory is None:
                raise ValueError("NEW and UPDATE resolutions require a new memory.")

            old_record_id = None
            if resolution.action == "UPDATE":
                if resolution.memory_to_supersede is None:
                    raise ValueError(
                        "UPDATE resolutions require a memory to supersede."
                    )
                old_content = resolution.memory_to_supersede.content
                matching_records = [
                    item for item in existing_memories if item["content"] == old_content
                ]
                if len(matching_records) != 1:
                    raise ValueError(
                        "Could not uniquely identify the Airtable record to supersede."
                    )
                old_record_id = matching_records[0]["record_id"]

            embedding = self._validate_embedding(
                self.embedding_engine.generate_embedding(new_memory.content)
            )
            timestamp = datetime.now(timezone.utc).isoformat()
            new_memory_id = str(uuid4())
            record = {
                "memory_id": new_memory_id,
                "user_id": user_id,
                "content": new_memory.content,
                "category": new_memory.category,
                "status": "Current",
                "embedding": json.dumps(embedding.tolist()),
                "embedding_model": self.embedding_model,
                "created_at": timestamp,
                "updated_at": timestamp,
                "superseded_by": "",
            }
            self.memories_table.create(record)
            saved_memory_ids.append(new_memory_id)

            if resolution.action == "UPDATE":
                try:
                    self.memories_table.update(
                        old_record_id,
                        {
                            "status": "Superseded",
                            "superseded_by": new_memory_id,
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                except Exception as error:
                    raise RuntimeError(
                        "The replacement memory was created successfully, but the old "
                        "memory could not be superseded. "
                        f"New memory ID: {new_memory_id}. Old Airtable record ID: "
                        f"{old_record_id}. Manual reconciliation may be required."
                    ) from error
        return saved_memory_ids

    def _get_current_memories(
        self, user_id: str, backfill: bool = False
    ) -> tuple[list[dict], int]:
        user_id = validate_user_id(user_id)
        formula = f"AND({{user_id}}='{user_id}',{{status}}='Current')"
        records = self.memories_table.all(formula=formula)
        valid_memories = []
        updated_count = 0

        for record in records:
            if not isinstance(record, dict):
                continue
            fields = record.get("fields")
            record_id = record.get("id")
            if not isinstance(fields, dict):
                continue
            if not isinstance(record_id, str) or not record_id.strip():
                continue

            memory_id = fields.get("memory_id")
            content = fields.get("content")
            category = fields.get("category")
            if not isinstance(memory_id, str) or not memory_id.strip():
                continue
            if not isinstance(content, str) or not content.strip():
                continue
            if not isinstance(category, str) or not category.strip():
                continue

            model_is_current = fields.get("embedding_model") == self.embedding_model
            embedding_json = fields.get("embedding")
            try:
                if not model_is_current:
                    raise ValueError("Embedding model is missing or outdated.")
                if not isinstance(embedding_json, str) or not embedding_json.strip():
                    raise ValueError("Missing or invalid embedding data.")
                embedding_array = self._validate_embedding(json.loads(embedding_json))
            except (json.JSONDecodeError, TypeError, ValueError):
                if not backfill:
                    continue
                embedding_array = self._validate_embedding(
                    self.embedding_engine.generate_embedding(content)
                )
                self.memories_table.update(
                    record_id,
                    {
                        "embedding": json.dumps(embedding_array.tolist()),
                        "embedding_model": self.embedding_model,
                    },
                )
                updated_count += 1

            normalized_record = {"id": record_id, "fields": dict(fields)}
            normalized_record["fields"]["embedding"] = embedding_array
            normalized_record["fields"]["embedding_model"] = self.embedding_model
            valid_memories.append(normalized_record)

        return valid_memories, updated_count

    def get_memories_by_user(self, user_id: str) -> list[dict]:
        user_id = validate_user_id(user_id)
        # Normal retrieval is read-only; repairs/migrations are explicit.
        memories, _ = self._get_current_memories(user_id, backfill=False)
        return [
            {
                "record_id": record["id"],
                "memory_id": record["fields"]["memory_id"],
                "content": record["fields"]["content"],
                "category": record["fields"]["category"],
                "embedding": record["fields"]["embedding"],
            }
            for record in memories
        ]

    def backfill_missing_embeddings(self, user_id: str) -> int:
        user_id = validate_user_id(user_id)
        _, updated_count = self._get_current_memories(user_id, backfill=True)
        return updated_count
