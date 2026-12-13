import json
import numpy as np
from unittest.mock import MagicMock

from src.memory.embedding import EmbeddingEngine
from src.memory.storage import MemoryStorage


def create_test_storage(records):
    """Create MemoryStorage with mocked Airtable records."""

    embedding_engine = MagicMock(spec=EmbeddingEngine)
    embedding_engine.embedding_dimension = 384
    embedding_engine.model_name = "all-MiniLM-L6-v2"

    embedding_engine.generate_embedding.return_value = np.array([0.1] * 384)

    storage = MemoryStorage.__new__(MemoryStorage)

    storage.embedding_engine = embedding_engine
    storage.embedding_dimension = 384
    storage.embedding_model = "all-MiniLM-L6-v2"

    storage.memories_table = MagicMock()

    storage.memories_table.all.return_value = records

    # Simulate Airtable updating the record.
    def update_record(record_id, fields):
        for record in records:
            if record["id"] == record_id:
                record["fields"].update(fields)
                return record

        raise ValueError(f"Record {record_id} not found.")

    storage.memories_table.update.side_effect = update_record

    return storage, embedding_engine


def test_backfill_missing_embeddings():
    """Missing embeddings should be regenerated and persisted."""

    records = [
        {
            "id": "record-001",
            "fields": {
                "memory_id": "memory-001",
                "user_id": "test-user-101",
                "content": "Alex is learning Python.",
                "category": "Skills",
                "status": "Current",
                "embedding": "",
            },
        }
    ]

    storage, embedding_engine = create_test_storage(records)

    # 1. Run the backfill
    updated_count = storage.backfill_missing_embeddings("test-user-101")

    assert updated_count == 1

    # 2. Verify embedding generation
    embedding_engine.generate_embedding.assert_called_once_with(
        "Alex is learning Python."
    )

    # 3. Verify Airtable was updated
    storage.memories_table.update.assert_called_once()

    updated_record = records[0]

    # 4. Verify the backfilled embedding
    embedding = updated_record["fields"]["embedding"]

    assert isinstance(embedding, str)

    decoded_embedding = np.asarray(json.loads(embedding), dtype=float)

    assert decoded_embedding.shape == (384,)
    assert np.allclose(decoded_embedding, 0.1)
    assert updated_record["fields"]["embedding_model"] == "all-MiniLM-L6-v2"

    # 5. Retrieve the memory again
    memories = storage.get_memories_by_user("test-user-101")

    assert len(memories) == 1

    retrieved_memory = memories[0]

    # 6. Verify the normalized embedding
    assert isinstance(retrieved_memory["embedding"], np.ndarray)
    assert retrieved_memory["embedding"].shape == (384,)

    print("\nSUCCESS: Missing embedding was backfilled and verified.")


def test_backfill_does_not_regenerate_valid_embeddings():
    """Existing valid embeddings should not be regenerated."""

    valid_embedding = [0.1] * 384

    records = [
        {
            "id": "record-002",
            "fields": {
                "memory_id": "memory-002",
                "user_id": "test-user-101",
                "content": "Alex enjoys photography.",
                "category": "Interests",
                "status": "Current",
                "embedding": json.dumps(valid_embedding),
                "embedding_model": "all-MiniLM-L6-v2",
            },
        }
    ]

    storage, embedding_engine = create_test_storage(records)

    # Run the backfill
    updated_count = storage.backfill_missing_embeddings("test-user-101")

    assert updated_count == 0

    # No new embedding should have been generated.
    embedding_engine.generate_embedding.assert_not_called()

    # No Airtable update should have occurred.
    storage.memories_table.update.assert_not_called()

    print("\nSUCCESS: Existing valid embedding was preserved.")
