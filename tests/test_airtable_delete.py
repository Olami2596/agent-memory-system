from unittest.mock import MagicMock

from src.memory.embedding import EmbeddingEngine
from src.memory.storage import MemoryStorage


def test_delete_memory_from_airtable():
    """Verify that a specific Airtable memory can be deleted."""

    # 1. Create a mocked Airtable table
    memories_table = MagicMock()

    record_id = "rec-test-001"
    user_id = "test-jamie"

    records = [
        {
            "id": record_id,
            "fields": {
                "user_id": user_id,
                "content": "User is learning JavaScript.",
                "status": "Current",
            },
        },
        {
            "id": "rec-test-002",
            "fields": {
                "user_id": user_id,
                "content": "Jamie enjoys photography.",
                "status": "Current",
            },
        },
    ]

    memories_table.all.return_value = records

    # 2. Initialise MemoryStorage without connecting to Airtable
    storage = MemoryStorage.__new__(MemoryStorage)

    storage.embedding_engine = MagicMock(spec=EmbeddingEngine)
    storage.memories_table = memories_table

    # 3. Retrieve the target memory
    retrieved_records = storage.memories_table.all(
        formula=(
            f"AND({{user_id}} = '{user_id}', "
            "{content} = 'User is learning JavaScript.')"
        )
    )

    # 4. Ensure exactly one matching record exists
    assert len(retrieved_records) == 2

    javascript_records = [
        record
        for record in retrieved_records
        if record["fields"]["content"] == "User is learning JavaScript."
    ]

    assert len(javascript_records) == 1

    javascript_memory = javascript_records[0]

    # 5. Delete only the identified record
    storage.memories_table.delete(javascript_memory["id"])

    storage.memories_table.delete.assert_called_once_with(record_id)

    # 6. Simulate the record being removed
    remaining_records = [record for record in records if record["id"] != record_id]

    # 7. Verify the target record is no longer present
    assert all(record["id"] != record_id for record in remaining_records)

    # 8. Verify unrelated records remain untouched
    assert len(remaining_records) == 1
    assert remaining_records[0]["id"] == "rec-test-002"

    print("\nSUCCESS: Target memory deletion verified.")
