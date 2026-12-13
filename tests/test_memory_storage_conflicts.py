import numpy as np
import pytest

from unittest.mock import Mock

from src.memory import storage
from src.memory.storage import MemoryStorage
from src.memory.embedding import EmbeddingEngine
from src.memory.conflict_resolver import ConflictResolver
from src.memory.schemas import Memory, ConflictResolution


# Helper to initialise MemoryStorage without connecting to Airtable
def create_storage():

    storage = MemoryStorage.__new__(MemoryStorage)

    storage.embedding_engine = Mock(spec=EmbeddingEngine)
    storage.embedding_engine.embedding_dimension = 384
    storage.embedding_engine.model_name = "all-MiniLM-L6-v2"
    storage.embedding_dimension = 384
    storage.embedding_model = "all-MiniLM-L6-v2"

    storage.conflict_resolver = Mock(spec=ConflictResolver)
    storage.memories_table = Mock()

    # Return a valid 384-dimensional embedding
    storage.embedding_engine.generate_embedding.return_value = np.ones(384)

    # Mock memory retrieval
    storage.get_memories_by_user = Mock(return_value=[])

    return storage


# Helper to create an existing memory record
def create_existing_memory(
    record_id="rec123",
    memory_id="memory123",
    content="Alex is learning Python.",
    category="Skills",
):
    return {
        "record_id": record_id,
        "memory_id": memory_id,
        "content": content,
        "category": category,
        "embedding": np.ones(384),
    }


# Helper to create raw Airtable records
def create_airtable_record(
    record_id="rec123",
    memory_id="memory123",
    content="Alex is learning Python.",
    category="Skills",
    embedding=None,
):
    return {
        "id": record_id,
        "fields": {
            "memory_id": memory_id,
            "user_id": "user123",
            "content": content,
            "category": category,
            "status": "Current",
            "embedding": embedding,
            "embedding_model": "all-MiniLM-L6-v2",
        },
    }


# --------------------------------------------------
# TEST 1: Save a new memory
# --------------------------------------------------


def test_save_new_memory():

    storage = create_storage()

    new_memory = Memory(content="Alex enjoys photography.", category="Interests")

    storage.conflict_resolver.resolve_conflicts.return_value = ConflictResolution(
        action="NEW", new_memory=new_memory
    )

    saved_ids = storage.save_memories(memories=[new_memory], user_id="user123")

    storage.memories_table.create.assert_called_once()

    created_record = storage.memories_table.create.call_args[0][0]

    assert created_record["content"] == new_memory.content
    assert created_record["category"] == "Interests"
    assert created_record["status"] == "Current"
    assert created_record["user_id"] == "user123"

    assert len(saved_ids) == 1
    assert saved_ids[0] == created_record["memory_id"]

    storage.memories_table.update.assert_not_called()


# --------------------------------------------------
# TEST 2: Skip duplicate memory
# --------------------------------------------------


def test_skip_duplicate_memory():

    storage = create_storage()

    duplicate_memory = Memory(content="Alex is studying Python.", category="Skills")

    storage.conflict_resolver.resolve_conflicts.return_value = ConflictResolution(
        action="DUPLICATE"
    )

    saved_ids = storage.save_memories(memories=[duplicate_memory], user_id="user123")

    assert saved_ids == []

    storage.memories_table.create.assert_not_called()
    storage.memories_table.update.assert_not_called()

    storage.embedding_engine.generate_embedding.assert_not_called()


# --------------------------------------------------
# TEST 3: Update an existing memory
# --------------------------------------------------


def test_update_existing_memory():

    storage = create_storage()

    old_memory = create_existing_memory(
        record_id="rec_old123", content="Alex is learning Python."
    )

    storage.get_memories_by_user.return_value = [old_memory]

    new_memory = Memory(
        content="Alex has stopped learning Python and is now learning JavaScript.",
        category="Skills",
    )

    storage.conflict_resolver.resolve_conflicts.return_value = ConflictResolution(
        action="UPDATE",
        memory_to_supersede=Memory(
            content=old_memory["content"], category=old_memory["category"]
        ),
        new_memory=new_memory,
    )

    saved_ids = storage.save_memories(memories=[new_memory], user_id="user123")

    storage.memories_table.create.assert_called_once()

    created_record = storage.memories_table.create.call_args[0][0]

    new_memory_id = created_record["memory_id"]

    assert created_record["content"] == new_memory.content
    assert created_record["status"] == "Current"

    storage.memories_table.update.assert_called_once()

    updated_record_id = storage.memories_table.update.call_args[0][0]
    update_fields = storage.memories_table.update.call_args[0][1]

    assert updated_record_id == "rec_old123"
    assert update_fields["status"] == "Superseded"
    assert update_fields["superseded_by"] == new_memory_id

    assert saved_ids == [new_memory_id]

    calls = storage.memories_table.mock_calls

    create_index = next(
        index for index, operation in enumerate(calls) if operation[0] == "create"
    )

    update_index = next(
        index for index, operation in enumerate(calls) if operation[0] == "update"
    )

    assert create_index < update_index


# --------------------------------------------------
# TEST 4: Only the targeted memory is superseded
# --------------------------------------------------


def test_only_targeted_memory_is_superseded():

    storage = create_storage()

    python_memory = create_existing_memory(
        record_id="rec_python", content="Alex is learning Python."
    )

    photography_memory = create_existing_memory(
        record_id="rec_photography",
        memory_id="memory_photo",
        content="Alex enjoys photography.",
        category="Interests",
    )

    storage.get_memories_by_user.return_value = [python_memory, photography_memory]

    new_memory = Memory(content="Alex is now learning JavaScript.", category="Skills")

    storage.conflict_resolver.resolve_conflicts.return_value = ConflictResolution(
        action="UPDATE",
        memory_to_supersede=Memory(
            content="Alex is learning Python.", category="Skills"
        ),
        new_memory=new_memory,
    )

    storage.save_memories(memories=[new_memory], user_id="user123")

    storage.memories_table.update.assert_called_once()

    updated_record_id = storage.memories_table.update.call_args[0][0]

    assert updated_record_id == "rec_python"
    assert updated_record_id != "rec_photography"


# --------------------------------------------------
# TEST 5: Failed creation must not supersede old memory
# --------------------------------------------------


def test_failed_memory_creation_does_not_supersede_old():

    storage = create_storage()

    old_memory = create_existing_memory(record_id="rec_old123")

    storage.get_memories_by_user.return_value = [old_memory]

    new_memory = Memory(content="Alex is now learning JavaScript.", category="Skills")

    storage.conflict_resolver.resolve_conflicts.return_value = ConflictResolution(
        action="UPDATE",
        memory_to_supersede=Memory(
            content=old_memory["content"], category=old_memory["category"]
        ),
        new_memory=new_memory,
    )

    storage.memories_table.create.side_effect = RuntimeError(
        "Airtable creation failed."
    )

    with pytest.raises(RuntimeError):
        storage.save_memories(memories=[new_memory], user_id="user123")

    storage.memories_table.create.assert_called_once()
    storage.memories_table.update.assert_not_called()


# --------------------------------------------------
# TEST 6: Failed superseding update raises RuntimeError
# --------------------------------------------------


def test_failed_superseding_update_raises_error():

    storage = create_storage()

    old_memory = create_existing_memory(record_id="rec_old123")

    storage.get_memories_by_user.return_value = [old_memory]

    new_memory = Memory(content="Alex is now learning JavaScript.", category="Skills")

    storage.conflict_resolver.resolve_conflicts.return_value = ConflictResolution(
        action="UPDATE",
        memory_to_supersede=Memory(
            content=old_memory["content"], category=old_memory["category"]
        ),
        new_memory=new_memory,
    )

    storage.memories_table.update.side_effect = RuntimeError("Airtable update failed.")

    with pytest.raises(RuntimeError, match="replacement memory was created"):
        storage.save_memories(memories=[new_memory], user_id="user123")

    storage.memories_table.create.assert_called_once()

    created_record = storage.memories_table.create.call_args[0][0]

    assert created_record["status"] == "Current"

    storage.memories_table.update.assert_called_once()


# --------------------------------------------------
# TEST 7: Empty user ID is rejected
# --------------------------------------------------


def test_empty_user_id_is_rejected():

    storage = create_storage()

    new_memory = Memory(content="Alex enjoys photography.", category="Interests")

    with pytest.raises(ValueError, match="user_id cannot be empty"):
        storage.save_memories(memories=[new_memory], user_id="")

    storage.memories_table.create.assert_not_called()
    storage.memories_table.update.assert_not_called()

    storage.get_memories_by_user.assert_not_called()
    storage.conflict_resolver.resolve_conflicts.assert_not_called()


# --------------------------------------------------
# TEST 8: Retrieve and normalize user memories
# --------------------------------------------------


def test_get_memories_by_user():

    storage = create_storage()

    # Restore the actual MemoryStorage retrieval method
    del storage.get_memories_by_user

    embedding = np.ones(384)
    embedding_json = __import__("json").dumps(embedding.tolist())

    airtable_record = create_airtable_record(
        record_id="rec_python",
        memory_id="memory_python",
        content="Alex is learning Python.",
        category="Skills",
        embedding=embedding_json,
    )

    storage.memories_table.all.return_value = [airtable_record]

    memories = storage.get_memories_by_user("user123")

    assert len(memories) == 1

    memory = memories[0]

    assert memory["record_id"] == "rec_python"
    assert memory["memory_id"] == "memory_python"
    assert memory["content"] == "Alex is learning Python."
    assert memory["category"] == "Skills"

    assert isinstance(memory["embedding"], np.ndarray)
    assert memory["embedding"].shape == (384,)

    storage.memories_table.all.assert_called_once()


# --------------------------------------------------
# TEST 9: Backfill missing embeddings
# --------------------------------------------------


def test_backfill_missing_embeddings():

    storage = create_storage()

    airtable_record = create_airtable_record(
        record_id="rec_missing", content="Alex is learning Python.", embedding=""
    )

    storage.memories_table.all.return_value = [airtable_record]

    updated_count = storage.backfill_missing_embeddings("user123")

    assert updated_count == 1

    storage.embedding_engine.generate_embedding.assert_called_once_with(
        "Alex is learning Python."
    )

    storage.memories_table.update.assert_called_once()

    updated_record_id = storage.memories_table.update.call_args[0][0]
    updated_fields = storage.memories_table.update.call_args[0][1]

    assert updated_record_id == "rec_missing"

    saved_embedding = np.asarray(__import__("json").loads(updated_fields["embedding"]))

    assert saved_embedding.shape == (384,)
    assert np.all(saved_embedding == 1.0)


# --------------------------------------------------
# TEST 10: Invalid embedding is regenerated
# --------------------------------------------------


def test_invalid_embedding_is_backfilled():

    storage = create_storage()

    # Deliberately provide an embedding with the wrong dimension
    invalid_embedding = np.ones(100).tolist()

    airtable_record = create_airtable_record(
        record_id="rec_invalid",
        content="Alex is learning Python.",
        embedding=__import__("json").dumps(invalid_embedding),
    )

    storage.memories_table.all.return_value = [airtable_record]

    updated_count = storage.backfill_missing_embeddings("user123")

    assert updated_count == 1

    storage.embedding_engine.generate_embedding.assert_called_once_with(
        "Alex is learning Python."
    )

    storage.memories_table.update.assert_called_once()

    updated_record_id = storage.memories_table.update.call_args[0][0]
    updated_fields = storage.memories_table.update.call_args[0][1]

    assert updated_record_id == "rec_invalid"

    regenerated_embedding = np.asarray(
        __import__("json").loads(updated_fields["embedding"])
    )

    assert regenerated_embedding.shape == (384,)
    assert np.all(regenerated_embedding == 1.0)

@pytest.mark.parametrize(
    "user_id",
    [
        "user'123",
        "user{123}",
        "user;123",
        "user 123",
        "user/123",
        "user\\123",
        "user.123",
    ],
)
def test_invalid_user_ids_are_rejected_before_airtable_operations(user_id):
    storage = create_storage()

    with pytest.raises(ValueError, match="user_id must contain only"):
        storage.save_memories(
            memories=[
                Memory(content="Alex enjoys photography.", category="Interests")
            ],
            user_id=user_id,
        )

    storage.memories_table.create.assert_not_called()
    storage.memories_table.update.assert_not_called()
    storage.get_memories_by_user.assert_not_called()


def test_invalid_memory_list_is_rejected_before_writes():
    storage = create_storage()

    valid_memory = Memory(
        content="Alex enjoys photography.",
        category="Interests",
    )

    with pytest.raises(TypeError, match="Every item"):
        storage.save_memories(
            memories=[valid_memory, "not a Memory instance"],
            user_id="user123",
        )

    storage.memories_table.create.assert_not_called()
    storage.memories_table.update.assert_not_called()
    storage.get_memories_by_user.assert_not_called()


def test_non_list_memory_input_is_rejected():
    storage = create_storage()

    with pytest.raises(TypeError, match="memories must be a list"):
        storage.save_memories(
            memories="not a list",
            user_id="user123",
        )

    storage.memories_table.create.assert_not_called()


def test_incomplete_airtable_records_are_skipped():
    storage = create_storage()
    del storage.get_memories_by_user

    valid_embedding = __import__("json").dumps(np.ones(384).tolist())

    valid_record = create_airtable_record(
        record_id="rec_valid",
        memory_id="memory_valid",
        content="Alex is learning Python.",
        category="Skills",
        embedding=valid_embedding,
    )

    malformed_records = [
        None,
        {"id": "rec_missing_fields"},
        {"id": "rec_bad_fields", "fields": None},
        {"fields": {"memory_id": "missing-record-id"}},
        {"id": "rec_missing_memory_id", "fields": {
            "content": "Some content",
            "category": "Skills",
            "embedding": valid_embedding,
        }},
        {"id": "rec_missing_content", "fields": {
            "memory_id": "memory_missing_content",
            "category": "Skills",
            "embedding": valid_embedding,
        }},
        {"id": "rec_missing_category", "fields": {
            "memory_id": "memory_missing_category",
            "content": "Some content",
            "embedding": valid_embedding,
        }},
    ]

    storage.memories_table.all.return_value = malformed_records + [valid_record]

    memories = storage.get_memories_by_user("user123")

    assert len(memories) == 1
    assert memories[0]["memory_id"] == "memory_valid"
    assert memories[0]["content"] == "Alex is learning Python."