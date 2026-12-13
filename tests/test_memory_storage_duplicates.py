from unittest.mock import MagicMock, patch

from src.memory import storage
from src.memory.embedding import EmbeddingEngine
from src.memory.duplicate_checker import DuplicateChecker
from src.memory.storage import MemoryStorage
from src.memory.conflict_resolver import ConflictResolver
from src.memory.schemas import Memory, ConflictResolution


def create_test_storage(existing_memories=None):
    """Create MemoryStorage with mocked Airtable and conflict resolution."""

    embedding_engine = MagicMock(spec=EmbeddingEngine)
    embedding_engine.embedding_dimension = 384
    embedding_engine.model_name = "all-MiniLM-L6-v2"
    embedding_engine.generate_embedding.return_value = [0.1] * 384

    duplicate_checker = DuplicateChecker(
        embedding_engine=embedding_engine,
        similarity_threshold=0.90,
    )

    provider_manager = MagicMock()

    conflict_resolver = ConflictResolver(
        embedding_engine=embedding_engine,
        duplicate_checker=duplicate_checker,
        provider_manager=provider_manager,
    )

    storage = MemoryStorage.__new__(MemoryStorage)

    storage.embedding_engine = embedding_engine
    storage.embedding_dimension = 384
    storage.embedding_model = "all-MiniLM-L6-v2"
    storage.conflict_resolver = conflict_resolver
    storage.memories_table = MagicMock()

    storage.get_memories_by_user = MagicMock(return_value=existing_memories or [])

    return storage, conflict_resolver


def test_existing_duplicate_is_skipped():
    """An existing duplicate should not be saved."""

    duplicate_memory = Memory(
        content="Alex is studying Python programming.",
        category="Skills",
    )

    existing_memories = [
        {
            "record_id": "record-001",
            "memory_id": "memory-001",
            "content": "Alex is studying Python programming.",
            "category": "Skills",
            "embedding": [0.1] * 384,
        }
    ]

    storage, conflict_resolver = create_test_storage(existing_memories)

    with patch.object(
        conflict_resolver,
        "resolve_conflicts",
        return_value=ConflictResolution(action="DUPLICATE"),
    ) as mock_resolve:

        saved_ids = storage.save_memories(
            memories=[duplicate_memory],
            user_id="test-alex",
        )

    assert saved_ids == []
    storage.memories_table.create.assert_not_called()
    mock_resolve.assert_called_once()


def test_new_memory_is_saved():
    """A genuinely new memory should be saved."""

    new_memory = Memory(
        content="Alex enjoys photography.",
        category="Interests",
    )

    storage, conflict_resolver = create_test_storage()

    with patch.object(
        conflict_resolver,
        "resolve_conflicts",
        return_value=ConflictResolution(
            action="NEW",
            new_memory=new_memory,
        ),
    ) as mock_resolve:

        saved_ids = storage.save_memories(
            memories=[new_memory],
            user_id="test-alex",
        )

    assert len(saved_ids) == 1

    storage.memories_table.create.assert_called_once()

    created_record = storage.memories_table.create.call_args.args[0]

    assert created_record["memory_id"] == saved_ids[0]
    assert created_record["content"] == new_memory.content
    assert created_record["category"] == new_memory.category

    mock_resolve.assert_called_once()


def test_duplicate_memories_within_same_batch():
    """Only the first memory should be saved when the second is a duplicate."""

    first_memory = Memory(
        content="Jamie is learning JavaScript.",
        category="Skills",
    )

    second_memory = Memory(
        content="Jamie is studying JavaScript programming.",
        category="Skills",
    )

    storage, conflict_resolver = create_test_storage()

    # First memory is NEW; second is classified as DUPLICATE.
    resolution_results = [
        ConflictResolution(
            action="NEW",
            new_memory=first_memory,
        ),
        ConflictResolution(action="DUPLICATE"),
    ]

    with patch.object(
        conflict_resolver,
        "resolve_conflicts",
        side_effect=resolution_results,
    ) as mock_resolve:

        saved_ids = storage.save_memories(
            memories=[first_memory, second_memory],
            user_id="test-jamie",
        )

    assert len(saved_ids) == 1

    storage.memories_table.create.assert_called_once()

    assert mock_resolve.call_count == 2
