import json
from unittest.mock import MagicMock, patch

from src.memory import storage
from src.memory.embedding import EmbeddingEngine
from src.memory.storage import MemoryStorage
from src.memory.duplicate_checker import DuplicateChecker
from src.memory.conflict_resolver import ConflictResolver
from src.memory.schemas import Memory, ConflictResolution
from tests.test_duplicate_checker import embedding_engine


def test_save_memory_persists_valid_embedding():
    # 1. Initialise dependencies
    embedding_engine = MagicMock(spec=EmbeddingEngine)
    embedding_engine.embedding_dimension = 384
    embedding_engine.model_name = "all-MiniLM-L6-v2"


    # Generate a valid 384-dimensional embedding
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

    # 2. Create a new memory
    new_memory = Memory(
        content="Alex is learning about semantic memory systems.",
        category="Projects",
    )

    # 3. Initialise MemoryStorage without connecting to real Airtable
    storage = MemoryStorage.__new__(MemoryStorage)

    storage.embedding_engine = embedding_engine
    storage.embedding_dimension = 384
    storage.embedding_model = "all-MiniLM-L6-v2"

    storage.conflict_resolver = conflict_resolver
    storage.memories_table = MagicMock()

    # Return no existing memories
    storage.get_memories_by_user = MagicMock(return_value=[])

    # 4. Mock conflict resolution to classify the memory as NEW
    with patch.object(
        conflict_resolver,
        "resolve_conflicts",
        return_value=ConflictResolution(
            action="NEW",
            new_memory=new_memory,
        ),
    ) as mock_resolve_conflicts:

        # 5. Save the memory
        saved_memory_ids = storage.save_memories(
            memories=[new_memory],
            user_id="test-user-101",
        )

        # 6. Verify that a memory ID was returned
        assert len(saved_memory_ids) == 1

        saved_memory_id = saved_memory_ids[0]

        # 7. Verify that Airtable's create method was called
        storage.memories_table.create.assert_called_once()

        created_record = storage.memories_table.create.call_args.args[0]

        # 8. Verify the saved record
        assert created_record["memory_id"] == saved_memory_id
        assert created_record["user_id"] == "test-user-101"
        assert created_record["content"] == new_memory.content
        assert created_record["category"] == new_memory.category

        # 9. Verify the persisted embedding
        embedding = json.loads(created_record["embedding"])

        assert isinstance(embedding, list)
        assert len(embedding) == 384
        assert all(isinstance(value, float) for value in embedding)

        # 10. Verify conflict resolution was called correctly
        mock_resolve_conflicts.assert_called_once_with(
            new_memory=new_memory,
            existing_memories=[],
        )

    print("\nSUCCESS: Memory persistence and embedding validation verified.")
