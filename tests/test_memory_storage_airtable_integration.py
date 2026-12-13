import pytest
from uuid import uuid4

from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider
from src.llm.provider_manager import ProviderManager

from src.memory.embedding import EmbeddingEngine
from src.memory.duplicate_checker import DuplicateChecker
from src.memory.conflict_resolver import ConflictResolver
from src.memory.storage import MemoryStorage
from src.memory.schemas import Memory


@pytest.mark.integration
def test_airtable_memory_conflict_workflow():

    # Generate a unique ID for this temporary test user
    test_user_id = str(uuid4())

    # Initialise storage as None so cleanup can check whether
    # initialisation completed successfully.
    storage = None

    try:
        # 1. Initialise the real components
        embedding_engine = EmbeddingEngine()

        duplicate_checker = DuplicateChecker(embedding_engine=embedding_engine)

        gemini_provider = GeminiProvider()
        groq_provider = GroqProvider()

        provider_manager = ProviderManager(
            primary=gemini_provider, fallback=groq_provider
        )

        conflict_resolver = ConflictResolver(
            embedding_engine=embedding_engine,
            duplicate_checker=duplicate_checker,
            provider_manager=provider_manager,
        )

        storage = MemoryStorage(
            embedding_engine=embedding_engine, conflict_resolver=conflict_resolver
        )

        # Airtable formula to retrieve only this test user's records
        formula = f"{{user_id}}='{test_user_id}'"

        # 2. NEW: Save the first memory
        python_memory = Memory(
            content="Test user is learning Python.", category="Skills"
        )

        storage.save_memories(memories=[python_memory], user_id=test_user_id)

        records_after_new = storage.memories_table.all(formula=formula)

        assert len(records_after_new) == 1

        assert records_after_new[0]["fields"]["status"] == "Current"

        print("\nNEW operation: Python memory created.")

        # 3. DUPLICATE: Submit the exact same memory again
        storage.save_memories(memories=[python_memory], user_id=test_user_id)

        records_after_duplicate = storage.memories_table.all(formula=formula)

        assert len(records_after_duplicate) == 1

        print("DUPLICATE operation: Existing memory preserved.")

        # 4. UPDATE: Replace Python with JavaScript
        javascript_memory = Memory(
            content=(
                "Test user has stopped learning Python "
                "and is now learning JavaScript."
            ),
            category="Skills",
        )

        storage.save_memories(memories=[javascript_memory], user_id=test_user_id)

        # 5. Retrieve all records directly from Airtable
        final_records = storage.memories_table.all(formula=formula)

        assert len(final_records) == 2

        # Identify the old and new records
        python_record = next(
            (
                record
                for record in final_records
                if record["fields"]["content"] == "Test user is learning Python."
            ),
            None,
        )

        javascript_record = next(
            (
                record
                for record in final_records
                if record["fields"]["content"] == javascript_memory.content
            ),
            None,
        )

        assert python_record is not None
        assert javascript_record is not None

        # 6. Verify the old Python memory was superseded
        assert python_record["fields"]["status"] == "Superseded"

        # 7. Verify the new JavaScript memory is current
        assert javascript_record["fields"]["status"] == "Current"

        # 8. Verify the superseded_by relationship
        assert (
            python_record["fields"]["superseded_by"]
            == javascript_record["fields"]["memory_id"]
        )

        # 9. Verify MemoryStorage returns only current memories
        current_memories = storage.get_memories_by_user(test_user_id)

        assert len(current_memories) == 1

        assert current_memories[0]["content"] == javascript_memory.content

        print("UPDATE operation: Python memory superseded.")
        print("UPDATE operation: JavaScript memory is current.")
        print("All Airtable conflict workflow assertions passed.")

    finally:
        # 10. Clean up: delete only records belonging to this test user
        if storage is not None:
            test_records = storage.memories_table.all(
                formula=f"{{user_id}}='{test_user_id}'"
            )

            for record in test_records:
                storage.memories_table.delete(record["id"])

            print(
                f"\nCleanup complete: deleted {len(test_records)} "
                "temporary Airtable record(s)."
            )
