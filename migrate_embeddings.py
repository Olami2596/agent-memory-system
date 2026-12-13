"""Regenerate and migrate stored memory embeddings for one user.

Run from the project root with the virtual environment activated:
    python migrate_embeddings.py
"""

from main import initialise_agent
from src.memory.validators import validate_user_id


def main() -> None:
    print("=" * 60)
    print("          MEMORY EMBEDDING MIGRATION")
    print("=" * 60)

    try:
        user_id = validate_user_id(input("\nEnter the user ID to migrate: "))
    except (TypeError, ValueError) as error:
        print(f"Invalid user ID: {error}")
        return

    try:
        agent = initialise_agent()
        storage = agent.memory_storage

        print(f"\nChecking current memories for user: {user_id}")
        updated_count = storage.backfill_missing_embeddings(user_id)

    except Exception as error:
        print(f"\nMigration failed: {type(error).__name__}: {error}")
        return

    print("\nMigration completed.")
    print(f"Embeddings regenerated or migrated: {updated_count}")
    print(
        "\nRecords already using the configured embedding model and "
        "containing valid embeddings were left unchanged."
    )


if __name__ == "__main__":
    main()
