from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider
from src.llm.provider_manager import ProviderManager

from src.memory.embedding import EmbeddingEngine
from src.memory.duplicate_checker import DuplicateChecker
from src.memory.conflict_resolver import ConflictResolver
from src.memory.storage import MemoryStorage

def main():

    print("\n=== MEMORY RETRIEVAL INSPECTION ===")

    # 1. Get the existing user ID
    user_id = input("\nEnter the existing user ID: ").strip()

    if not user_id:
        print("Error: User ID cannot be empty.")
        return

    # 2. Initialise the embedding engine
    print("\nInitialising EmbeddingEngine...")
    embedding_engine = EmbeddingEngine()

    # 3. Initialise the LLM providers
    print("Initialising Gemini and Groq providers...")
    gemini_provider = GeminiProvider()
    groq_provider = GroqProvider()

    # 4. Initialise ProviderManager
    provider_manager = ProviderManager(primary=gemini_provider, fallback=groq_provider)

    # 5. Initialise DuplicateChecker
    duplicate_checker = DuplicateChecker(embedding_engine=embedding_engine)

    # 6. Initialise ConflictResolver
    conflict_resolver = ConflictResolver(
        embedding_engine=embedding_engine,
        duplicate_checker=duplicate_checker,
        provider_manager=provider_manager,
    )

    # 7. Initialise MemoryStorage
    print("Connecting to Airtable...")
    memory_storage = MemoryStorage(
        embedding_engine=embedding_engine, conflict_resolver=conflict_resolver
    )

    # 8. Retrieve the user's current memories
    print("\nRetrieving current memories...")
    memories = memory_storage.get_memories_by_user(user_id)

    # 9. Display the results
    print("\n" + "=" * 60)
    print(f"USER ID: {user_id}")
    print(f"TOTAL CURRENT MEMORIES: {len(memories)}")
    print("=" * 60)

    if not memories:
        print("\nNo current memories found for this user.")
        return

    for index, memory in enumerate(memories, start=1):

        print(f"\nMemory {index}")
        print(f"Memory ID: {memory['memory_id']}")
        print(f"Category: {memory['category']}")
        print(f"Content: {memory['content']}")

    print("\n" + "=" * 60)
    print("MEMORY INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
