from src.memory.embedding import EmbeddingEngine
from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider
from src.llm.provider_manager import ProviderManager
from src.memory.duplicate_checker import DuplicateChecker
from src.memory.conflict_resolver import ConflictResolver
from src.memory.storage import MemoryStorage

USER_ID = "7492e59d-8fe0-42a3-b548-10d2bbe4e76f"

QUESTIONS = [
    "What AI project am I building?",
    "What am I learning about semantic memory?",
    "What are my hobbies?",
    "How do I prefer explanations?",
    "What programming language am I learning?",
    "What is my favourite football club?",
]


def initialise_components():
    print("\nInitialising EmbeddingEngine...")
    embedding_engine = EmbeddingEngine()

    print("Initialising Gemini and Groq...")
    gemini_provider = GeminiProvider()
    groq_provider = GroqProvider()

    provider_manager = ProviderManager(primary=gemini_provider, fallback=groq_provider)

    duplicate_checker = DuplicateChecker(embedding_engine=embedding_engine)

    conflict_resolver = ConflictResolver(
        embedding_engine=embedding_engine,
        duplicate_checker=duplicate_checker,
        provider_manager=provider_manager,
    )

    print("Connecting to Airtable...")
    memory_storage = MemoryStorage(
        embedding_engine=embedding_engine, conflict_resolver=conflict_resolver
    )

    return embedding_engine, memory_storage


def inspect_question(question, embedding_engine, memories):
    print("\n" + "=" * 75)
    print(f"QUESTION: {question}")
    print("=" * 75)

    question_embedding = embedding_engine.generate_embedding(question.strip())

    if not memories:
        print("\nNo current memories found.")
        return

    scored_memories = []

    for memory in memories:
        similarity = embedding_engine.calculate_similarity(
            question_embedding, memory["embedding"]
        )

        scored_memories.append(
            {
                "memory_id": memory["memory_id"],
                "content": memory["content"],
                "category": memory["category"],
                "similarity": similarity,
            }
        )

    scored_memories.sort(key=lambda memory: memory["similarity"], reverse=True)

    for index, memory in enumerate(scored_memories, start=1):
        print(f"\nResult {index}")
        print(f"Memory ID: {memory['memory_id']}")
        print(f"Category: {memory['category']}")
        print(f"Memory: {memory['content']}")
        print(f"Similarity: {memory['similarity']:.4f}")

    print("\nAll memories inspected:", len(scored_memories))


def main():
    print("\n" + "=" * 75)
    print("SEMANTIC MEMORY - SIMILARITY SCORE DIAGNOSTIC")
    print("=" * 75)

    embedding_engine, memory_storage = initialise_components()

    print("\nRetrieving current memories...")
    memories = memory_storage.get_memories_by_user(USER_ID)

    print(f"Found {len(memories)} current memories.")

    if not memories:
        print("No memories available. Ending diagnostic.")
        return

    for question in QUESTIONS:
        inspect_question(question, embedding_engine, memories)

    print("\n" + "=" * 75)
    print("SIMILARITY DIAGNOSTIC COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
