from src.memory.embedding import EmbeddingEngine
from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider
from src.llm.provider_manager import ProviderManager
from src.memory.duplicate_checker import DuplicateChecker
from src.memory.conflict_resolver import ConflictResolver
from src.memory.storage import MemoryStorage

USER_ID = "7492e59d-8fe0-42a3-b548-10d2bbe4e76f"

TARGET_MEMORY = "Alex enjoys photography."

QUESTIONS = [
    "What are my hobbies?",
    "What interests have I told you about?",
    "Which creative activities do I enjoy?",
]


def initialise_components():
    print("\nInitialising EmbeddingEngine...")
    embedding_engine = EmbeddingEngine()

    print("Initialising LLM providers...")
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


def main():
    print("\n" + "=" * 70)
    print("QUESTION WORDING - SIMILARITY EXPERIMENT")
    print("=" * 70)

    embedding_engine, memory_storage = initialise_components()

    print("\nRetrieving current memories from Airtable...")
    memories = memory_storage.get_memories_by_user(USER_ID)

    target_memory = next(
        (memory for memory in memories if memory["content"] == TARGET_MEMORY), None
    )

    if target_memory is None:
        print(f"\nTarget memory not found: {TARGET_MEMORY}")
        return

    memory_embedding = target_memory["embedding"]

    print(f"\nStored memory: {target_memory['content']}")
    print("\nCalculating similarity scores...")

    results = []

    for index, question in enumerate(QUESTIONS, start=1):
        question_embedding = embedding_engine.generate_embedding(question.strip())

        similarity = embedding_engine.calculate_similarity(
            question_embedding, memory_embedding
        )

        results.append({"question": question, "similarity": similarity})

        print(f"\nQuestion {index}: {question}")
        print(f"Similarity score: {similarity:.4f}")

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    for result in results:
        print(f"{result['similarity']:.4f} | " f"{result['question']}")

    scores = [result["similarity"] for result in results]

    print("\nScore difference:")
    print(f"Highest: {max(scores):.4f}")
    print(f"Lowest:  {min(scores):.4f}")
    print(f"Range:   {max(scores) - min(scores):.4f}")

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
