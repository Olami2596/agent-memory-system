from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider
from src.llm.provider_manager import ProviderManager

from src.memory.embedding import EmbeddingEngine
from src.memory.duplicate_checker import DuplicateChecker
from src.memory.conflict_resolver import ConflictResolver
from src.memory.storage import MemoryStorage
from src.memory.retriever import MemoryRetriever

# --------------------------------------------------
# Configuration
# --------------------------------------------------

USER_ID = "7492e59d-8fe0-42a3-b548-10d2bbe4e76f"

TOP_K = 5

THRESHOLDS = [0.40, 0.70, 0.90]


# Expected memory IDs based on Airtable inspection
EXPECTED_MEMORIES = {
    "M1": "f7891533-97c2-4bff-aa7f-5423822a319b",
    "M2": "a9c8e8d4-e1c3-4aa2-8eb4-e0e6cff93290",
    "M3": "308b27bb-95be-4fcd-bf5c-01a1bdbc61c3",
    "M4": "539e9f79-9f59-4446-8220-8bf6a419763a",
    "M5": "9124c767-115a-4576-930d-9fb0fdc3c843",
}


# --------------------------------------------------
# Evaluation questions
# --------------------------------------------------

QUESTIONS = [
    {
        "question": "What AI project am I building?",
        "expected": ["M1"],
    },
    {
        "question": "What am I learning about semantic memory?",
        "expected": ["M2"],
    },
    {
        "question": "What are my hobbies?",
        "expected": ["M3"],
    },
    {
        "question": "How do I prefer explanations?",
        "expected": ["M4"],
    },
    {
        "question": "What programming language am I learning?",
        "expected": ["M5"],
    },
    {
        "question": "What is my favourite football club?",
        "expected": [],
    },
]


# --------------------------------------------------
# Initialise components
# --------------------------------------------------


def initialise_components():

    print("\nInitialising embedding engine...")
    embedding_engine = EmbeddingEngine()

    print("Initialising Gemini and Groq...")
    gemini_provider = GeminiProvider()
    groq_provider = GroqProvider()

    print("Initialising ProviderManager...")
    provider_manager = ProviderManager(primary=gemini_provider, fallback=groq_provider)

    print("Initialising DuplicateChecker...")
    duplicate_checker = DuplicateChecker(embedding_engine=embedding_engine)

    print("Initialising ConflictResolver...")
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


# --------------------------------------------------
# Display experiment results
# --------------------------------------------------


def display_results(question, expected_labels, results, threshold):

    print("\n" + "-" * 70)
    print(f"THRESHOLD: {threshold:.2f}")
    print(f"QUESTION: {question}")
    print(f"RESULTS RETURNED: {len(results)}")

    expected_ids = {EXPECTED_MEMORIES[label] for label in expected_labels}

    returned_ids = {memory["memory_id"] for memory in results}

    if not results:
        print("\nNo memories retrieved.")

    for index, memory in enumerate(results, start=1):

        memory_id = memory["memory_id"]

        if memory_id in expected_ids:
            status = "EXPECTED"
        else:
            status = "NOT IN EXPECTED SET"

        print(f"\nResult {index}")
        print(f"Memory ID: {memory_id}")
        print(f"Category: {memory['category']}")
        print(f"Content: {memory['content']}")
        print(f"Similarity: {memory['similarity']:.4f}")
        print(f"Evaluation: {status}")

    # Evaluation summary
    retrieved_expected = returned_ids.intersection(expected_ids)
    missed_expected = expected_ids - returned_ids
    unexpected = returned_ids - expected_ids

    print("\nEvaluation summary:")
    print(f"Expected memories: {len(expected_ids)}")
    print(f"Expected memories retrieved: {len(retrieved_expected)}")
    print(f"Expected memories missed: {len(missed_expected)}")
    print(f"Other memories retrieved: {len(unexpected)}")

    if expected_ids:
        print(
            "Expected-memory recall: "
            f"{len(retrieved_expected) / len(expected_ids):.2%}"
        )
    else:
        print(
            "Negative test: "
            f"{len(results)} memories returned for an unsupported question."
        )


# --------------------------------------------------
# Run threshold experiment
# --------------------------------------------------


def main():

    print("\n" + "=" * 70)
    print("SEMANTIC MEMORY RETRIEVAL - THRESHOLD EXPERIMENT")
    print("=" * 70)

    # 1. Initialise shared dependencies
    embedding_engine, memory_storage = initialise_components()

    # 2. Initialise retrievers using different thresholds
    retrievers = {
        threshold: MemoryRetriever(
            embedding_engine=embedding_engine,
            memory_storage=memory_storage,
            similarity_threshold=threshold,
        )
        for threshold in THRESHOLDS
    }

    print("\nRetrievers initialised:")
    for threshold in retrievers:
        print(f"- Similarity threshold: {threshold:.2f}")

    print(f"\nUser ID: {USER_ID}")
    print(f"Maximum results per question: {TOP_K}")

    # 3. Run every question against every threshold
    for item in QUESTIONS:

        question = item["question"]
        expected_labels = item["expected"]

        print("\n\n" + "=" * 70)
        print(f"QUESTION: {question}")
        print(f"EXPECTED MEMORIES: {expected_labels or 'NONE (Negative test)'}")
        print("=" * 70)

        for threshold, retriever in retrievers.items():

            results = retriever.retrieve_relevant_memories(
                question=question, user_id=USER_ID, top_k=TOP_K
            )

            display_results(
                question=question,
                expected_labels=expected_labels,
                results=results,
                threshold=threshold,
            )

    print("\n\n" + "=" * 70)
    print("THRESHOLD EXPERIMENT COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
