import numpy as np

from src.memory.embedding import EmbeddingEngine
from src.memory.storage import MemoryStorage
from src.memory.duplicate_checker import DuplicateChecker
from src.memory.conflict_resolver import ConflictResolver
from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider
from src.llm.provider_manager import ProviderManager

USER_ID = "7492e59d-8fe0-42a3-b548-10d2bbe4e76f"

THRESHOLDS = [0.15, 0.25, 0.40, 0.50, 0.70]

MEMORY_IDS = {
    "AI_PROJECT": "f7891533-97c2-4bff-aa7f-5423822a319b",
    "SEMANTIC": "a9c8e8d4-e1c3-4aa2-8eb4-e0e6cff93290",
    "PHOTOGRAPHY": "308b27bb-95be-4fcd-bf5c-01a1bdbc61c3",
    "PREFERENCE": "539e9f79-9f59-4446-8220-8bf6a419763a",
    "PYTHON": "9124c767-115a-4576-930b-9fb0fdc3c843",
}

# Each positive group has one expected memory.
# The first question is the baseline; all three are used for expansion.

POSITIVE_QUERIES = [
    {
        "name": "AI project",
        "expected": "AI_PROJECT",
        "variants": [
            "What AI project am I building?",
            "What software project am I working on?",
            "What AI system am I developing?",
        ],
    },
    {
        "name": "Semantic memory",
        "expected": "SEMANTIC",
        "variants": [
            "What am I learning about semantic memory?",
            "What am I studying about long-term memory systems?",
            "What am I learning about systems that store and retrieve information?",
        ],
    },
    {
        "name": "Hobbies",
        "expected": "PHOTOGRAPHY",
        "variants": [
            "What are my hobbies?",
            "What interests have I told you about?",
            "Which creative activities do I enjoy?",
        ],
    },
    {
        "name": "Explanation preference",
        "expected": "PREFERENCE",
        "variants": [
            "How do I prefer explanations?",
            "How should explanations be presented to me?",
            "Do I prefer detailed or step-by-step guidance?",
        ],
    },
    {
        "name": "Programming language",
        "expected": "PYTHON",
        "variants": [
            "What programming language am I learning?",
            "Which coding language am I currently studying?",
            "What language am I learning to program in?",
        ],
    },
]

NEGATIVE_QUERIES = [
    "What is my favourite football club?",
    "Where did I go to university?",
    "Do I own a dog?",
]


def initialise_components():
    embedding_engine = EmbeddingEngine()

    gemini = GeminiProvider()
    groq = GroqProvider()

    provider_manager = ProviderManager(
        primary=gemini,
        fallback=groq,
    )

    duplicate_checker = DuplicateChecker(embedding_engine)

    conflict_resolver = ConflictResolver(
        embedding_engine=embedding_engine,
        duplicate_checker=duplicate_checker,
        provider_manager=provider_manager,
    )

    storage = MemoryStorage(
        embedding_engine=embedding_engine,
        conflict_resolver=conflict_resolver,
    )

    return embedding_engine, storage


def calculate_scores(embedding_engine, memories, queries):
    """Return the maximum similarity per memory across supplied queries."""

    scores = {}

    for query in queries:
        query_embedding = embedding_engine.generate_embedding(query)

        for memory in memories:
            similarity = embedding_engine.calculate_similarity(
                query_embedding,
                memory["embedding"],
            )

            memory_id = memory["memory_id"]

            scores[memory_id] = max(
                scores.get(memory_id, -1.0),
                similarity,
            )

    return scores


def evaluate_strategy(
    name,
    embedding_engine,
    memories,
    threshold,
    expansion,
):
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    first_rank_hits = 0
    positive_groups = len(POSITIVE_QUERIES)

    print(f"\n{'=' * 75}")
    print(f"STRATEGY: {name} | THRESHOLD: {threshold:.2f}")
    print("=" * 75)

    groups = []

    for item in POSITIVE_QUERIES:
        groups.append(
            {
                "name": item["name"],
                "expected": MEMORY_IDS[item["expected"]],
                "queries": item["variants"] if expansion else item["variants"][:1],
            }
        )

    for index, query in enumerate(NEGATIVE_QUERIES, start=1):
        groups.append(
            {
                "name": f"Negative query {index}",
                "expected": None,
                "queries": [query],
            }
        )

    for group in groups:
        scores = calculate_scores(
            embedding_engine,
            memories,
            group["queries"],
        )

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        returned = [memory_id for memory_id, score in ranked if score >= threshold]

        expected = group["expected"]

        if expected is not None:
            if expected in returned:
                true_positives += 1

                rank = next(
                    i
                    for i, (memory_id, score) in enumerate(ranked, start=1)
                    if memory_id == expected
                )

                if rank == 1:
                    first_rank_hits += 1
            else:
                false_negatives += 1

            false_positives += sum(memory_id != expected for memory_id in returned)

        else:
            false_positives += len(returned)

        print(f"\n{group['name']}")
        print(f"Queries: {len(group['queries'])}")
        print(f"Expected: {expected or 'NONE'}")

        for memory_id, score in ranked:
            status = "RETRIEVED" if score >= threshold else "REJECTED"
            print(f"  {score:.4f} | {status} | {memory_id}")

    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives

    precision = true_positives / precision_denominator if precision_denominator else 0.0

    recall = true_positives / recall_denominator if recall_denominator else 0.0

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    print("\nSTRATEGY SUMMARY")
    print(f"True positives: {true_positives}")
    print(f"False positives: {false_positives}")
    print(f"False negatives: {false_negatives}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall: {recall:.2%}")
    print(f"F1 score: {f1:.2%}")
    print(f"Correct memory ranked first: " f"{first_rank_hits}/{positive_groups}")

    return {
        "strategy": name,
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "first_rank_hits": first_rank_hits,
    }


def main():
    print("\nCOMPLETE SEMANTIC RETRIEVAL EXPERIMENT")

    embedding_engine, storage = initialise_components()

    print("\nRetrieving current memories...")
    memories = storage.get_memories_by_user(USER_ID)

    if not memories:
        print("No memories found. Stopping.")
        return

    print(f"Loaded {len(memories)} memories.")

    all_results = []

    for threshold in THRESHOLDS:
        all_results.append(
            evaluate_strategy(
                "BASELINE",
                embedding_engine,
                memories,
                threshold,
                expansion=False,
            )
        )

        all_results.append(
            evaluate_strategy(
                "QUERY EXPANSION",
                embedding_engine,
                memories,
                threshold,
                expansion=True,
            )
        )

    print("\n\n" + "=" * 75)
    print("FINAL COMPARISON")
    print("=" * 75)

    print(
        f"{'Strategy':<18} {'Threshold':<12} "
        f"{'Precision':<12} {'Recall':<12} "
        f"{'F1':<12} {'Top-1':<8}"
    )

    for result in all_results:
        print(
            f"{result['strategy']:<18} "
            f"{result['threshold']:<12.2f} "
            f"{result['precision']:<12.2%} "
            f"{result['recall']:<12.2%} "
            f"{result['f1']:<12.2%} "
            f"{result['first_rank_hits']}/5"
        )

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
