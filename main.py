import logging

from src.agent import MemoryAgent
from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider
from src.llm.provider_manager import ProviderManager
from src.memory.embedding import EmbeddingEngine
from src.memory.duplicate_checker import DuplicateChecker
from src.memory.conflict_resolver import ConflictResolver
from src.memory.storage import MemoryStorage
from src.memory.retriever import MemoryRetriever
from src.memory.extractor import MemoryExtractor
from src.memory.prompt_builder import PromptBuilder
from src.memory.validators import validate_user_id

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


def initialise_agent() -> MemoryAgent:
    print("\nInitialising AI providers...")

    gemini_provider = GeminiProvider()
    groq_provider = GroqProvider()

    provider_manager = ProviderManager(
        primary=gemini_provider,
        fallback=groq_provider,
    )

    print("Initialising embedding engine...")
    embedding_engine = EmbeddingEngine()

    print("Initialising duplicate checker...")
    duplicate_checker = DuplicateChecker(embedding_engine=embedding_engine)

    print("Initialising conflict resolver...")
    conflict_resolver = ConflictResolver(
        embedding_engine=embedding_engine,
        duplicate_checker=duplicate_checker,
        provider_manager=provider_manager,
    )

    print("Connecting to memory storage...")
    memory_storage = MemoryStorage(
        embedding_engine=embedding_engine,
        conflict_resolver=conflict_resolver,
    )

    print("Initialising memory retriever...")
    memory_retriever = MemoryRetriever(
        embedding_engine=embedding_engine,
        memory_storage=memory_storage,
        similarity_threshold=0.40,
    )

    print("Initialising memory extractor...")
    memory_extractor = MemoryExtractor(provider_manager=provider_manager)

    print("Initialising prompt builder...")
    prompt_builder = PromptBuilder(max_memories=5)

    print("Initialising memory agent...")
    agent = MemoryAgent(
        provider_manager=provider_manager,
        memory_extractor=memory_extractor,
        memory_storage=memory_storage,
        memory_retriever=memory_retriever,
        prompt_builder=prompt_builder,
    )

    return agent


def format_metric(value: int | float | None, unit: str = "") -> str:
    """Format a metric, displaying N/A when the value is unavailable."""

    if value is None:
        return "N/A"

    if isinstance(value, float):
        return f"{value:.2f}{unit}"

    return f"{value}{unit}"


def print_performance_summary(agent: MemoryAgent) -> None:
    """Display performance and LLM provider metrics for the last request."""

    agent_metrics = agent.last_metrics

    # Use the snapshot captured immediately after assistant response generation.
    # Do not read ProviderManager.last_metrics here because extraction or
    # conflict resolution may have overwritten it.
    provider_metrics = agent_metrics.get("provider_metrics") or {}

    print("\n" + "-" * 60)
    print("PERFORMANCE SUMMARY")
    print("-" * 60)

    print("\n[Memory Agent]")
    print(
        f"Retrieval latency:       "
        f"{format_metric(agent_metrics.get('retrieval_latency_ms'), ' ms')}"
    )
    print(
        f"Generation latency:      "
        f"{format_metric(agent_metrics.get('generation_latency_ms'), ' ms')}"
    )
    print(
        f"Extraction latency:      "
        f"{format_metric(agent_metrics.get('extraction_latency_ms'), ' ms')}"
    )
    print(
        f"Total processing time:   "
        f"{format_metric(agent_metrics.get('total_processing_ms'), ' ms')}"
    )

    print("\n[LLM Provider]")
    print(f"Provider used:           {provider_metrics.get('provider_used') or 'N/A'}")
    print(f"Model:                   {provider_metrics.get('model') or 'N/A'}")
    print(f"Fallback used:           {provider_metrics.get('fallback_used', False)}")

    print(
        f"Primary latency:         "
        f"{format_metric(provider_metrics.get('primary_latency_ms'), ' ms')}"
    )
    print(
        f"Fallback latency:        "
        f"{format_metric(provider_metrics.get('fallback_latency_ms'), ' ms')}"
    )
    print(
        f"Provider total latency:  "
        f"{format_metric(provider_metrics.get('total_latency_ms'), ' ms')}"
    )

    print("\n[Token Usage]")
    print(
        f"Input tokens:             {format_metric(provider_metrics.get('input_tokens'))}"
    )
    print(
        f"Output tokens:            {format_metric(provider_metrics.get('output_tokens'))}"
    )
    print(
        f"Total tokens:             {format_metric(provider_metrics.get('total_tokens'))}"
    )

    print("-" * 60)


def main() -> None:
    print("=" * 60)
    print("           AI MEMORY AGENT")
    print("=" * 60)

    try:
        user_id = validate_user_id(input("\nEnter your user ID: "))
    except (TypeError, ValueError) as error:
        print(f"\nInvalid user ID: {error}")
        return

    try:
        agent = initialise_agent()
    except Exception as error:
        print(f"\nFailed to initialise the application: {error}")
        return

    # Each running session maintains its own conversation history.
    conversation_history = []

    print("\nAgent is ready!")
    print("Type 'exit' to end the conversation.")
    print("-" * 60)

    while True:
        try:
            user_message = input("\nYou: ").strip()

            if user_message.lower() == "exit":
                print("\nGoodbye!")
                break

            if not user_message:
                print("Please enter a message.")
                continue

            response = agent.process_message(
                user_message=user_message,
                user_id=user_id,
                conversation_history=conversation_history,
            )

            print(f"\nAssistant: {response}")

            # Display metrics only after a successful response.
            print_performance_summary(agent)

        except KeyboardInterrupt:
            print("\n\nConversation interrupted. Goodbye!")
            break

        except Exception as error:
            print(f"\nUnable to process your message: {error}")


if __name__ == "__main__":
    main()
