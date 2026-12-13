from src.memory.embedding import EmbeddingEngine
from src.memory.duplicate_checker import DuplicateChecker
from src.memory.conflict_resolver import ConflictResolver
from src.memory.storage import MemoryStorage
from src.memory.retriever import MemoryRetriever
from src.llm.gemini import GeminiProvider
from src.llm.groq import GroqProvider
from src.llm.provider_manager import ProviderManager

gemini = GeminiProvider()
groq = GroqProvider()

provider_manager = ProviderManager(
    primary=gemini,
    fallback=groq,
)

embedding_engine = EmbeddingEngine()

duplicate_checker = DuplicateChecker(
    embedding_engine=embedding_engine,
)

conflict_resolver = ConflictResolver(
    embedding_engine=embedding_engine,
    duplicate_checker=duplicate_checker,
    provider_manager=provider_manager,
)

memory_storage = MemoryStorage(
    embedding_engine=embedding_engine,
    conflict_resolver=conflict_resolver,
)

memory_retriever = MemoryRetriever(
    embedding_engine=embedding_engine,
    memory_storage=memory_storage,
    similarity_threshold=0.40,
)

for user_id in ["test-user-001", "test-user-002"]:

    memories = memory_retriever.retrieve_relevant_memories(
        question="What programming language am I learning?",
        user_id=user_id,
    )

    print(f"\nUser: {user_id}")
    print(f"Retrieved memories: {len(memories)}")

    for memory in memories:
        print(f"- {memory['content']} (score: {memory['similarity']:.3f})")
