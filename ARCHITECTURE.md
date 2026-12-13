# System Architecture — AI Agent with Persistent Memory

This diagram represents the current implementation of the project. It is written in Mermaid so GitHub can render it directly.

## 1. Runtime architecture

```mermaid
flowchart TB
    USER([User]) --> CLI["CLI<br/>main.py"]
    CLI --> AGENT["MemoryAgent<br/>src/agent.py"]

    subgraph MEMORY_READ["Memory retrieval path"]
        RETRIEVER["MemoryRetriever<br/>retriever.py"]
        EMBED["EmbeddingEngine<br/>embedding.py"]
        STORAGE["MemoryStorage<br/>storage.py"]
        AIRTABLE[(Airtable<br/>Memories table)]

        RETRIEVER --> EMBED
        RETRIEVER --> STORAGE
        STORAGE <--> AIRTABLE
    end

    subgraph PROMPT_AND_GENERATION["Prompt construction and response generation"]
        BUILDER["PromptBuilder<br/>prompt_builder.py"]
        PROVIDERS["ProviderManager<br/>provider_manager.py"]
        GEMINI["GeminiProvider<br/>primary"]
        GROQ["GroqProvider<br/>fallback"]
        BUILDER --> PROVIDERS
        PROVIDERS --> GEMINI
        GEMINI -. "temporary failure only" .-> GROQ
    end

    subgraph MEMORY_WRITE["Memory extraction and write path"]
        EXTRACTOR["MemoryExtractor<br/>extractor.py"]
        SCHEMAS["Pydantic schemas<br/>schemas.py"]
        RESOLVER["ConflictResolver<br/>conflict_resolver.py"]
        DUPLICATES["DuplicateChecker<br/>duplicate_checker.py"]
        WRITE_EMBED["EmbeddingEngine<br/>embedding.py"]
        EXTRACTOR --> SCHEMAS
        SCHEMAS --> RESOLVER
        RESOLVER --> DUPLICATES
        DUPLICATES --> WRITE_EMBED
        RESOLVER --> STORAGE
    end

    AGENT --> RETRIEVER
    RETRIEVER -->|"relevant current memories"| BUILDER
    AGENT --> BUILDER
    PROVIDERS -->|"assistant response"| AGENT
    AGENT -->|"latest conversation messages"| EXTRACTOR
    EXTRACTOR -->|"structured facts"| AGENT
    AGENT -->|"validated facts to resolve/store"| RESOLVER
    STORAGE -->|"persist new/current or supersede old"| AIRTABLE

    HISTORY[("Short-term conversation history<br/>in-memory list in CLI")] <--> AGENT
    CLI --> HISTORY
```

## 2. Per-message sequence

```mermaid
sequenceDiagram
    actor User
    participant CLI as CLI / main.py
    participant Agent as MemoryAgent
    participant Retriever as MemoryRetriever
    participant Airtable as Airtable
    participant Prompt as PromptBuilder
    participant Providers as ProviderManager
    participant Gemini as GeminiProvider
    participant Groq as GroqProvider
    participant Extractor as MemoryExtractor
    participant Resolver as ConflictResolver
    participant Storage as MemoryStorage

    User->>CLI: Enter user ID and message
    CLI->>Agent: process_message(user_id, message, history)
    Agent->>Retriever: Retrieve relevant memories
    Retriever->>Airtable: Fetch current memories for user
    Airtable-->>Retriever: User-scoped memory records
    Note over Retriever: Embed query, validate vectors,<br/>calculate cosine similarity,<br/>filter and rank top results
    Retriever-->>Agent: Relevant memories
    Agent->>Prompt: Build messages(history, memories, current message)
    Prompt-->>Agent: System prompt + memories + history + current message
    Agent->>Providers: Generate response
    Providers->>Gemini: Primary generation request
    alt Gemini temporary failure
        Gemini-->>Providers: Temporary provider error
        Providers->>Groq: Fallback generation request
        Groq-->>Providers: Generated response
    else Gemini succeeds
        Gemini-->>Providers: Generated response
    end
    Providers-->>Agent: Response and provider metrics
    Agent-->>CLI: Assistant response
    CLI-->>User: Display response
    Note over Agent: Append user and assistant messages<br/>to in-memory conversation history
    Agent->>Extractor: Extract durable facts from recent history
    Extractor->>Providers: Structured extraction request
    Providers-->>Extractor: Candidate facts
    Extractor-->>Agent: Validated MemoryExtraction
    Agent->>Resolver: Resolve each extracted fact
    Resolver->>Storage: Get existing current memories
    Storage->>Airtable: Fetch user's current records
    Airtable-->>Storage: Existing memory records
    Resolver->>Resolver: Similarity candidates + LLM classification
    alt New fact
        Resolver->>Storage: Save new memory
        Storage->>Airtable: Create Current record
    else Updated fact
        Resolver->>Storage: Create replacement and supersede old
        Storage->>Airtable: Create new Current record
        Storage->>Airtable: Mark old record Superseded
    else Duplicate fact
        Note over Resolver: No new memory record is created
    end
```

## 3. Memory lifecycle

```mermaid
flowchart TD
    A["Recent conversation history"] --> B["MemoryExtractor"]
    B --> C["Pydantic validation"]
    C --> D{"Any valid durable facts?"}
    D -- No --> E["No memory write"]
    D -- Yes --> F["DuplicateChecker<br/>finds similar candidates"]
    F --> G["ConflictResolver"]
    G --> H{"Classification"}
    H -- "DUPLICATE" --> I["Keep existing memory"]
    H -- "NEW" --> J["Create Airtable record<br/>status = Current"]
    H -- "UPDATE" --> K["Create replacement record<br/>status = Current"]
    K --> L["Mark old record<br/>status = Superseded"]
    J --> M["Memory available for future retrieval"]
    L --> M
```

## 4. Important architecture notes

- **Provider fallback:** Groq is attempted only when Gemini raises the application's temporary-provider exception. The diagram does not imply fallback for authentication errors or arbitrary application bugs.
- **Long-term memory:** Airtable stores user-scoped memory records and their embedding metadata. Similarity ranking is performed in Python with NumPy, not by Airtable vector search.
- **Short-term memory:** conversation history is held in the running CLI session; it is not the same as the persistent Airtable memory store.
- **Memory updates:** replacing a memory requires two Airtable operations (create replacement, then mark the old record superseded); this is not an atomic transaction.
- **Security boundary:** user IDs are validated and used to scope records, but the current CLI does not authenticate the person entering an ID.
