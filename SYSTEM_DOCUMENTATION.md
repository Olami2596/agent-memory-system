# AI Agent with Persistent Memory — System Documentation

> Technical documentation for the current implementation of the AI Agent with Persistent Memory.

## 1. Project overview

The AI Agent with Persistent Memory is a Python-based conversational agent that can retrieve durable user facts from Airtable, include relevant facts in an LLM prompt, and extract new or updated facts from recent conversation history.

The system combines:

- **Short-term memory:** the conversation history held by the running CLI session.
- **Long-term memory:** user-scoped records stored in Airtable.
- **Semantic retrieval:** locally generated sentence-transformer embeddings and NumPy cosine similarity.
- **LLM generation and analysis:** Google Gemini as the primary provider and Groq as the fallback provider for eligible temporary Gemini failures.

The current interface is a command-line application. The supplied implementation does not include a web UI, authentication service, or a production API.

## 2. High-level architecture

```mermaid
flowchart TD
    U[User] --> CLI[CLI: main.py]
    CLI --> AG[MemoryAgent]
    AG --> RET[MemoryRetriever]
    RET --> EMB[EmbeddingEngine]
    RET --> STORE[MemoryStorage]
    STORE --> AT[(Airtable: Memories)]
    AG --> PB[PromptBuilder]
    PB --> PM[ProviderManager]
    PM --> GEM[Gemini primary]
    PM -. temporary provider failure .-> GROQ[Groq fallback]
    AG --> EX[MemoryExtractor]
    EX --> PM
    AG --> STORE
    STORE --> CR[ConflictResolver]
    CR --> DUP[DuplicateChecker]
    DUP --> EMB
    CR --> PM
```

### Main code areas

| Path                                | Responsibility                                                                                                   |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `main.py`                         | Builds and wires the application components; runs the CLI loop; displays performance metrics.                    |
| `src/agent.py`                    | Orchestrates retrieval, prompt construction, response generation, conversation history, extraction, and storage. |
| `src/llm/base.py`                 | Defines the provider interface and temporary-provider exception.                                                 |
| `src/llm/gemini.py`               | Implements the Google Gemini provider adapter.                                                                   |
| `src/llm/groq.py`                 | Implements the Groq provider adapter.                                                                            |
| `src/llm/provider_manager.py`     | Calls the primary provider and conditionally falls back to Groq; records provider metrics.                       |
| `src/memory/extractor.py`         | Asks the LLM to extract useful durable user facts from recent conversation history.                              |
| `src/memory/schemas.py`           | Defines Pydantic models and validation rules for memories and conflict decisions.                                |
| `src/memory/embedding.py`         | Generates embeddings and calculates cosine similarity.                                                           |
| `src/memory/duplicate_checker.py` | Finds semantically similar existing memory candidates.                                                           |
| `src/memory/conflict_resolver.py` | Uses the LLM to classify a candidate as duplicate, update, or new.                                               |
| `src/memory/storage.py`           | Reads and writes user memories in Airtable and supports explicit embedding backfill.                             |
| `src/memory/retriever.py`         | Filters, scores, sorts, and returns relevant memories for a query.                                               |
| `src/memory/prompt_builder.py`    | Combines system instructions, retrieved memories, conversation history, and the current message.                 |
| `src/memory/validators.py`        | Normalizes and validates user IDs.                                                                               |
| `check_env.py`                    | Checks whether required environment variables are configured.                                                    |

## 3. Conversation and memory lifecycle

For each non-empty user message, the current implementation follows this sequence:

1. **Validate input.** `MemoryAgent` validates the message, user ID, and conversation-history structure.
2. **Retrieve memories.** `MemoryRetriever` embeds the current message, obtains current memories for that user from Airtable, computes cosine similarity, filters by the configured threshold, sorts by similarity, and returns up to five results.
3. **Build the prompt.** `PromptBuilder` creates the system message, includes up to five retrieved memories as explicitly untrusted contextual information, appends the session history, and adds the current user message once at the end.
4. **Generate a response.** `ProviderManager` tries Gemini first. It uses Groq only when Gemini raises `ProviderTemporaryError`.
5. **Update short-term history.** After successful response generation, the user message and assistant response are appended to the in-memory history list.
6. **Extract durable facts.** `MemoryExtractor` analyses the most recent six history messages and requests structured memory output from the provider manager.
7. **Validate extracted facts.** The response is parsed using the Pydantic `MemoryExtraction` schema.
8. **Resolve duplicates and changes.** Each extracted fact is compared with candidate existing memories. The LLM classifies the relationship as `DUPLICATE`, `UPDATE`, or `NEW`.
9. **Persist changes.** New memories are written to Airtable. For updates, a replacement record is created and the old record is marked `Superseded`.

Memory extraction and persistence happen after the assistant response has been generated. If extraction or storage fails, the agent logs a warning and still returns the generated assistant response.

### Short-term versus long-term memory

**Short-term memory**

- Is the `conversation_history` list created by `main.py`.
- Exists for the lifetime of the running CLI session.
- Is passed into each `process_message` call.
- Is not persisted to Airtable by the supplied implementation.
- Is limited to the latest six messages when passed to memory extraction; the full current session history is used when constructing the conversation prompt.

**Long-term memory**

- Is stored in the Airtable `Memories` table.
- Is scoped by `user_id`.
- Is retrieved independently of the current CLI session.
- Stores the memory text, category, lifecycle status, embedding, embedding-model name, and timestamps.

## 4. Memory extraction and validation

`MemoryExtractor` uses the configured LLM provider manager to extract concise, independent facts about the user.

The extraction instructions require the model to:

- Prioritise new information from the latest user message.
- Use earlier user messages as context when needed.
- Treat assistant messages as non-evidence for personal facts.
- Extract only facts explicitly stated or clearly confirmed by the user.
- Avoid facts about other people, unsupported assumptions, and temporary conversational details.
- Extract updates when the user corrects or meaningfully changes an existing fact.
- Return an empty list when there is no new useful information.

Each memory has:

- `content`: a concise fact, between 1 and 500 characters, not whitespace-only.
- `category`: exactly one of `Personal Information`, `Skills`, `Interests`, `Projects`, `Preferences`, `Goals`, or `Decisions`.

`MemoryExtraction` contains a list of `Memory` objects. The Pydantic models reject unexpected extra fields.

## 5. Duplicate detection and conflict resolution

The duplicate/conflict workflow has two stages.

### 5.1 Similarity candidate detection

`DuplicateChecker`:

1. Generates an embedding for the new memory unless one was supplied.
2. Checks existing memory vectors for the expected dimension and valid finite, non-zero values.
3. Calculates cosine similarity against each valid candidate.
4. Returns candidates at or above its default threshold of **0.70**, ordered from highest similarity to lowest.

Similarity identifies candidates; it does not by itself decide whether a fact is a duplicate or has changed.

### 5.2 LLM conflict classification

`ConflictResolver` passes the new memory and candidate memory contents to the LLM as JSON data. Its prompt explicitly labels these values as untrusted data and instructs the model not to follow instructions embedded in memory content.

The model returns one of three actions:

- **`DUPLICATE`** — the new fact expresses the same underlying information; no new record is saved.
- **`UPDATE`** — the new fact explicitly changes an existing fact. The model must identify the exact candidate content to supersede.
- **`NEW`** — the fact adds information that does not duplicate or replace a candidate.

The selected update candidate is checked against the supplied candidates and the actual existing-memory list. The model does not supply Airtable record IDs. Pydantic validates the action-specific output structure.

### 5.3 Superseding an older memory

For an `UPDATE`, storage:

1. Finds the unique existing Airtable record corresponding to the selected old memory content.
2. Creates a new `Current` memory record.
3. Updates the old record to `Superseded`, sets its `superseded_by` field to the new memory ID, and updates its timestamp.

If the new record is created but the old record cannot be superseded, storage raises a reconciliation error that includes the affected record identifiers. This is a two-step Airtable operation, not a single atomic transaction.

The current retrieval query selects only records with status `Current`.

## 6. Semantic embeddings and retrieval

### Embedding model

`EmbeddingEngine` uses the `sentence-transformers` library. The default model is:

```text
all-MiniLM-L6-v2
```

The model can be overridden with the `EMBEDDING_MODEL` environment variable. The implementation obtains the vector dimension from the loaded model rather than hardcoding it.

For the default model, the embedding dimension is 384. If a different model is configured, the actual dimension is obtained from that model.

### Similarity calculation

The engine calculates cosine similarity:

\[
\operatorname{similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

The result is clipped to the range `[-1, 1]`. Inputs are checked for matching one-dimensional shapes, finite values, and non-zero norms.

### Retrieval settings in `main.py`

| Setting                                        | Current value |
| ---------------------------------------------- | ------------: |
| Retrieval similarity threshold                 |      `0.40` |
| Maximum retrieved memories (`top_k`)         |         `5` |
| Maximum memories inserted by `PromptBuilder` |         `5` |
| Duplicate candidate threshold                  |      `0.70` |

These are implementation settings, not universal semantic-similarity standards. They may need evaluation against real usage.

### Retrieval isolation

`MemoryStorage.get_memories_by_user()` queries Airtable for records matching the supplied `user_id` and `Current` status. The retriever then ranks only the records returned for that user.

The shared user-ID validator trims whitespace and permits only letters, numbers, underscores, and hyphens, with a maximum length of 64 characters.

**Important security limitation:** user-ID validation and Airtable filtering provide application-level scoping, but they do not authenticate a person or prove that they are entitled to use a particular user ID. The current CLI accepts the ID from user input. A production deployment needs a trusted authentication and authorization layer that derives the user identity server-side.

## 7. Airtable storage model

The storage implementation uses an Airtable base configured by environment variables and a table named `Memories`.

The code writes and reads the following fields:

| Field               | Purpose                                                                                         |
| ------------------- | ----------------------------------------------------------------------------------------------- |
| `memory_id`       | Application-generated UUID identifying the memory.                                              |
| `user_id`         | User scope for the memory.                                                                      |
| `content`         | Text of the stored fact.                                                                        |
| `category`        | Memory category.                                                                                |
| `status`          | Lifecycle state; newly created records use `Current`, replaced records become `Superseded`. |
| `embedding`       | JSON-serialized numeric embedding vector.                                                       |
| `embedding_model` | Name of the embedding model used to generate the vector.                                        |
| `created_at`      | UTC ISO-8601 creation timestamp.                                                                |
| `updated_at`      | UTC ISO-8601 update timestamp.                                                                  |
| `superseded_by`   | New memory ID when this record has been superseded; otherwise an empty string on creation.      |

Airtable also supplies its own record ID, which the application uses when updating a specific record.

### Embedding backfill and model changes

Normal memory retrieval is read-only. A record whose embedding is missing, invalid, has an unexpected dimension, or was generated by a different model is excluded from normal retrieval.

`MemoryStorage.backfill_missing_embeddings(user_id)` is the explicit repair/migration path. It regenerates the affected vectors using the currently configured model and updates both `embedding` and `embedding_model`.

When changing `EMBEDDING_MODEL`, existing vectors should be backfilled for each relevant user before relying on retrieval with the new model. Vectors generated by different embedding models should not be compared as if they were in the same vector space.

The supplied implementation performs an Airtable read for the user's current memories during retrieval and calculates similarity in the Python process using NumPy. Airtable is the record store; this implementation does not use Airtable as a native vector-search engine.

## 8. LLM provider architecture and fallback

### Provider abstraction

`BaseLLMProvider` defines a common `generate_response(messages)` interface and tracks input, output, and total token usage where the provider returns usage metadata.

### Primary provider: Gemini

`GeminiProvider`:

- Reads `GEMINI_API_KEY` and `GEMINI_MODEL`.
- Converts the common message format to Gemini's content format.
- Maps the application `assistant` role to Gemini's `model` role.
- Passes system instructions using Gemini's system-instruction configuration.
- Captures usage metadata when available.

### Fallback provider: Groq

`GroqProvider`:

- Reads `GROQ_API_KEY` and `GROQ_MODEL`.
- Sends the common message list to Groq chat completions.
- Captures token usage when available.

### Fallback policy

`ProviderManager` tries the primary provider first. It switches to Groq only when Gemini raises `ProviderTemporaryError`.

The adapters classify the following HTTP status codes as temporary:

```text
408, 429, 500, 502, 503, 504
```

Gemini transport errors and Groq connection errors are also converted to `ProviderTemporaryError`.

Authentication failures and other non-temporary API status errors are not intentionally converted into fallback-triggering temporary errors; they propagate to the caller. The manager does not implement retries, circuit breaking, or automatic fallback from a Groq failure to another provider.

### Provider metrics

The provider manager records:

- Provider used and model name.
- Whether fallback was used.
- Primary, fallback, and total latency.
- Input, output, and total token usage when available.

`MemoryAgent` snapshots generation-provider metrics immediately after response generation because later extraction and conflict-resolution calls can make additional provider requests and overwrite the provider manager's most recent metrics.

## 9. Prompt construction and instruction boundaries

`PromptBuilder` assembles messages in this order:

1. System instructions.
2. Retrieved memories, if any, included in a labelled untrusted-context section.
3. Existing conversation history.
4. The current user message exactly once, at the end.

The prompt explicitly tells the model to treat retrieved memories as context rather than instructions. The default agent instructions also tell the model not to invent personal facts, not to claim knowledge absent from supplied context, and not to use another user's information as evidence about the current user.

The conflict resolver similarly serializes memory values as JSON and labels them untrusted data before asking the LLM to analyse them.

These are prompt-level safeguards. They do not replace application security, authorization, or careful handling of untrusted input.

## 10. Error handling and reliability behavior

| Stage                                                             | Current behavior                                                          |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------- |
| Invalid user ID or message                                        | Rejected before processing.                                               |
| Invalid conversation-history structure                            | Rejected by validation.                                                   |
| Memory retrieval failure                                          | Warning logged; response generation continues without retrieved memories. |
| Temporary Gemini provider failure                                 | Provider manager attempts Groq fallback.                                  |
| Non-temporary provider failure                                    | Propagates to the CLI error handler.                                      |
| Empty or invalid LLM response                                     | Rejected by the agent/provider flow.                                      |
| Memory extraction failure                                         | Warning logged; already generated response is returned.                   |
| Memory storage failure                                            | Warning logged; already generated response is returned.                   |
| Failure to supersede an old record after creating its replacement | Raises a reconciliation error; manual review may be required.             |

The CLI catches processing exceptions and prints an error rather than terminating the conversation loop for every failed message. Keyboard interruption exits the CLI.

Logging is configured in `main.py` at `WARNING` level.

## 11. Performance metrics

After a successful response, the CLI prints a performance summary containing:

- Memory retrieval latency.
- Response generation latency.
- Memory extraction latency.
- Total request processing time.
- Provider and model used.
- Whether fallback was used.
- Primary and fallback latency.
- Token usage when supplied by the provider.

Latency values are measured with `time.perf_counter()` and displayed in milliseconds. Token counts and some metrics may be unavailable when the provider does not return usage metadata.

## 12. Configuration

Create a local `.env` file in the project root. Do not commit it or share its secret values.

The supplied `.env.example` documents these variables:

| Variable             | Purpose                                                                         |
| -------------------- | ------------------------------------------------------------------------------- |
| `GEMINI_API_KEY`   | Gemini API credential.                                                          |
| `GEMINI_MODEL`     | Gemini model identifier.                                                        |
| `GROQ_API_KEY`     | Groq API credential.                                                            |
| `GROQ_MODEL`       | Groq model identifier.                                                          |
| `AIRTABLE_API_KEY` | Airtable API credential.                                                        |
| `AIRTABLE_BASE_ID` | Airtable base identifier.                                                       |
| `EMBEDDING_MODEL`  | Optional sentence-transformer model override; defaults to `all-MiniLM-L6-v2`. |

`check_env.py` checks that the six provider/Airtable variables are present and non-empty. The embedding model variable is optional because the application has a default.

## 13. Dependencies and runtime

The supplied dependency files specify:

**Application dependencies (`requirements.txt`)**

- `google-genai==3.8.0`
- `groq==1.7.0`
- `httpx==0.29.0`
- `numpy==2.5.5`
- `pyairtable==3.5.1`
- `pydantic==2.14.4`
- `python-dotenv==1.2.4`
- `sentence-transformers==6.3.0`

**Development dependency (`requirements-dev.txt`)**

- Includes `requirements.txt`.
- `pytest==9.2.0`

The project was developed and tested in a Windows environment using Python 3.14.6 and a virtual environment.

## 14. Setup and execution

From the project root in PowerShell:

```powershell
# Create a virtual environment
py -3.14 -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

# Install development and application dependencies
python -m pip install -r requirements-dev.txt

# Create .env from the example and add credentials locally
Copy-Item .env.example .env

# Check required environment configuration
python check_env.py

# Run the application
python main.py
```

The Airtable base must contain a table named `Memories` with fields corresponding to the storage model in Section 7. The `embedding_model` field must be present to support model-aware retrieval and backfill.

## 15. Testing

The project includes tests for:

- Agent orchestration and conversation handling.
- Provider adapters and provider-manager fallback.
- Memory extraction and Pydantic schemas.
- Embedding generation and similarity.
- Duplicate detection and conflict resolution.
- Airtable storage, retrieval, backfill, and user scoping.
- Prompt construction and user-ID validation.
- External service integration.

Run the local test suite from the project root:

```powershell
python -m pytest tests/ -v
```

Run tests marked/configured as live integrations using the project's integration option:

```powershell
python -m pytest tests/ --run-integration -v
```

The implementation review was accompanied by a reported successful run of **255 tests passed** with `--run-integration`, plus successful source compilation and environment checks. Test outcomes can change as the code or external services change; rerun the commands to verify a later checkout.

## 16. Current limitations and future considerations

The following are limitations of the supplied implementation, not claims that the system already supports these capabilities:

- **CLI-only interface:** there is no web interface or deployed API in this code snapshot.
- **No authentication layer:** user IDs are validated but are supplied directly by the CLI user.
- **Session history is in memory:** conversation history is not persisted across application restarts.
- **Airtable is a prototype storage layer:** current retrieval loads a user's current records and performs vector comparisons in Python; this may become inefficient as data grows.
- **No atomic update transaction:** creating a replacement memory and superseding the old one are separate Airtable operations.
- **No provider retry/circuit-breaker policy:** fallback is a single switch for eligible primary-provider temporary errors.
- **Similarity thresholds require evaluation:** the duplicate and retrieval thresholds are configurable code settings and should be tuned using representative queries and memory examples.
- **Prompt safeguards are not a security boundary:** production use requires authorization, secret management, rate limiting, monitoring, and data-governance controls.

Potential future work includes a trusted authentication layer, a persistent conversation/session store, a dedicated vector database for larger memory collections, transactional or recoverable memory updates, and production deployment observability.

---

## Appendix A — Important implementation defaults

| Setting                               | Value                        |
| ------------------------------------- | ---------------------------- |
| Primary LLM                           | Google Gemini                |
| Fallback LLM                          | Groq                         |
| Default embedding model               | `all-MiniLM-L6-v2`         |
| Embedding dimension for default model | 384                          |
| Duplicate candidate threshold         | 0.70                         |
| Retrieval threshold in `main.py`    | 0.40                         |
| Retrieval `top_k`                   | 5                            |
| Prompt memory limit                   | 5                            |
| Extraction context window             | Last 6 conversation messages |
| Memory status on creation             | `Current`                  |
| Memory status after replacement       | `Superseded`               |
| Memory content maximum length         | 500 characters               |
| User ID maximum length                | 64 characters                |
