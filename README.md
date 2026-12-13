# AI Agent with Persistent Memory

A Python conversational AI agent that remembers useful information about users across separate sessions. It combines **Google Gemini**, **Groq fallback**, **Airtable**, and **local semantic search** to retrieve relevant user memories, ground responses in that context, and maintain an evolving long-term memory.

## Overview

Most basic conversational agents rely on the context available in the current prompt or session. This project adds a persistent memory layer: the agent can extract durable facts from a conversation, store them, retrieve relevant facts later, and use them as context in a future conversation.

The system uses two complementary forms of memory:

- **Short-term memory:** the current conversation history, held in memory while the CLI session is running.
- **Long-term memory:** user-scoped facts stored in Airtable and retrieved using semantic similarity.

The project also explores provider abstraction and controlled LLM failover. Gemini is the primary provider; Groq is used as a fallback when Gemini encounters an eligible temporary error.

## Key features

- **Persistent user memory:** stores durable facts in Airtable for retrieval in later sessions.
- **Memory extraction:** uses an LLM to identify concise, useful facts from recent conversation history.
- **Structured validation:** validates extracted memories and conflict decisions with Pydantic.
- **Semantic retrieval:** generates sentence-transformer embeddings and ranks memories with NumPy cosine similarity.
- **Duplicate detection:** identifies semantically similar memory candidates before creating new records.
- **Conflict resolution:** uses an LLM to decide whether a fact is new, a duplicate, or an update to an existing fact.
- **Memory lifecycle:** marks replaced records as `Superseded` and keeps replacement records as `Current`.
- **LLM provider abstraction:** uses Gemini first and switches to Groq for eligible temporary provider failures.
- **Performance reporting:** displays retrieval, generation, extraction, provider latency, and token-usage metrics when available.
- **User-scoped retrieval:** filters Airtable memory records by a validated user ID.

## How it works

At a high level, each user message follows this workflow:

1. Validate the user ID and message.
2. Retrieve the user's current memories from Airtable.
3. Embed the current message and rank stored memories by cosine similarity.
4. Build a prompt containing system instructions, relevant memories, session history, and the current message.
5. Generate a response using Gemini, with Groq as a fallback for eligible temporary Gemini failures.
6. Append the exchange to the in-memory conversation history.
7. Extract durable facts from the most recent conversation messages.
8. Validate the extracted facts and compare them with existing memory candidates.
9. Skip duplicates, create new memories, or create replacement records and supersede older memories.

Memory extraction and persistence happen after the assistant response has been generated. If extraction or storage fails, the generated response can still be returned.

### Architecture at a glance

```mermaid
flowchart TD
    U[User] --> CLI[CLI / main.py]
    CLI --> A[MemoryAgent]
    A --> R[MemoryRetriever]
    R --> E[EmbeddingEngine]
    R --> S[MemoryStorage]
    S <--> DB[(Airtable)]
    R --> P[PromptBuilder]
    P --> PM[ProviderManager]
    PM --> G[Gemini primary]
    G -. temporary failure .-> Q[Groq fallback]
    PM --> A
    A --> X[MemoryExtractor]
    X --> V[Pydantic validation]
    V --> C[ConflictResolver]
    C --> D[DuplicateChecker]
    D --> S
```

For the full runtime architecture, sequence diagram, and memory lifecycle diagram, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Technology stack

| Area                      | Technology                                 |
| ------------------------- | ------------------------------------------ |
| Language                  | Python 3.14                                |
| Primary LLM               | Google Gemini (`google-genai`)           |
| Fallback LLM              | Groq (`groq`)                            |
| Persistent storage        | Airtable (`pyairtable`)                  |
| Embeddings                | Sentence Transformers                      |
| Default embedding model   | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector similarity         | NumPy cosine similarity                    |
| Data validation           | Pydantic                                   |
| Environment configuration | `python-dotenv`                          |
| HTTP client               | HTTPX                                      |
| Testing                   | pytest                                     |

## Project structure

```text
agent-memory-system/
│
├── main.py
├── check_env.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── SYSTEM_DOCUMENTATION.md
├── ARCHITECTURE.md
│
├── src/
│   ├── agent.py
│   │
│   ├── llm/
│   │   ├── base.py
│   │   ├── gemini.py
│   │   ├── groq.py
│   │   └── provider_manager.py
│   │
│   └── memory/
│       ├── conflict_resolver.py
│       ├── duplicate_checker.py
│       ├── embedding.py
│       ├── extractor.py
│       ├── prompt_builder.py
│       ├── retriever.py
│       ├── schemas.py
│       ├── storage.py
│       └── validators.py
│
└── tests/
    ├── conftest.py
    ├── test_agent.py
    ├── test_conflict_analysis.py
    ├── test_conflict_resolution.py
    ├── test_conflict_resolver.py
    ├── test_duplicate_checker.py
    ├── test_embedding.py
    ├── test_gemini_provider.py
    ├── test_groq_provider.py
    ├── test_integrations.py
    ├── test_memory_backfill.py
    ├── test_memory_extractor.py
    ├── test_memory_retrieval.py
    ├── test_memory_schema.py
    ├── test_memory_storage.py
    ├── test_memory_storage_airtable_integration.py
    ├── test_prompt_builder.py
    ├── test_provider_manager.py
    └── test_validators.py
```

The tree above highlights the application modules and representative tests. The repository also contains additional Airtable and integration test files.

## Getting started

This section walks through setting up the project locally, connecting the external services, and starting the command-line agent.

### Prerequisites

Before starting, make sure you have:

- **Python 3.14.x** installed.
- **Git** installed if you plan to clone the repository.
- A **Google Gemini API key** and a Gemini model identifier.
- A **Groq API key** and a Groq model identifier.
- An **Airtable account**, an Airtable base, and an API credential with access to that base.
- An internet connection for installing packages, downloading the embedding model on first use, and calling the external APIs.

You do not need to install a separate vector database. The current implementation stores memory records in Airtable and calculates semantic similarity locally with NumPy.

### 1. Get the project

If the repository is already on your computer, open PowerShell or a terminal and change into the project directory.

To clone it from GitHub:

```bash
git clone https://github.com/Olami2596/agent-memory-system.git
cd agent-memory-system
```

Replace `<your-repository-url>` with the URL of your repository.

### 2. Create a virtual environment

A virtual environment keeps this project's Python dependencies separate from other Python projects.

**Windows PowerShell**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation because of the execution policy, you can activate the environment for the current terminal session using an appropriate local execution-policy setting, or run the environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe --version
```

**macOS / Linux**

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```

After activation, your terminal prompt will usually show `(.venv)`.

Check which Python is active:

```bash
python --version
```

Use the virtual environment's Python for the remaining commands.

### 3. Install dependencies

Install the application and development dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes the application dependencies from `requirements.txt` and the pytest development dependency.

You can check for incompatible installed packages with:

```bash
python -m pip check
```

### 4. Configure environment variables

The application reads credentials and model identifiers from environment variables using `python-dotenv`.

Create a local `.env` file from the example.

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

Open `.env` in your editor and replace the placeholders with your own configuration:

```dotenv
# Google Gemini
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_gemini_model

# Groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_groq_model

# Airtable
AIRTABLE_API_KEY=your_airtable_api_key
AIRTABLE_BASE_ID=your_airtable_base_id
```

The embedding model is optional. The application defaults to `all-MiniLM-L6-v2`. To use another Sentence Transformers model, add a variable such as:

```dotenv
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Use a model identifier supported by Sentence Transformers. If you leave `EMBEDDING_MODEL` unset, the default is used.

**Keep credentials private.**

- Never commit `.env` to Git.
- Never paste API keys into issues, screenshots, README files, or public messages.
- Keep `.env.example` limited to variable names and safe placeholder values.
- If a credential is exposed, revoke or rotate it with the relevant provider.

### 5. Set up Google Gemini

The application uses Gemini as its primary LLM provider.

1. Create or access a Google AI Studio account.
2. Generate an API key.
3. Choose the Gemini model you intend to use.
4. Set `GEMINI_API_KEY` and `GEMINI_MODEL` in `.env`.

The environment checker only confirms that the variables are present. It does not prove that the key is valid or that the selected model is available to your account. The live integration test is used to verify an actual connection.

### 6. Set up Groq

Groq is configured as the fallback provider.

1. Create or access your Groq account.
2. Generate an API key.
3. Choose a model available to your account.
4. Set `GROQ_API_KEY` and `GROQ_MODEL` in `.env`.

The provider manager attempts Groq when the Gemini adapter reports an eligible temporary failure. Groq is not used as a general fallback for invalid credentials, malformed requests, or arbitrary application errors.

### 7. Set up Airtable

Airtable is the persistent store for long-term memories.

1. Create an Airtable base for the project.
2. Create a table named `Memories`.
3. Add the fields used by the application.
4. Create an API credential with access to the base.
5. Set `AIRTABLE_API_KEY` and `AIRTABLE_BASE_ID` in `.env`.

The storage implementation uses these field names:

| Field               | Purpose                                                       |
| ------------------- | ------------------------------------------------------------- |
| `memory_id`       | Application-generated UUID for a memory                       |
| `user_id`         | User scope used when retrieving records                       |
| `content`         | The stored fact                                               |
| `category`        | One of the supported memory categories                        |
| `status`          | Memory lifecycle state, such as `Current` or `Superseded` |
| `embedding`       | JSON-serialized numeric embedding vector                      |
| `embedding_model` | Identifier of the model that generated the embedding          |
| `created_at`      | Creation timestamp                                            |
| `updated_at`      | Last update timestamp                                         |
| `superseded_by`   | ID of the replacement memory, when applicable                 |

Match the Airtable field names to the implementation exactly. The `embedding` field must accept the serialized vector value, and `embedding_model` must be a text field. The application also uses Airtable's own record ID when updating a specific record.

The Airtable integration test checks connectivity and exercises the storage workflow. Run it only after the base, table, fields, and credentials are configured.

### 8. Verify the environment

Run:

```bash
python check_env.py
```

The checker verifies that the following six variables are present and non-empty:

- `GEMINI_API_KEY`
- `GEMINI_MODEL`
- `GROQ_API_KEY`
- `GROQ_MODEL`
- `AIRTABLE_API_KEY`
- `AIRTABLE_BASE_ID`

It does not print secret values. It also does not verify that credentials are valid or that the Airtable schema is correct.

### 9. Run the application

From the project root, with the virtual environment active:

```bash
python main.py
```

The CLI asks for a user ID. Enter an ID containing only letters, numbers, underscores, or hyphens, with a maximum length of 64 characters.

Then enter messages to chat with the agent. Use the same user ID in a later run to retrieve that user's persistent memories.

To end the conversation, enter:

```text
exit
```

The current session's conversation history is held in memory and is lost when the application exits. Durable memories that were successfully saved to Airtable remain available for later sessions.

### 10. Run tests

Run the local test suite:

```bash
python -m pytest tests/ -v
```

Run the tests that use live external integrations:

```bash
python -m pytest tests/ --run-integration -v
```

The integration run requires working Gemini, Groq, and Airtable credentials and may make external API requests. Those requests may be subject to the providers' quotas, rate limits, or usage charges.

For a quick source syntax check:

```bash
python -m compileall src
```

For dependency consistency:

```bash
python -m pip check
```

### Troubleshooting

| Symptom                                                   | Things to check                                                                                                                                                                       |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `check_env.py` reports a missing variable               | Confirm `.env` exists in the project root, the variable name is spelled correctly, and its value is not blank.                                                                      |
| The application cannot initialise a provider              | Check the corresponding API key and model identifier. Confirm the key is active and the selected model is available to your account.                                                  |
| Gemini fails and Groq is not used                         | Fallback is limited to errors classified as temporary. Authentication errors and other non-temporary failures are expected to propagate.                                              |
| Airtable connection or storage tests fail                 | Confirm the base ID, API credential access, table name `Memories`, and required field names/types.                                                                                  |
| A memory is not retrieved                                 | Confirm it belongs to the same user ID, has `Current` status, has a valid embedding and model identifier, and is sufficiently similar to the query to pass the retrieval threshold. |
| Embeddings are missing or were created with another model | Use the explicit embedding backfill workflow for the affected user after confirming the intended `EMBEDDING_MODEL`.                                                                 |
| `pytest` cannot import `src`                          | Run tests from the project root with `python -m pytest`, rather than invoking a separate `pytest` executable from another working directory.                                      |
| PowerShell cannot activate `.venv`                      | Check the activation command and local PowerShell execution policy, or invoke `.venv\Scripts\python.exe` directly.                                                                  |

If you change the embedding model, existing vectors should be regenerated using the explicit backfill operation before relying on semantic comparisons. Embeddings from different models should not be compared as though they share the same vector space.

## Configuration reference

| Variable             | Required | Description                                                            |
| -------------------- | -------- | ---------------------------------------------------------------------- |
| `GEMINI_API_KEY`   | Yes      | Google Gemini API credential                                           |
| `GEMINI_MODEL`     | Yes      | Gemini model identifier                                                |
| `GROQ_API_KEY`     | Yes      | Groq API credential                                                    |
| `GROQ_MODEL`       | Yes      | Groq model identifier                                                  |
| `AIRTABLE_API_KEY` | Yes      | Airtable API credential                                                |
| `AIRTABLE_BASE_ID` | Yes      | Airtable base identifier                                               |
| `EMBEDDING_MODEL`  | No       | Sentence Transformers model override; defaults to `all-MiniLM-L6-v2` |

## Memory and retrieval settings

The current application wiring in `main.py` uses these defaults:

| Setting                        |                          Value |
| ------------------------------ | -----------------------------: |
| Retrieval similarity threshold |                       `0.40` |
| Maximum retrieved memories     |                          `5` |
| Prompt memory limit            |                          `5` |
| Duplicate candidate threshold  |                       `0.70` |
| Extraction context             | Latest 6 conversation messages |
| Default embedding model        |           `all-MiniLM-L6-v2` |
| Default embedding dimension    |                        `384` |

Similarity thresholds are implementation defaults and should be evaluated against representative conversations and memory examples before changing them.

### Memory categories

Extracted memories are validated against these categories:

- `Personal Information`
- `Skills`
- `Interests`
- `Projects`
- `Preferences`
- `Goals`
- `Decisions`

### Memory lifecycle

- `NEW`: create a new record with status `Current`.
- `DUPLICATE`: keep the existing memory; do not create another record.
- `UPDATE`: create a replacement record and mark the old record `Superseded`.

The replacement and superseding operations are separate Airtable writes, not one atomic transaction.

## LLM provider fallback

Gemini is the primary provider. Groq is used only when Gemini raises the application's temporary-provider exception.

The provider adapters classify these HTTP statuses as temporary:

```text
408, 429, 500, 502, 503, 504
```

Relevant connection/transport failures are also treated as temporary. Authentication failures and other non-temporary errors are not meant to trigger fallback. This is a provider switch, not a retry or circuit-breaker system.

## Testing

Run the standard test suite from the project root:

```bash
python -m pytest tests/ -v
```

Run the tests configured for live external integrations:

```bash
python -m pytest tests/ --run-integration -v
```

The integration run requires valid credentials and working access to Gemini, Groq, and Airtable. Tests that call external services may incur API usage.

The project was previously tested with **255 passing tests** using the integration option. This is a historical result from the development environment, not a guarantee that tests will pass in every environment or future revision.

## Documentation

- [`SYSTEM_DOCUMENTATION.md`](SYSTEM_DOCUMENTATION.md) — detailed technical documentation, component responsibilities, memory lifecycle, storage model, provider behavior, error handling, setup, and limitations.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Mermaid runtime architecture, message sequence, and memory lifecycle diagrams.

## Current limitations

- The current interface is a local command-line application.
- Conversation history is held in memory and is not persisted across application restarts.
- User IDs are validated and used to scope Airtable queries, but there is no authentication or authorization layer. A user can enter an arbitrary ID in the CLI.
- Airtable stores the records; retrieval currently loads the user's current memories and computes similarity in Python. It is not a dedicated vector database.
- Memory replacement uses separate Airtable create/update operations and is not transactional.
- Provider fallback handles eligible temporary primary-provider failures; there is no retry policy, circuit breaker, or third provider.
- Similarity thresholds need empirical evaluation as the memory dataset grows.

For production use, the system would need trusted authentication and authorization, stronger operational monitoring, secret management, rate limiting, data-governance controls, and a storage/retrieval design suited to larger memory collections.

## Project status

This project was built as a hands-on exploration of persistent memory for LLM-powered agents, provider abstraction, semantic retrieval, structured extraction, and conflict-aware memory updates.

---

**If you use or extend this project, review the technical documentation and security limitations before deploying it with real user data.**
