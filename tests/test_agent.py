from unittest.mock import MagicMock, call

import pytest

from src.agent import MemoryAgent
from src.memory.prompt_builder import PromptBuilder


@pytest.fixture
def components():
    provider_manager = MagicMock()
    memory_extractor = MagicMock()
    memory_storage = MagicMock()
    memory_retriever = MagicMock()
    prompt_builder = MagicMock()

    provider_manager.generate_response.return_value = "Hello, Alex!"

    memory_extractor.extract_memories.return_value = [
        {"content": "Alex enjoys photography.", "category": "Interests"}
    ]

    memory_retriever.retrieve_relevant_memories.return_value = [
        {
            "memory_id": "memory-1",
            "content": "Alex enjoys photography.",
            "category": "Interests",
            "similarity": 0.85,
        }
    ]

    prompt_builder.build_messages.return_value = [
        {"role": "system", "content": "System instructions."},
        {"role": "user", "content": "Hello!"},
    ]

    agent = MemoryAgent(
        provider_manager=provider_manager,
        memory_extractor=memory_extractor,
        memory_storage=memory_storage,
        memory_retriever=memory_retriever,
        prompt_builder=prompt_builder,
    )

    return {
        "agent": agent,
        "provider_manager": provider_manager,
        "memory_extractor": memory_extractor,
        "memory_storage": memory_storage,
        "memory_retriever": memory_retriever,
        "prompt_builder": prompt_builder,
    }


def test_normal_conversation_returns_ai_response(components):
    history = []

    response = components["agent"].process_message(
        user_message="Hello!", user_id="alex-123", conversation_history=history
    )

    assert response == "Hello, Alex!"


def test_retrieved_memories_are_included_in_prompt(components):
    history = []

    components["agent"].process_message(
        user_message="What are my hobbies?",
        user_id="alex-123",
        conversation_history=history,
    )

    components["prompt_builder"].build_messages.assert_called_once()

    call_args = components["prompt_builder"].build_messages.call_args.kwargs

    assert call_args["retrieved_memories"] == (
        components["memory_retriever"].retrieve_relevant_memories.return_value
    )


def test_agent_responds_when_no_memories_are_found(components):
    components["memory_retriever"].retrieve_relevant_memories.return_value = []
    history = []

    response = components["agent"].process_message(
        user_message="Hello!", user_id="alex-123", conversation_history=history
    )

    assert response == "Hello, Alex!"

    call_args = components["prompt_builder"].build_messages.call_args.kwargs
    assert call_args["retrieved_memories"] == []


def test_retrieval_uses_supplied_user_id(components):
    history = []

    components["agent"].process_message(
        user_message="Hello!", user_id="jamie-456", conversation_history=history
    )

    components["memory_retriever"].retrieve_relevant_memories.assert_called_once_with(
        question="Hello!", user_id="jamie-456", top_k=5
    )


def test_current_exchange_is_added_exactly_once(components):
    history = [
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"},
    ]

    components["agent"].process_message(
        user_message="What are my hobbies?",
        user_id="alex-123",
        conversation_history=history,
    )

    assert history == [
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"},
        {"role": "user", "content": "What are my hobbies?"},
        {"role": "assistant", "content": "Hello, Alex!"},
    ]


def test_current_message_is_not_duplicated_in_provider_messages(components):
    # Use the real PromptBuilder for this test.
    components["agent"].prompt_builder = PromptBuilder()

    history = []

    components["agent"].process_message(
        user_message="What are my hobbies?",
        user_id="alex-123",
        conversation_history=history,
    )

    messages = components["provider_manager"].generate_response.call_args.args[0]

    matching_messages = [
        message
        for message in messages
        if message["role"] == "user" and message["content"] == "What are my hobbies?"
    ]

    assert len(matching_messages) == 1
    assert messages[-1] == {"role": "user", "content": "What are my hobbies?"}


def test_extractor_receives_updated_conversation(components):
    history = [
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"},
    ]

    components["agent"].process_message(
        user_message="What are my hobbies?",
        user_id="alex-123",
        conversation_history=history,
    )

    components["memory_extractor"].extract_memories.assert_called_once_with(history)

    assert history[-2] == {"role": "user", "content": "What are my hobbies?"}

    assert history[-1] == {"role": "assistant", "content": "Hello, Alex!"}


def test_extracted_memories_are_saved_for_correct_user(components):
    history = []

    components["agent"].process_message(
        user_message="I enjoy photography.",
        user_id="alex-123",
        conversation_history=history,
    )

    components["memory_storage"].save_memories.assert_called_once_with(
        components["memory_extractor"].extract_memories.return_value, "alex-123"
    )


def test_empty_extraction_does_not_call_storage(components):
    components["memory_extractor"].extract_memories.return_value = []
    history = []

    response = components["agent"].process_message(
        user_message="Hello!", user_id="alex-123", conversation_history=history
    )

    assert response == "Hello, Alex!"
    components["memory_storage"].save_memories.assert_not_called()


def test_extraction_failure_preserves_ai_response(components, caplog):
    components["memory_extractor"].extract_memories.side_effect = RuntimeError(
        "Extraction service unavailable"
    )

    history = []

    with caplog.at_level("WARNING"):
        response = components["agent"].process_message(
            user_message="Hello!", user_id="alex-123", conversation_history=history
        )

    assert response == "Hello, Alex!"
    assert len(history) == 2
    assert "Memory extraction failed" in caplog.text
    components["memory_storage"].save_memories.assert_not_called()


def test_storage_failure_preserves_ai_response(components, caplog):
    components["memory_storage"].save_memories.side_effect = RuntimeError(
        "Airtable unavailable"
    )

    history = []

    with caplog.at_level("WARNING"):
        response = components["agent"].process_message(
            user_message="Hello!", user_id="alex-123", conversation_history=history
        )

    assert response == "Hello, Alex!"
    assert len(history) == 2
    assert "Memory storage failed" in caplog.text


def test_retrieval_failure_is_reported_but_agent_continues(components, caplog):
    components["memory_retriever"].retrieve_relevant_memories.side_effect = (
        RuntimeError("Retrieval unavailable")
    )

    history = []

    with caplog.at_level("WARNING"):
        response = components["agent"].process_message(
            user_message="Hello!", user_id="alex-123", conversation_history=history
        )

    assert response == "Hello, Alex!"
    assert "Memory retrieval failed" in caplog.text

    call_args = components["prompt_builder"].build_messages.call_args.kwargs
    assert call_args["retrieved_memories"] == []


def test_llm_failure_does_not_update_history(components):
    components["provider_manager"].generate_response.side_effect = RuntimeError(
        "LLM unavailable"
    )

    history = [
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"},
    ]

    original_history = history.copy()

    with pytest.raises(RuntimeError, match="LLM unavailable"):
        components["agent"].process_message(
            user_message="New question",
            user_id="alex-123",
            conversation_history=history,
        )

    assert history == original_history
    components["memory_extractor"].extract_memories.assert_not_called()
    components["memory_storage"].save_memories.assert_not_called()


def test_different_users_retrieve_their_own_memories(components):
    history_alex = []
    history_jamie = []

    components["agent"].process_message(
        user_message="Hello!", user_id="alex-123", conversation_history=history_alex
    )

    components["agent"].process_message(
        user_message="Hello!", user_id="jamie-456", conversation_history=history_jamie
    )

    assert components["memory_retriever"].retrieve_relevant_memories.call_args_list == [
        call(question="Hello!", user_id="alex-123", top_k=5),
        call(question="Hello!", user_id="jamie-456", top_k=5),
    ]


@pytest.mark.parametrize("user_message", ["", "   "])
def test_invalid_user_message_is_rejected(components, user_message):
    with pytest.raises(ValueError):
        components["agent"].process_message(
            user_message=user_message, user_id="alex-123", conversation_history=[]
        )


def test_non_string_user_message_is_rejected(components):
    with pytest.raises(TypeError):
        components["agent"].process_message(
            user_message=123, user_id="alex-123", conversation_history=[]
        )


@pytest.mark.parametrize("user_id", ["", "   "])
def test_empty_user_id_is_rejected(components, user_id):
    with pytest.raises(ValueError):
        components["agent"].process_message(
            user_message="Hello!", user_id=user_id, conversation_history=[]
        )


def test_non_string_user_id_is_rejected(components):
    with pytest.raises(TypeError):
        components["agent"].process_message(
            user_message="Hello!", user_id=123, conversation_history=[]
        )


def test_invalid_conversation_history_is_rejected(components):
    with pytest.raises(TypeError):
        components["agent"].process_message(
            user_message="Hello!", user_id="alex-123", conversation_history="not a list"
        )


def test_system_instructions_are_passed_to_prompt_builder(components):
    history = []

    components["agent"].process_message(
        user_message="Hello!", user_id="alex-123", conversation_history=history
    )

    call_args = components["prompt_builder"].build_messages.call_args.kwargs

    assert call_args["system_instructions"] == (components["agent"].system_instructions)


def test_invalid_system_instructions_are_rejected(components):
    with pytest.raises(ValueError):
        MemoryAgent(
            provider_manager=components["provider_manager"],
            memory_extractor=components["memory_extractor"],
            memory_storage=components["memory_storage"],
            memory_retriever=components["memory_retriever"],
            prompt_builder=components["prompt_builder"],
            system_instructions=" ",
        )


# --------------------------------------------------
# Performance metrics tests
# --------------------------------------------------


def test_successful_request_records_all_performance_metrics(components):
    agent = components["agent"]

    response = agent.process_message(
        user_message="Hello!",
        user_id="alex-123",
        conversation_history=[],
    )

    metrics = agent.last_metrics

    assert response == "Hello, Alex!"

    assert metrics["retrieval_latency_ms"] >= 0
    assert metrics["generation_latency_ms"] >= 0
    assert metrics["extraction_latency_ms"] >= 0
    assert metrics["total_processing_ms"] >= 0


def test_extraction_failure_still_records_metrics(components):
    agent = components["agent"]

    components["memory_extractor"].extract_memories.side_effect = RuntimeError(
        "Extraction service unavailable"
    )

    response = agent.process_message(
        user_message="Hello!",
        user_id="alex-123",
        conversation_history=[],
    )

    metrics = agent.last_metrics

    assert response == "Hello, Alex!"

    assert metrics["retrieval_latency_ms"] >= 0
    assert metrics["generation_latency_ms"] >= 0
    assert metrics["extraction_latency_ms"] >= 0
    assert metrics["total_processing_ms"] >= 0


def test_retrieval_failure_still_records_metrics(components):
    agent = components["agent"]

    components["memory_retriever"].retrieve_relevant_memories.side_effect = (
        RuntimeError("Retrieval unavailable")
    )

    response = agent.process_message(
        user_message="Hello!",
        user_id="alex-123",
        conversation_history=[],
    )

    metrics = agent.last_metrics

    assert response == "Hello, Alex!"

    assert metrics["retrieval_latency_ms"] >= 0
    assert metrics["generation_latency_ms"] >= 0
    assert metrics["extraction_latency_ms"] >= 0
    assert metrics["total_processing_ms"] >= 0


def test_metrics_reset_between_requests(components):
    agent = components["agent"]

    # First request succeeds.
    agent.process_message(
        user_message="Hello!",
        user_id="alex-123",
        conversation_history=[],
    )

    assert agent.last_metrics["extraction_latency_ms"] is not None

    # Second request fails during generation.
    components["provider_manager"].generate_response.side_effect = RuntimeError(
        "LLM unavailable"
    )

    with pytest.raises(RuntimeError, match="LLM unavailable"):
        agent.process_message(
            user_message="Another question",
            user_id="alex-123",
            conversation_history=[],
        )

    metrics = agent.last_metrics

    # Metrics from the first request must not remain.
    assert metrics["retrieval_latency_ms"] >= 0
    assert metrics["generation_latency_ms"] >= 0
    assert metrics["extraction_latency_ms"] is None
    assert metrics["total_processing_ms"] >= 0


def test_provider_metrics_snapshot_survives_extraction_request(components):
    agent = components["agent"]
    provider_manager = components["provider_manager"]
    memory_extractor = components["memory_extractor"]

    # Metrics from the assistant's response generation.
    gemini_metrics = {
        "provider_used": "Gemini",
        "model": "gemini-3.5-flash-lite",
        "fallback_used": False,
        "primary_latency_ms": 800.0,
        "fallback_latency_ms": None,
        "total_latency_ms": 800.0,
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }

    # Metrics from the subsequent memory extraction request.
    groq_metrics = {
        "provider_used": "Groq",
        "model": "llama-3.3-70b-versatile",
        "fallback_used": True,
        "primary_latency_ms": 500.0,
        "fallback_latency_ms": 300.0,
        "total_latency_ms": 800.0,
        "input_tokens": 200,
        "output_tokens": 75,
        "total_tokens": 275,
    }

    request_count = 0

    def mock_generate_response(messages):
        nonlocal request_count
        request_count += 1

        if request_count == 1:
            # First request: assistant response generated by Gemini.
            provider_manager.last_metrics = gemini_metrics.copy()
            return "Hello, Alex!"

        # Second request: memory extraction uses Groq.
        provider_manager.last_metrics = groq_metrics.copy()
        return "[]"

    provider_manager.generate_response.side_effect = mock_generate_response

    def mock_extract_memories(conversation):
        # Simulate the extractor making another LLM provider request.
        provider_manager.generate_response(
            [{"role": "user", "content": "Extract memories."}]
        )
        return []

    memory_extractor.extract_memories.side_effect = mock_extract_memories

    response = agent.process_message(
        user_message="Hello!",
        user_id="alex-123",
        conversation_history=[],
    )

    # Both provider requests should have occurred.
    assert provider_manager.generate_response.call_count == 2

    # The assistant's response should remain unchanged.
    assert response == "Hello, Alex!"

    # The provider manager now contains the extraction request metrics.
    assert provider_manager.last_metrics == groq_metrics

    # The agent must retain the original assistant response metrics.
    assert agent.last_metrics["provider_metrics"] == gemini_metrics

    # Explicitly verify the original provider and token counts.
    assert agent.last_metrics["provider_metrics"]["provider_used"] == "Gemini"
    assert agent.last_metrics["provider_metrics"]["input_tokens"] == 100
    assert agent.last_metrics["provider_metrics"]["output_tokens"] == 50
    assert agent.last_metrics["provider_metrics"]["total_tokens"] == 150


@pytest.mark.parametrize("response", ["", "   ", "\n\t"])
def test_empty_llm_response_is_rejected_without_updating_history(components, response):
    components["provider_manager"].generate_response.return_value = response

    history = [
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"},
    ]

    original_history = history.copy()

    with pytest.raises(ValueError, match="LLM response cannot be empty"):
        components["agent"].process_message(
            user_message="New question",
            user_id="alex-123",
            conversation_history=history,
        )

    assert history == original_history
    components["memory_extractor"].extract_memories.assert_not_called()
    components["memory_storage"].save_memories.assert_not_called()


def test_non_string_llm_response_does_not_update_history(components):
    components["provider_manager"].generate_response.return_value = None

    history = []

    with pytest.raises(TypeError, match="LLM response must be a string"):
        components["agent"].process_message(
            user_message="Hello!",
            user_id="alex-123",
            conversation_history=history,
        )

    assert history == []
    components["memory_extractor"].extract_memories.assert_not_called()


@pytest.mark.parametrize(
    "failure_stage",
    ["retrieval", "extraction", "storage"],
)
def test_operational_logs_do_not_expose_exception_details(
    components, caplog, failure_stage
):
    sensitive_detail = "sensitive-conversation-content-123"

    if failure_stage == "retrieval":
        components["memory_retriever"].retrieve_relevant_memories.side_effect = (
            RuntimeError(sensitive_detail)
        )

    elif failure_stage == "extraction":
        components["memory_extractor"].extract_memories.side_effect = RuntimeError(
            sensitive_detail
        )

    else:
        components["memory_storage"].save_memories.side_effect = RuntimeError(
            sensitive_detail
        )

    with caplog.at_level("WARNING"):
        components["agent"].process_message(
            user_message="Hello!",
            user_id="alex-123",
            conversation_history=[],
        )

    assert sensitive_detail not in caplog.text
    assert "Traceback" not in caplog.text
    assert "alex-123" not in caplog.text


@pytest.mark.parametrize("user_id", ["alex@123", "alex 123", "alex/123", "a" * 65])
def test_invalid_user_ids_are_rejected_before_retrieval_or_generation(
    components, user_id
):
    agent = components["agent"]

    with pytest.raises(ValueError):
        agent.process_message(
            user_message="Hello!",
            user_id=user_id,
            conversation_history=[],
        )

    components["memory_retriever"].retrieve_relevant_memories.assert_not_called()
    components["provider_manager"].generate_response.assert_not_called()
    components["memory_extractor"].extract_memories.assert_not_called()
    components["memory_storage"].save_memories.assert_not_called()


def test_agent_normalizes_user_id_before_retrieval(components):
    agent = components["agent"]

    agent.process_message(
        user_message="Hello!",
        user_id=" alex-123 ",
        conversation_history=[],
    )

    components["memory_retriever"].retrieve_relevant_memories.assert_called_once_with(
        question="Hello!", user_id="alex-123", top_k=5
    )
