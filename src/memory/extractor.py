import re

from src.llm.provider_manager import ProviderManager
from src.memory.schemas import Memory, MemoryExtraction


class MemoryExtractor:
    def __init__(self, provider_manager: ProviderManager) -> None:
        self.provider_manager = provider_manager

    def extract_memories(
        self, conversation_history: list[dict[str, str]]
    ) -> list[Memory]:

        self._validate_conversation_history(conversation_history)

        conversation_text = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in conversation_history
        )

        messages = [
            {
                "role": "system",
                "content": """
You are a long-term memory extraction assistant for an AI-powered personal memory system.

Your task is to identify useful, durable facts about the user that should be remembered for future interactions.

IMPORTANT EXTRACTION RULES:

1. Prioritise NEW information introduced by the latest user message.

2. Use earlier user messages only as context to understand references, clarify meaning, or identify whether information is genuinely new.

3. Assistant messages are NOT evidence of personal facts about the user. Never extract personal facts merely because the assistant suggested, assumed, or mentioned them.

4. Only extract facts explicitly stated or clearly confirmed by the user.

5. Do not extract information about friends, family members, or other people as facts about the user.

6. Do not invent information, make assumptions, or infer personal facts.

7. Do not repeatedly extract facts from earlier messages when the latest user message introduces no new information about them.

8. If the latest user message corrects or meaningfully updates an existing fact, extract the updated information.

9. Ignore greetings, temporary questions, one-time requests, casual conversation, and irrelevant details.

10. Extract each fact independently. Keep memories concise, specific, and meaningful without combining unrelated information.

Assign exactly one category to each memory from the following list:
Personal Information, Skills, Interests, Projects, Preferences, Goals, or Decisions.

Return a JSON object with a "memories" field containing a list of extracted memories.

Each memory must contain:
- "content": A concise, independent fact about the user.
- "category": Exactly one permitted category.

If no new useful information is identified, return {"memories": []}.

Do not include explanations, markdown, or additional text outside the JSON output.
""",
            },
            {
                "role": "user",
                "content": conversation_text,
            },
        ]

        response = self.provider_manager.generate_response(messages)

        if not isinstance(response, str):
            raise TypeError("LLM response must be a string.")

        response = response.strip()

        # Remove Markdown code fences if the model includes them.
        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response,
            flags=re.IGNORECASE,
        ).strip()

        # Validate the JSON response using Pydantic.
        validated_memories = MemoryExtraction.model_validate_json(response)

        # Return the extracted Memory objects.
        return validated_memories.memories

    def _validate_conversation_history(
        self,
        conversation_history: list[dict[str, str]],
    ) -> None:

        if not isinstance(conversation_history, list):
            raise TypeError("Conversation history must be a list.")

        if not conversation_history:
            raise ValueError("Conversation history cannot be empty.")

        for index, message in enumerate(conversation_history):

            if not isinstance(message, dict):
                raise TypeError(
                    f"Conversation history entry {index} must be a dictionary."
                )

            if set(message.keys()) != {"role", "content"}:
                raise ValueError(
                    f"Conversation history entry {index} must contain "
                    "exactly 'role' and 'content'."
                )

            if not isinstance(message["role"], str):
                raise TypeError(
                    f"Conversation history entry {index} role must be a string."
                )

            if message["role"] not in {"user", "assistant"}:
                raise ValueError(
                    f"Conversation history entry {index} has an invalid role."
                )

            if not isinstance(message["content"], str):
                raise TypeError(
                    f"Conversation history entry {index} content must be a string."
                )

            if not message["content"].strip():
                raise ValueError(
                    f"Conversation history entry {index} content cannot be empty."
                )
