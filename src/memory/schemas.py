from typing import Literal, Self
from pydantic import BaseModel, Field, model_validator, field_validator


class Memory(BaseModel):
    model_config = {"extra": "forbid"}

    content: str = Field(
        min_length=1,
        max_length=500,
        description="A concise, independent fact about the user.",
    )

    category: Literal[
        "Personal Information",
        "Skills",
        "Interests",
        "Projects",
        "Preferences",
        "Goals",
        "Decisions",
    ]

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:

        if not value.strip():
            raise ValueError("Memory content cannot be empty or whitespace-only.")

        return value


class MemoryExtraction(BaseModel):
    model_config = {"extra": "forbid"}

    memories: list[Memory]


class ConflictResolution(BaseModel):
    model_config = {"extra": "forbid"}
    action: Literal["DUPLICATE", "UPDATE", "NEW"]

    memory_to_supersede: Memory | None = None
    new_memory: Memory | None = None

    @model_validator(mode="after")
    def validate_action(self) -> Self:
        if self.action == "DUPLICATE":
            if self.new_memory is not None or self.memory_to_supersede is not None:
                raise ValueError(
                    "DUPLICATE action cannot contain new_memory or memory_to_supersede."
                )

        elif self.action == "UPDATE":
            if self.memory_to_supersede is None or self.new_memory is None:
                raise ValueError(
                    "UPDATE action requires both memory_to_supersede and new_memory."
                )

        elif self.action == "NEW":
            if self.new_memory is None or self.memory_to_supersede is not None:
                raise ValueError(
                    "NEW action requires new_memory and cannot contain memory_to_supersede."
                )

        return self


class ConflictAnalysis(BaseModel):
    model_config = {"extra": "forbid"}
    action: Literal["DUPLICATE", "UPDATE", "NEW"]

    memory_to_supersede: str | None = None

    reason: str
