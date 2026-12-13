import pytest
from pydantic_core import ValidationError
from src.memory.schemas import Memory


@pytest.mark.parametrize("content", ["", " ", "   ", "\n\t"])
def test_memory_rejects_empty_or_whitespace_content(content):
    with pytest.raises(ValidationError):
        Memory(content=content, category="Skills")