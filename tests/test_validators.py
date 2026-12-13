import pytest

from src.memory.validators import validate_user_id


@pytest.mark.parametrize("user_id", ["alex-123", "alex_123", "alex123"])
def test_valid_user_ids_are_accepted(user_id):
    assert validate_user_id(user_id) == user_id


def test_user_id_is_normalized_by_stripping_surrounding_whitespace():
    assert validate_user_id(" alex-123 ") == "alex-123"


@pytest.mark.parametrize("user_id", ["", "   "])
def test_empty_or_whitespace_user_ids_are_rejected(user_id):
    with pytest.raises(ValueError, match="user_id cannot be empty"):
        validate_user_id(user_id)


@pytest.mark.parametrize("user_id", ["alex@123", "alex 123", "alex/123", "alex.123"])
def test_user_ids_with_unsupported_characters_are_rejected(user_id):
    with pytest.raises(ValueError, match="only letters, numbers"):
        validate_user_id(user_id)


def test_user_id_longer_than_64_characters_is_rejected():
    with pytest.raises(ValueError, match="maximum length of 64"):
        validate_user_id("a" * 65)


def test_non_string_user_id_is_rejected():
    with pytest.raises(TypeError, match="user_id must be a string"):
        validate_user_id(123)
