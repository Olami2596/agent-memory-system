import re


_USER_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


def validate_user_id(user_id: str) -> str:
    """Validate and normalize a user ID used to scope stored memories."""

    if not isinstance(user_id, str):
        raise TypeError("user_id must be a string.")

    normalized_user_id = user_id.strip()

    if not normalized_user_id:
        raise ValueError("user_id cannot be empty.")

    if not _USER_ID_PATTERN.fullmatch(normalized_user_id):
        raise ValueError(
            "user_id must contain only letters, numbers, underscores, "
            "and hyphens, with a maximum length of 64 characters."
        )

    return normalized_user_id
