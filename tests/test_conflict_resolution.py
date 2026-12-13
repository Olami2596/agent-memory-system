from pydantic import ValidationError
from src.memory.schemas import ConflictResolution

# Sample memory objects
memory_a = {"content": "Alex is learning Python.", "category": "Skills"}

memory_b = {"content": "Alex is learning JavaScript.", "category": "Skills"}


def run_test(test_name, data, expected):
    try:
        ConflictResolution.model_validate(data)
        result = "Pass"
    except ValidationError:
        result = "Fail"

    status = "CORRECT" if result == expected else "INCORRECT"

    print(f"{test_name}: Expected {expected}, Got {result} - {status}")


# Test 1: DUPLICATE with both fields None
run_test(
    "Test 1 - DUPLICATE with both fields None",
    {"action": "DUPLICATE", "memory_to_supersede": None, "new_memory": None},
    "Pass",
)

# Test 2: DUPLICATE with new_memory populated
run_test(
    "Test 2 - DUPLICATE with new_memory populated",
    {"action": "DUPLICATE", "memory_to_supersede": None, "new_memory": memory_b},
    "Fail",
)

# Test 3: UPDATE with both memories populated
run_test(
    "Test 3 - UPDATE with both memories populated",
    {"action": "UPDATE", "memory_to_supersede": memory_a, "new_memory": memory_b},
    "Pass",
)

# Test 4: UPDATE with memory_to_supersede None
run_test(
    "Test 4 - UPDATE with memory_to_supersede None",
    {"action": "UPDATE", "memory_to_supersede": None, "new_memory": memory_b},
    "Fail",
)

# Test 5: NEW with new_memory populated
run_test(
    "Test 5 - NEW with new_memory populated",
    {"action": "NEW", "memory_to_supersede": None, "new_memory": memory_b},
    "Pass",
)

# Test 6: NEW with both memories populated
run_test(
    "Test 6 - NEW with both memories populated",
    {"action": "NEW", "memory_to_supersede": memory_a, "new_memory": memory_b},
    "Fail",
)
