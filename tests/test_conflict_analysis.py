from src.memory.schemas import ConflictAnalysis

# Test 1: DUPLICATE
duplicate = ConflictAnalysis.model_validate(
    {
        "action": "DUPLICATE",
        "memory_to_supersede": None,
        "reason": "The new memory expresses the same fact as an existing memory.",
    }
)

print("Test 1 - DUPLICATE: PASS")


# Test 2: UPDATE
update = ConflictAnalysis.model_validate(
    {
        "action": "UPDATE",
        "memory_to_supersede": "Alex is learning Python.",
        "reason": "The new memory explicitly indicates that Alex has switched to JavaScript.",
    }
)

print("Test 2 - UPDATE: PASS")


# Test 3: NEW
new = ConflictAnalysis.model_validate(
    {
        "action": "NEW",
        "memory_to_supersede": None,
        "reason": "This introduces information unrelated to existing memories.",
    }
)

print("Test 3 - NEW: PASS")
