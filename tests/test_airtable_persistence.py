import os

from dotenv import load_dotenv
from pyairtable import Api

# Load environment variables
load_dotenv()

# Retrieve Airtable credentials
api_key = os.getenv("AIRTABLE_API_KEY")
base_id = os.getenv("AIRTABLE_BASE_ID")

# Validate credentials
if not api_key:
    raise ValueError("AIRTABLE_API_KEY is missing from .env")

if not base_id:
    raise ValueError("AIRTABLE_BASE_ID is missing from .env")

# Initialise Airtable API
api = Api(api_key)

# Access existing base and Memories table
base = api.base(base_id)
memories_table = base.table("Memories")

# Reuse Alex's existing user ID
alex_user_id = "7492e59d-8fe0-42a3-b548-10d2bbe4e76f"

# Expected memory content
expected_content = "Alex is learning Python programming."

# Retrieve Alex's Python memory
formula = f"AND({{user_id}} = '{alex_user_id}', " f"{{content}} = '{expected_content}')"

records = memories_table.all(formula=formula)

# Verify that the memory exists
if not records:
    raise AssertionError("Alex's Python memory was not found in Airtable.")

# Identify the retrieved memory
memory = records[0]
fields = memory["fields"]

# Verify that the content is correct
actual_content = fields.get("content")

assert actual_content == expected_content, (
    f"Memory content mismatch. Expected: {expected_content}, " f"Got: {actual_content}"
)

# Verify the memory belongs to Alex
assert (
    fields.get("user_id") == alex_user_id
), "Retrieved memory does not belong to Alex."

# Display results
print("Persistent memory found!")
print("Memory content:", actual_content)
print("Memory status:", fields.get("status"))

print("\nPersistent storage verification passed!")