import os

from dotenv import load_dotenv
from pyairtable import Api

# Load environment variables
load_dotenv()

# Retrieve Airtable credentials
api_key = os.getenv("AIRTABLE_API_KEY")
base_id = os.getenv("AIRTABLE_BASE_ID")

if not api_key:
    raise ValueError("AIRTABLE_API_KEY is missing from .env")

if not base_id:
    raise ValueError("AIRTABLE_BASE_ID is missing from .env")

# Initialise Airtable API
api = Api(api_key)
base = api.base(base_id)
memories_table = base.table("Memories")

# Existing user IDs
alex_user_id = "7492e59d-8fe0-42a3-b548-10d2bbe4e76f"
second_user_id = "3b562bd4-ad3b-4718-9a1c-ed899c156787"

# Retrieve Alex's memories
alex_formula = f"{{user_id}} = '{alex_user_id}'"
alex_records = memories_table.all(formula=alex_formula)

print(f"Found {len(alex_records)} memories for Alex.\n")

for record in alex_records:
    fields = record["fields"]

    print("Memory Content:", fields.get("content"))
    print("Category:", fields.get("category"))
    print("Status:", fields.get("status"))

# Verify Alex only receives Alex's memories
assert len(alex_records) > 0

assert all(record["fields"].get("user_id") == alex_user_id for record in alex_records)

print("\nAlex's retrieval isolation verified!")

# Retrieve second user's memories
second_user_formula = f"{{user_id}} = '{second_user_id}'"
second_user_records = memories_table.all(formula=second_user_formula)

print(f"\nFound {len(second_user_records)} memories for the second user.\n")

for record in second_user_records:
    fields = record["fields"]

    print("Memory Content:", fields.get("content"))
    print("Category:", fields.get("category"))
    print("Status:", fields.get("status"))

# Verify second user receives their own memories
assert len(second_user_records) > 0

assert all(
    record["fields"].get("user_id") == second_user_id for record in second_user_records
)

# Verify neither user receives the other's records
assert all(record["fields"].get("user_id") != second_user_id for record in alex_records)

assert all(
    record["fields"].get("user_id") != alex_user_id for record in second_user_records
)

print("\nMulti-tenant isolation test passed!")
