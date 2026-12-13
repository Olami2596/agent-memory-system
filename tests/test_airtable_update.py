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

# Retrieve Alex's Python memory
formula = (
    f"AND({{user_id}} = '{alex_user_id}', "
    "{content} = 'Alex is learning Python programming.')"
)

records = memories_table.all(formula=formula)

# Ensure the expected memory exists
if not records:
    raise ValueError("Alex's Python memory was not found.")

# Identify the Airtable record ID
python_memory = records[0]
record_id = python_memory["id"]

print("Python memory found!")
print("Airtable Record ID:", record_id)
print("Memory content:", python_memory["fields"].get("content"))
print("Previous status:", python_memory["fields"].get("status"))

# Update only the status field
memories_table.update(record_id, {"status": "Superseded"})

# Retrieve the updated record
updated_record = memories_table.get(record_id)

print("\nMemory updated successfully!")
print("Updated status:", updated_record["fields"].get("status"))
print("Memory content:", updated_record["fields"].get("content"))
