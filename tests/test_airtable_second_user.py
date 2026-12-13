import os
import uuid
from datetime import datetime, timezone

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

# Access tables
users_table = base.table("Users")
memories_table = base.table("Memories")

# Generate a unique ID for the second user
second_user_id = str(uuid.uuid4())

current_timestamp = datetime.now(timezone.utc).isoformat()

# Create the second user
user_data = {
    "user_id": second_user_id,
    "name": "Jamie",
    "created_at": current_timestamp,
}

created_user = users_table.create(user_data)

print("Second user created successfully!")
print("User ID:", created_user["fields"]["user_id"])

# Create a memory for the second user
memory_data = {
    "memory_id": str(uuid.uuid4()),
    "user_id": second_user_id,
    "content": "User is learning JavaScript.",
    "category": "Skills",
    "status": "Current",
    "created_at": current_timestamp,
    "updated_at": current_timestamp,
}

created_memory = memories_table.create(memory_data)

print("\nSecond user's memory created successfully!")
print("Memory content:", created_memory["fields"]["content"])
print("Category:", created_memory["fields"]["category"])
print("Status:", created_memory["fields"]["status"])
