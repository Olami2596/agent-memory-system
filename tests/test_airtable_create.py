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


# Validate credentials
if not api_key:
    raise ValueError("AIRTABLE_API_KEY is missing from .env")

if not base_id:
    raise ValueError("AIRTABLE_BASE_ID is missing from .env")


# Initialise Airtable API client
api = Api(api_key)

# Access existing Airtable base
base = api.base(base_id)

# Access Memories table
memories_table = base.table("Memories")


# Reuse Alex's existing user ID
user_id = "7492e59d-8fe0-42a3-b548-10d2bbe4e76f"


# Generate unique memory ID
memory_id = str(uuid.uuid4())

# Generate current UTC timestamp
current_timestamp = datetime.now(timezone.utc).isoformat()


# Prepare memory data
memory_data = {
    "memory_id": memory_id,
    "user_id": user_id,
    "content": "Alex is learning Python programming.",
    "category": "Personal Information",
    "status": "Current",
    "created_at": current_timestamp,
    "updated_at": current_timestamp
}

# Create memory record in Airtable
created_record = memories_table.create(memory_data)


# Display created record information
print("Memory created successfully!")
print("Airtable Record ID:", created_record["id"])
print("Memory ID:", created_record["fields"]["memory_id"])
print("Memory content:", created_record["fields"]["content"])
print("Associated User ID:", created_record["fields"]["user_id"])
