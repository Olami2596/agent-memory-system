import os
from dotenv import load_dotenv
from pyairtable import Api

# Load environment variables
load_dotenv()

# Retrieve Airtable credentials
api_key = os.getenv("AIRTABLE_API_KEY")
base_id = os.getenv("AIRTABLE_BASE_ID")


# Validate configuration
if not api_key:
    raise ValueError("AIRTABLE_API_KEY is missing from .env")

if not base_id:
    raise ValueError("AIRTABLE_BASE_ID is missing from .env")


# Initialise Airtable API client
api = Api(api_key)

# Access existing Airtable base
base = api.base(base_id)

# Retrieve base schema
schema = base.schema()


# Display schema information
print("Connected to Airtable successfully!\n")

for table in schema.tables:

    print(f"Table: {table.name}")
    print("-" * 30)

    for field in table.fields:
        print(f"{field.name}: {field.type}")

    print()
