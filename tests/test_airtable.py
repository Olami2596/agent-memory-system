import os
from dotenv import load_dotenv
from pyairtable import Api

# Load environment variables
load_dotenv()

# Retrieve credentials
api_key = os.getenv("AIRTABLE_API_KEY")
base_id = os.getenv("AIRTABLE_BASE_ID")

# Validate credentials
if not api_key:
    raise ValueError("AIRTABLE_API_KEY is missing from your .env file")

if not base_id:
    raise ValueError("AIRTABLE_BASE_ID is missing from your .env file")

# Initialise Airtable client
api = Api(api_key)

# Connect to Airtable base
base = api.base(base_id)

# Retrieve table schema
tables = base.tables()

# Display results
print("Successfully connected to Airtable!")
print("\nTables found:")

for table in tables:
    print(f"- {table.name}")