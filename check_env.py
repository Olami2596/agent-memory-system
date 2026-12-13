import os
import sys
from dotenv import load_dotenv

load_dotenv()

required_variables = [
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "AIRTABLE_API_KEY",
    "AIRTABLE_BASE_ID",
]

missing_variables = []

for variable in required_variables:
    value = os.getenv(variable)

    if value and value.strip():
        print(f"{variable}: Configured")
    else:
        print(f"{variable}: Missing")
        missing_variables.append(variable)

print("\nEnvironment Configuration Summary")

if missing_variables:
    print(
        f"Incomplete: {len(missing_variables)} "
        f"of {len(required_variables)} variables are missing."
    )
    sys.exit(1)

print("Complete: All environment variables are configured.")
sys.exit(0)
