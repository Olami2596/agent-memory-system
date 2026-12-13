import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Retrieve API key
api_key = os.getenv("GEMINI_API_KEY")

# Check whether API key exists
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing from your .env file")

# Create Gemini client
client = genai.Client(api_key=api_key)

# Send request
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Reply with: Gemini connection successful!"
)

# Display response
print(response.text)