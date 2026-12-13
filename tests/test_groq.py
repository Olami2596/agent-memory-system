import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Retrieve API key
api_key = os.getenv("GROQ_API_KEY")

# Check if API key exists
if not api_key:
    raise ValueError("GROQ_API_KEY is missing from your .env file")

# Initialise Groq client
client = Groq(api_key=api_key)

# Send chat completion request
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": "Reply with: Groq connection successful!"
        }
    ]
)

# Display response
print(response.choices[0].message.content)