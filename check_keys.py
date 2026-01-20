import os
from dotenv import load_dotenv

load_dotenv()

p_key = os.getenv("PINECONE_API_KEY")
o_key = os.getenv("OPENAI_API_KEY")

print(f"Pinecone Key Loaded: {bool(p_key)}")
if p_key:
    print(f"Pinecone Key starts with: {p_key[:7]}...")
print(f"OpenAI Key Loaded: {bool(o_key)}")