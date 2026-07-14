
import os
import traceback
from dotenv import load_dotenv

load_dotenv()

token = os.environ.get("HF_EXTRACTION_API_TOKEN") or os.environ.get("HF_API_TOKEN")
model = os.environ.get("EXTRACTION_MODEL", "Qwen/Qwen2.5-7B-Instruct")

print(f"Using model: {model}")
print(f"Token found: {'YES' if token else 'NO'}")
if token:
    print(f"Token starts with: {token[:8]}...")
print()
print("Attempting a real API call...")
print("-" * 50)

try:
    from huggingface_hub import InferenceClient
    client = InferenceClient(model=model, token=token)
    response = client.chat_completion(
        messages=[{"role": "user", "content": "Say hello in one word."}],
        max_tokens=20,
    )
    print("SUCCESS!")
    print("Response:", response.choices[0].message.content)
except Exception as e:
    print("FAILED. Full error details below:")
    print()
    print(f"Error type: {type(e).__name__}")
    print(f"Error message: {e}")
    print()
    print("Full traceback:")
    traceback.print_exc()