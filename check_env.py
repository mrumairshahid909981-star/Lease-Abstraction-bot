
import os
from dotenv import load_dotenv

load_dotenv()

print("Looking for .env in this folder:", os.getcwd())
print()

extraction = os.environ.get("HF_EXTRACTION_API_TOKEN")
chatbot = os.environ.get("HF_CHATBOT_API_TOKEN")
shared = os.environ.get("HF_API_TOKEN")

def show(name, value):
    if value:
        print(f"{name}: FOUND (starts with {value[:8]}...)")
    else:
        print(f"{name}: NOT FOUND (empty)")

show("HF_EXTRACTION_API_TOKEN", extraction)
show("HF_CHATBOT_API_TOKEN", chatbot)
show("HF_API_TOKEN", shared)

print()
if not extraction and not chatbot and not shared:
    print("RESULT: No tokens found at all. Your .env file is likely missing a real")
    print("value after the '=' sign, is in the wrong folder, or is missing entirely.")
    print("Check that a file literally named '.env' (not '.env.example') sits in")
    print("this same folder, next to app.py, and that a real token is pasted in")
    print("after HF_API_TOKEN=")
else:
    print("RESULT: At least one token was found successfully.")
