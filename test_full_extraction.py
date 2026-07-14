import sys
import traceback
from dotenv import load_dotenv

load_dotenv()

if len(sys.argv) < 2:
    print("Usage: python test_full_extraction.py \"C:\\path\\to\\your\\lease.pdf\"")
    sys.exit(1)

pdf_path = sys.argv[1]

from src.pdf_parser import full_text_with_pages
from src.extractor import extract_lease, ExtractionError

print(f"Reading: {pdf_path}")
lease_text = full_text_with_pages(pdf_path)
print(f"Extracted text length: {len(lease_text)} characters (~{len(lease_text)//4} tokens estimated)")
print()
print("Attempting real extraction call (same as the app does)...")
print("-" * 50)

try:
    data = extract_lease(lease_text, filename=pdf_path)
    print("SUCCESS!")
    print(data)
except ExtractionError as e:
    print("FAILED with ExtractionError (the app's wrapped error):")
    print(f"  Message: {e}")
    print()
    print("Full traceback (the REAL underlying cause):")
    traceback.print_exc()
except Exception as e:
    print("FAILED with an unexpected error type:")
    print(f"  Error type: {type(e).__name__}")
    print(f"  Message: {e}")
    print()
    traceback.print_exc()