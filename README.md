# Lease Abstraction Chatbot

A Python/Streamlit app that extracts structured data from commercial lease PDFs
using a Hugging Face model, lets you review/edit the results, answer questions about a specific
lease (RAG chatbot), tracks critical dates across your whole portfolio, and checks
extraction accuracy against a manually-verified reference.

## What it does
1. **Upload & Extract** — upload a lease PDF, it's parsed section-by-section and
   sent to a Hugging Face model to extract: Property, Parties, Term, Rent Schedule, Escalations,
   CAM, Renewal Options, Termination Rights, Insurance, Default, Critical Dates,
   and an automatic Risk Summary. Long leases are automatically split into
   page/section-aware batches and extracted in multiple passes, then merged
   (see "Chunked extraction" below), instead of relying on a single call that
   can drop fields on longer documents. Previously stored leases can also be
   deleted from here.
2. **Review Abstraction** — an editable form showing every extracted field, plus
   automatic risk flags from rule-based cross-checks (e.g. commencement date after
   expiration date, missing renewal deadlines, uncapped CAM). Requires explicitly
   selecting a lease from the dropdown — no data is shown until you pick one.
3. **Ask This Lease** — a chatbot scoped to ONE lease at a time, grounded in the
   actual document text (RAG), always citing the page/section it answered from.
4. **Critical Dates Dashboard** — critical dates across your uploaded leases,
   sorted by urgency (red = within 30 days, yellow = within 90, blue = within 180).
   You can choose which stored leases to include via a multiselect, so old or
   unrelated leases don't get mixed into the current view.
5. **Evaluate Accuracy** — pick a lease you've already extracted, upload your own
   manually-filled reference JSON for that same lease, and see exactly which
   fields matched, mismatched, or were missed entirely — including a
   downloadable blank reference template.

## Setup

```bash
cd lease_abstraction_bot
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and paste in your real HF_API_TOKEN
```

Get a free token at https://huggingface.co/settings/tokens (read access is enough).
Note: some models (e.g. Llama) are "gated" — visit the model's page on huggingface.co
and accept its license with your account before your token can call it.

## Run

```bash
python -m streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

## Important notes

### Scanned (image-only) PDFs
`src/pdf_parser.py` handles digital/text-based PDFs out of the box. If a page has
almost no extractable text, it's flagged as likely-scanned and skipped, with a
`TODO: OCR` marker in the code showing exactly where to plug in an OCR engine
(Tesseract, or a cloud OCR API of your choice) to support scanned leases.

### Hugging Face Inference API quota/billing
This app calls the Hugging Face Inference API. If you see a rate-limit or
quota/credit error:
- Check your plan and usage at huggingface.co/settings/billing
- The app catches this error and shows you a clear message instead of crashing
- Larger/gated models may need a Pro/Enterprise HF plan or a dedicated Inference
  Endpoint rather than the free-tier Inference API
- To spend less quota while testing: avoid re-running extraction on the same
  lease repeatedly — once it's extracted and saved to the database, you don't
  need to re-extract unless the source document changed

### Chunked extraction for long leases
`src/extractor.py` uses a map-reduce strategy for longer documents instead of
one giant model call:
- Leases under roughly 4,000 estimated tokens (`EXTRACTION_SINGLE_PASS_TOKEN_THRESHOLD`
  in `.env`) are extracted in a single call, same as before.
- Longer leases are split into batches (page/section-aware, using the parsed
  chunks from `pdf_parser.py`), each kept under a token budget
  (`EXTRACTION_CHUNK_TOKEN_BUDGET` in `.env`, default ~3,000). Each batch is
  extracted independently, with the model told it's only seeing a partial
  excerpt and should leave fields blank rather than guess.
- Results are merged: text fields keep the first non-empty value found across
  batches, with disagreements between batches recorded as a `risk_summary`
  flag rather than silently overwritten; list fields (rent schedule, renewal
  options, termination rights, critical dates, risk flags) are combined and
  de-duplicated.
- If an individual batch's API call fails, it's skipped rather than failing
  the whole extraction, and a flag notes that some sections may be
  under-extracted.

### A note on accuracy vs. Claude
Open-source models are generally less reliable than Claude at two things this
app depends on: (1) returning clean, valid JSON on the first try, and (2)
catching subtle legal nuance in complex clauses. `extractor.py` includes a
best-effort JSON-repair step to handle the first issue, but for (2), consider
testing with the Evaluate Accuracy tab (Section 6.5 in the PRD) before trusting
extraction results on real leases -- accuracy varies significantly by model
choice and lease complexity.

### Model tiers used
- **Extraction** (`EXTRACTION_MODEL` in `.env`, default `mistralai/Mixtral-8x7B-Instruct-v0.1`)
  — used for the complex structured extraction, since accuracy matters most here.
  Swap for a larger model (e.g. a 70B-class Llama model) if accuracy testing shows
  it's needed, keeping in mind larger models may require a paid HF plan.
- **Chatbot** (`CHATBOT_MODEL` in `.env`, default `meta-llama/Llama-3.1-8B-Instruct`)
  — a smaller/faster model, since Q&A on already-retrieved chunks is a simpler task.
  You can change either in `.env` without touching code.
- Both draw from the same Chroma-based local embedding step (unrelated to either
  model above) for the chatbot's retrieval -- this runs locally and is unaffected
  by which HF model you choose.

### Data storage
- Structured lease data: SQLite, at `data/leases.db`
- Chatbot vector index: local Chroma DB, at `data/chroma/`
- Both are created automatically on first run. Delete the `data/` folder to reset
  everything.

## Project structure
```
lease_abstraction_bot/
├── app.py                   # Streamlit app (all 5 tabs)
├── evaluate.py              # Compares a reference JSON against a stored abstraction
├── requirements.txt
├── .env.example
├── src/
│   ├── schema.py            # Pydantic schema for the abstraction
│   ├── pdf_parser.py        # PDF -> text chunks with page numbers
│   ├── extractor.py         # Calls Hugging Face model, returns structured JSON
│   │                        # (single-pass or chunked map-reduce depending on length)
│   ├── validator.py         # Rule-based cross-field consistency checks
│   ├── database.py          # SQLite storage (save/get/list/delete leases)
│   ├── rag_chatbot.py       # RAG chatbot (Chroma + Hugging Face model)
│   └── critical_dates.py    # Critical dates aggregation, optionally scoped to
│                            # a chosen subset of leases
└── data/                    # created automatically (db + vector store)
```

## Extending it
- **Few-shot accuracy boost**: add 2-3 example lease clauses + correct JSON output
  into the `SYSTEM_PROMPT` in `extractor.py` to improve extraction accuracy.
- **Amendment handling**: not yet implemented. To add it, tag an uploaded doc as
  "amendment to lease X" in the UI, then merge fields with amendment values taking
  precedence over the original (keep both visible, don't delete the original).
- **OCR for scanned pages**: not yet implemented — see the "Scanned (image-only)
  PDFs" note above for where to plug it in.
- **Source-of-field provenance in the Review tab**: `schema.py` already defines a
  `SourcedValue` model (value + page + section) but it isn't wired into the
  extractor or Review UI yet — the RAG chatbot's page-citation pattern would be a
  good template to follow here.
- **Automated tests**: `test_full_extraction.py` is a manual CLI smoke test, not
  an automated suite. `validator.py` and `critical_dates.py` are pure functions
  and would be cheap to cover with real unit tests.