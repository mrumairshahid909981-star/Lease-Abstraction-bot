"""
Extraction engine: sends lease text to a Hugging Face model and gets back
structured JSON matching the schema in schema.py.

EXTRACTION STRATEGY
--------------------
Short leases (below EXTRACTION_SINGLE_PASS_TOKEN_THRESHOLD, ~4000 tokens by
default) are sent to the model in one call, same as before.

Longer leases use a map-reduce strategy instead of one giant call:
  1. The document is split into batches (page/section-aware if LeaseChunk
     objects from pdf_parser are provided, otherwise split on the
     "--- PAGE N ---" markers), each batch kept under a token budget
     (EXTRACTION_CHUNK_TOKEN_BUDGET).
  2. Each batch is extracted independently, with the model told it's only
     seeing a partial excerpt and should leave anything it can't find at its
     default value rather than guessing.
  3. Results are merged: scalar fields take the first non-empty value found
     and flag a "conflict" risk entry if two batches disagree; list fields
     (rent schedule, renewal options, critical dates, etc.) are concatenated
     and de-duplicated.
  4. If an individual batch call fails, it's skipped rather than failing the
     whole extraction, and a high-severity risk flag records that some
     sections may be under-extracted.
"""
import json
import os
import re

from huggingface_hub import InferenceClient
from huggingface_hub.utils import HfHubHTTPError

from src.schema import LeaseAbstraction

DEFAULT_EXTRACTION_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SINGLE_PASS_TOKEN_THRESHOLD = int(os.environ.get("EXTRACTION_SINGLE_PASS_TOKEN_THRESHOLD", "4000"))
CHUNK_TOKEN_BUDGET = int(os.environ.get("EXTRACTION_CHUNK_TOKEN_BUDGET", "3000"))

SYSTEM_PROMPT = """You are a commercial lease abstraction expert. You will be given the
full text of a commercial lease (with page markers like "--- PAGE 3 ---"). Extract the
requested fields into the JSON schema provided. Rules:

- Only use information actually present in the lease text. Never invent values.
- If a field is not present or not determinable, leave it as an empty string ("") or
  empty list, do not guess.
- For every rent period, renewal option, termination right, and critical date, be as
  precise as possible with dates and dollar amounts exactly as stated.
- For critical_dates, include AT MINIMUM: commencement date, expiration date, every
  renewal option notice deadline, and every termination option deadline.
- For risk_summary, flag anything unusual: one-sided indemnities, uncapped CAM,
  co-tenancy clauses, exclusivity clauses, ambiguous language, or missing standard
  clauses. Assign severity low/medium/high.

DISAMBIGUATION -- leases often mention multiple addresses, dates, and parties. Do not
confuse them:
- "property.address" means ONLY the address of the leased PREMISES itself (the space
  being rented) -- usually found in Article 1 ("Premises") or the preamble. It is NOT
  the landlord's notice/billing address, NOT the tenant's headquarters/mailing address,
  and NOT the property management company's address, even if those appear nearby.
- "parties.landlord" and "parties.tenant_legal_name" are the exact legal entity NAMES
  (e.g. "Acme Holdings LLC"), not their addresses.
- If the lease lists a separate "Notice Address" for either party that differs from
  their main address, that notice address does NOT belong in property.address.
- "term.commencement_date" is when the LEASE TERM starts (rent begins accruing per
  Article/Section on Term), which may differ from the lease EXECUTION/SIGNING date --
  do not confuse these two dates.
- When multiple square footage figures appear (e.g. rentable vs. usable), use the
  figure explicitly tied to the Premises definition, and prefer "rentable square feet"
  if both are given and the schema doesn't distinguish them.

Respond with ONLY valid JSON matching the schema. No preamble, no markdown fences,
no commentary, no text before or after the JSON object.
"""

PARTIAL_EXCERPT_NOTE = """

IMPORTANT -- PARTIAL EXCERPT: You are being shown only ONE EXCERPT of a longer
lease, not the full document. Only fill in fields you have direct evidence for
in THIS excerpt. Leave every other field at its default empty value ("" or [])
-- do not guess based on what a "typical" lease usually contains. A separate
pass will merge your output with results from the other excerpts.
"""

FLAT_SECTIONS = ["property", "parties", "term", "escalations", "cam", "default"]
LIST_SECTIONS = ["rent_schedule", "renewal_options", "termination_rights",
                  "critical_dates", "risk_summary"]

_PAGE_MARKER_SPLIT_RE = re.compile(r"(?=--- PAGE \d+ ---)")


class ExtractionError(Exception):
    pass


def _get_client() -> InferenceClient:
    model = os.environ.get("EXTRACTION_MODEL", DEFAULT_EXTRACTION_MODEL)
    token = os.environ.get("HF_EXTRACTION_API_TOKEN") or os.environ.get("HF_API_TOKEN")
    if not token:
        raise ExtractionError(
            "No Hugging Face token found for extraction. Set HF_EXTRACTION_API_TOKEN or "
            "HF_API_TOKEN in your .env file."
        )
    return InferenceClient(model=model, token=token)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _extract_json_block(raw_text: str) -> str:
    cleaned = re.sub(r"^```(json)?|```$", "", raw_text.strip(), flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        return match.group(0)
    return cleaned


def _call_model(system_prompt: str, user_prompt: str, max_tokens: int) -> dict:
    model = os.environ.get("EXTRACTION_MODEL", DEFAULT_EXTRACTION_MODEL)
    client = _get_client()

    try:
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.1,
        )
    except HfHubHTTPError as e:
        msg = str(e).lower()
        if "rate limit" in msg or "429" in msg:
            raise ExtractionError(
                "Rate limit hit on the Hugging Face Inference API -- wait a minute and retry."
            ) from e
        if "loading" in msg or "503" in msg:
            raise ExtractionError(
                "The model is still loading on Hugging Face's servers (common for larger "
                "models on first use) -- wait 20-30 seconds and retry."
            ) from e
        if "credit" in msg or "quota" in msg or "402" in msg:
            raise ExtractionError(
                "Hugging Face account is out of Inference API credit/quota. Check your "
                "plan at huggingface.co/settings/billing, then retry."
            ) from e
        if "gated" in msg or "403" in msg:
            raise ExtractionError(
                f"Access denied for model '{model}'. This model may be gated -- "
                f"visit its page on huggingface.co and accept the license with your account, "
                f"then retry."
            ) from e
        raise ExtractionError(f"Hugging Face API error: {e}") from e
    except Exception as e:
        raise ExtractionError(f"Could not reach Hugging Face Inference API: {e}") from e

    raw_text = response.choices[0].message.content or ""
    json_block = _extract_json_block(raw_text)

    try:
        return json.loads(json_block)
    except json.JSONDecodeError as e:
        raise ExtractionError(
            f"Model did not return valid JSON (this happens more often with open models "
            f"than with Claude -- consider a larger/more instruction-tuned model). Raw "
            f"response started with: {raw_text[:300]}"
        ) from e


def _extract_single_pass(lease_text: str) -> dict:
    schema_example = json.dumps(LeaseAbstraction.to_extraction_json_schema(), indent=2)
    user_prompt = f"""Here is the target JSON schema (fill in real values, keep the same
structure and keys):

{schema_example}

Here is the lease text to extract from:

{lease_text}
"""
    return _call_model(SYSTEM_PROMPT, user_prompt, max_tokens=4000)


def _extract_batch(batch_text: str) -> dict:
    schema_example = json.dumps(LeaseAbstraction.to_extraction_json_schema(), indent=2)
    user_prompt = f"""Here is the target JSON schema (fill in real values, keep the same
structure and keys):

{schema_example}

Here is ONE EXCERPT of the lease to extract from (not the whole document):

{batch_text}
"""
    return _call_model(SYSTEM_PROMPT + PARTIAL_EXCERPT_NOTE, user_prompt, max_tokens=2000)


def _split_text_into_pseudo_chunks(lease_text: str) -> list[str]:
    parts = [p for p in _PAGE_MARKER_SPLIT_RE.split(lease_text) if p.strip()]
    return parts or [lease_text]


def _batch_text_blocks(blocks: list[str], token_budget: int) -> list[str]:
    batches = []
    current: list[str] = []
    current_tokens = 0

    for block in blocks:
        block_tokens = _estimate_tokens(block)
        if current and current_tokens + block_tokens > token_budget:
            batches.append("\n\n".join(current))
            current = []
            current_tokens = 0
        current.append(block)
        current_tokens += block_tokens

    if current:
        batches.append("\n\n".join(current))

    return batches


def _merge_flat_section(section_name: str, results: list[dict], conflicts: list[dict]) -> dict:
    merged: dict = {}
    for result in results:
        section = result.get(section_name) or {}
        if not isinstance(section, dict):
            continue
        for key, value in section.items():
            if not isinstance(value, str):
                continue
            value = value.strip()
            if not value:
                continue
            if not merged.get(key):
                merged[key] = value
            elif merged[key] != value:
                conflicts.append({
                    "flag": f"Conflicting values extracted for {section_name}.{key}: "
                            f"'{merged[key]}' vs '{value}' -- verify manually.",
                    "severity": "medium",
                    "clause_reference": section_name,
                })
    return merged


def _merge_insurance(results: list[dict], conflicts: list[dict]) -> dict:
    merged = {"minimum_limits": "", "additional_insured": ""}
    coverage: list[str] = []
    seen_coverage = set()

    for result in results:
        insurance = result.get("insurance") or {}
        if not isinstance(insurance, dict):
            continue
        for field in ("minimum_limits", "additional_insured"):
            value = (insurance.get(field) or "").strip()
            if not value:
                continue
            if not merged[field]:
                merged[field] = value
            elif merged[field] != value:
                conflicts.append({
                    "flag": f"Conflicting values extracted for insurance.{field}: "
                            f"'{merged[field]}' vs '{value}' -- verify manually.",
                    "severity": "medium",
                    "clause_reference": "insurance",
                })
        for coverage_item in insurance.get("required_coverage", []) or []:
            normalized = str(coverage_item).strip()
            if normalized and normalized.lower() not in seen_coverage:
                seen_coverage.add(normalized.lower())
                coverage.append(normalized)

    merged["required_coverage"] = coverage
    return merged


def _dedupe_list_items(items: list) -> list:
    seen = set()
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if not any(str(v).strip() for v in item.values()):
            continue
        key = tuple(sorted((k, str(v).strip().lower()) for k, v in item.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _merge_partial_extractions(results: list[dict]) -> dict:
    conflicts: list[dict] = []
    merged: dict = {}

    for section_name in FLAT_SECTIONS:
        merged[section_name] = _merge_flat_section(section_name, results, conflicts)

    merged["insurance"] = _merge_insurance(results, conflicts)

    for section_name in LIST_SECTIONS:
        items = []
        for result in results:
            items.extend(result.get(section_name) or [])
        merged[section_name] = _dedupe_list_items(items)

    merged["risk_summary"] = _dedupe_list_items(merged["risk_summary"] + conflicts)

    return merged


def extract_lease(lease_text: str, filename: str = "", chunks: list | None = None) -> dict:
    """
    Extracts a structured lease abstraction from lease_text.

    Short leases go through a single model call. Longer leases (above
    EXTRACTION_SINGLE_PASS_TOKEN_THRESHOLD estimated tokens) are split into
    batches and extracted with map-reduce -- see module docstring.

    `chunks`, if provided, should be the list[LeaseChunk] from
    pdf_parser.extract_chunks() for the same document -- gives cleaner,
    section-aware batch boundaries. If omitted, lease_text is split on its
    "--- PAGE N ---" markers instead.
    """
    total_tokens = _estimate_tokens(lease_text)

    if total_tokens <= SINGLE_PASS_TOKEN_THRESHOLD:
        data = _extract_single_pass(lease_text)
        data["source_filename"] = filename
        return data

    if chunks:
        blocks = [f"--- PAGE {c.page} (Section: {c.section_title}) ---\n{c.text}" for c in chunks]
    else:
        blocks = _split_text_into_pseudo_chunks(lease_text)

    batches = _batch_text_blocks(blocks, CHUNK_TOKEN_BUDGET)

    partial_results = []
    batch_errors = []
    for i, batch_text in enumerate(batches):
        try:
            partial_results.append(_extract_batch(batch_text))
        except ExtractionError as e:
            batch_errors.append(f"batch {i + 1}/{len(batches)}: {e}")

    if not partial_results:
        raise ExtractionError(
            "All extraction batches failed:\n" + "\n".join(batch_errors)
        )

    data = _merge_partial_extractions(partial_results)

    if batch_errors:
        data["risk_summary"].append({
            "flag": f"{len(batch_errors)} of {len(batches)} extraction batch(es) failed and "
                    f"were skipped -- some sections of this lease may be under-extracted. "
                    f"Details: {' | '.join(batch_errors)}",
            "severity": "high",
            "clause_reference": "Extraction Process",
        })

    data["source_filename"] = filename
    return data