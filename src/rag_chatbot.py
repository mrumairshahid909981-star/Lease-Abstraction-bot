import os

from huggingface_hub import InferenceClient
from huggingface_hub.utils import HfHubHTTPError
import chromadb
from chromadb.utils import embedding_functions

from src.pdf_parser import LeaseChunk

DEFAULT_CHATBOT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

_chroma_client = chromadb.PersistentClient(
    path=os.path.join(os.path.dirname(__file__), "..", "data", "chroma")
)

# Default embedding function (local, no extra API calls/cost)
_embed_fn = embedding_functions.DefaultEmbeddingFunction()


def index_lease(lease_id: str, chunks: list[LeaseChunk]):
    """Embed and store this lease's chunks under a collection named by lease_id."""
    collection = _chroma_client.get_or_create_collection(
        name=f"lease_{lease_id}", embedding_function=_embed_fn
    )
    # Clear any existing entries for a clean re-index
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    ids = [f"{lease_id}_{i}" for i in range(len(chunks))]
    documents = [c.text for c in chunks]
    metadatas = [{"page": c.page, "section": c.section_title} for c in chunks]

    if documents:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)


def _retrieve(lease_id: str, question: str, top_k: int = 4):
    collection = _chroma_client.get_or_create_collection(
        name=f"lease_{lease_id}", embedding_function=_embed_fn
    )
    if collection.count() == 0:
        return []
    results = collection.query(query_texts=[question], n_results=min(top_k, collection.count()))
    hits = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        hits.append({"text": doc, "page": meta.get("page"), "section": meta.get("section")})
    return hits


def answer_question(lease_id: str, question: str, api_token: str) -> dict:
    """
    Returns {"answer": str, "sources": [{"page":.., "section":..}]}
    Answer is grounded only in retrieved chunks; always cites page/section.
    """
    hits = _retrieve(lease_id, question)

    if not hits:
        return {
            "answer": "I don't have this lease indexed yet, or found no relevant "
                      "section for that question. Try re-uploading/re-indexing the lease.",
            "sources": [],
        }

    context_blocks = "\n\n".join(
        f"[Page {h['page']}, Section: {h['section']}]\n{h['text']}" for h in hits
    )

    system_prompt = """You answer questions about a commercial lease using ONLY the
provided excerpts. If the excerpts don't contain the answer, say so clearly rather
than guessing. Always mention which page(s) your answer comes from."""

    model = os.environ.get("CHATBOT_MODEL", DEFAULT_CHATBOT_MODEL)
    client = InferenceClient(model=model, token=api_token)
    try:
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Lease excerpts:\n\n{context_blocks}\n\nQuestion: {question}"},
            ],
            max_tokens=600,
            temperature=0.2,
        )
        answer_text = response.choices[0].message.content or "(empty response from model)"
    except HfHubHTTPError as e:
        msg = str(e).lower()
        if "rate limit" in msg or "429" in msg:
            answer_text = "Can't answer right now -- rate limit hit on the Hugging Face " \
                           "Inference API. Wait a minute and try again."
        elif "loading" in msg or "503" in msg:
            answer_text = "The chatbot model is still loading on Hugging Face's servers -- " \
                           "wait 20-30 seconds and try again."
        elif "credit" in msg or "quota" in msg or "402" in msg:
            answer_text = "Can't answer right now -- Hugging Face account is out of " \
                           "Inference API credit/quota. Check your plan and try again."
        elif "gated" in msg or "403" in msg:
            answer_text = f"Access denied for model '{model}'. This model may be " \
                           f"gated -- accept its license on huggingface.co with your account."
        else:
            answer_text = f"Hugging Face API error: {e}"
    except Exception as e:
        answer_text = f"Could not reach Hugging Face Inference API: {e}"

    return {
        "answer": answer_text,
        "sources": [{"page": h["page"], "section": h["section"]} for h in hits],
    }