"""
reranker_service.py — Qwen3-Reranker HTTP API

Usage:
    python3 reranker_service.py              # default: Qwen3-Reranker-0.6B on CPU
    RERANKER_MODEL=Qwen3-Reranker-4B python3 reranker_service.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = os.environ.get("RERANKER_MODEL", "Qwen3-Reranker-0.6B")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "Qwen", MODEL_NAME)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="ShanghaiTech RAG Reranker", version="1.0")
_model = None
_tokenizer = None

# ── Reranker scoring using yes/no logits ────────────────────────

INSTRUCTION = "Judge whether the document is relevant to the query. Output only \"yes\" or \"no\"."

def load_reranker():
    global _model, _tokenizer
    if _model is None:
        print(f"Loading reranker [{MODEL_NAME}] on {DEVICE}...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        _model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32, device_map=DEVICE)
        _model.eval()
        # Pre-compute yes/no token ids
        global YES_ID, NO_ID
        YES_ID = _tokenizer.convert_tokens_to_ids("yes")
        NO_ID = _tokenizer.convert_tokens_to_ids("no")
        print(f"  yes_id={YES_ID}, no_id={NO_ID}")
        print("Reranker loaded.")
    return _model, _tokenizer

def score_single(query: str, doc: str) -> float:
    """Score one query-doc pair. Returns 0-1 relevance score."""
    messages = [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": f"Query: {query}\nDocument: {doc}"},
    ]
    text = _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _tokenizer(text, return_tensors="pt", truncation=True, max_length=8192).to(DEVICE)
    with torch.no_grad():
        outputs = _model(**inputs)
        logits = outputs.logits[0, -1, :]  # last token logits
        yes_logit = logits[YES_ID].item()
        no_logit = logits[NO_ID].item()
        # softmax over [yes, no]
        score = torch.softmax(torch.tensor([yes_logit, no_logit]), dim=0)[0].item()
    return score

def rerank(query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
    """
    documents: list of {"text": ..., "title": ..., "url": ..., ...}
    Returns: top_k documents with "rerank_score" field added, sorted desc.
    """
    if not documents:
        return []
    # Score all pairs
    for doc in documents:
        doc["rerank_score"] = score_single(query, doc.get("text", ""))
    # Sort by rerank_score descending
    documents.sort(key=lambda d: d.get("rerank_score", 0), reverse=True)
    return documents[:top_k]


# ── API Models ──────────────────────────────────────────────────

class RerankRequest(BaseModel):
    query: str
    documents: list[dict]  # each dict must have at least "text" field
    top_k: int = 5

class RerankResponse(BaseModel):
    hits: list[dict]

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}

@app.post("/rerank", response_model=RerankResponse)
def rerank_api(req: RerankRequest):
    load_reranker()
    result = rerank(req.query, req.documents, req.top_k)
    return RerankResponse(hits=result)


# ── Main ────────────────────────────────────────────────────────

if __name__ == "__main__":
    load_reranker()
    uvicorn.run(app, host="0.0.0.0", port=8300)
