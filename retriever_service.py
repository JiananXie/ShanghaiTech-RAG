"""
retriever_service.py — Local Retrieval API

Start with:
    python retriever_service.py

Endpoints:
    GET  /health          → {"status": "ok", "vectors": 410369}
    POST /search          → {"hits": [...]}
        body: {"query": "...", "top_k": 5}
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from retrieval1 import load_index, Hit, _selected as EMBED_MODEL_NAME

# ── Globals (loaded once at startup) ────────────────────────────
app = FastAPI(title="ShanghaiTech RAG Retriever", version="1.0")
_retriever = None


def get_retriever():
    global _retriever
    if _retriever is None:
        print(f"Loading FAISS index + embedding model [{EMBED_MODEL_NAME}]...")
        _retriever = load_index()
    return _retriever


# ── Schemas ─────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class HitResponse(BaseModel):
    chunk_id: int
    text: str
    title: str
    url: str
    score: float
    category: str = ""
    document_id: int = 0

    @staticmethod
    def from_hit(h: Hit) -> "HitResponse":
        return HitResponse(
            chunk_id=h.chunk_id, text=h.text,
            title=h.title, url=h.url, score=round(h.score, 4),
            category=h.category, document_id=h.document_id,
        )


class SearchResponse(BaseModel):
    hits: list[HitResponse]


# ── Endpoints ───────────────────────────────────────────────────
@app.get("/health")
def health():
    r = get_retriever()
    return {"status": "ok", "model": EMBED_MODEL_NAME, "vectors": r.store.index.ntotal}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    r = get_retriever()
    hits = r.retrieve(req.query, top_k=req.top_k)
    return SearchResponse(hits=[HitResponse.from_hit(h) for h in hits])


# ── Main ────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Pre-load on startup
    get_retriever()
    uvicorn.run(app, host="0.0.0.0", port=8100)
