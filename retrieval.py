"""
retrieval.py — Embedding, FAISS vector store, and retrieval for ShanghaiTech RAG.

Pure retrieval only — no LLM.  Designed to be wrapped by retriever_service.py.

Usage:
    # Build index with default model (bge-large-zh-v1.5)
    python retrieval.py build

    # Build index with Qwen3-Embedding-4B (punctuation-robust)
    EMBED_MODEL=qwen3-4b python retrieval.py build

    from retrieval import load_index
    r = load_index()
    hits = r.retrieve("上海科技大学有几个学院？", top_k=5)
"""
import os, sys, json
import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass

# ═══════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
FINAL_CHUNKS = os.path.join(PROJECT_ROOT, "knowledge_base", "chunks.jsonl")
INDEX_ROOT = os.path.join(PROJECT_ROOT, "knowledge_base", "index")
os.makedirs(INDEX_ROOT, exist_ok=True)

BATCH_SIZE = 64  # GPU-friendly: H20 has 96GB VRAM, use larger batches

# FAISS IVF params
IVF_NLIST = 4096      # sqrt(N) for 410K, rounded to power-of-2
IVF_NPROBE = 32       # search-time probe count


# ═══════════════════════════════════════════════════════════════
# Embedding model presets
# ═══════════════════════════════════════════════════════════════

# Each preset: name → (model_path, dim, query_prefix, doc_prefix, normalize)
# - query_prefix: prepended to query text before encoding
# - doc_prefix:   prepended to document text before encoding
# - normalize:    whether to L2-normalize embeddings (required for IP metric)

_PRESET_DEFS = {
    "bge": (
        os.path.join(PROJECT_ROOT, "models", "BAAI", "bge-large-zh-v1.5"),
        1024,
        "",   # BGE needs no prompt prefix
        "",
        True,
    ),
    "qwen3-4b": (
        os.path.join(PROJECT_ROOT, "models", "Qwen", "Qwen3-Embedding-4B"),
        2560,
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "",
        True,
    ),
    "qwen3-0.6b": (
        os.path.join(PROJECT_ROOT, "models", "Qwen", "Qwen3-Embedding-0.6B"),
        1024,
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "",
        True,
    ),
}


def _resolve_model(name: str) -> tuple[str, int, str, str, bool]:
    """Resolve model name → (path, dim, query_prefix, doc_prefix, normalize)."""
    if name in _PRESET_DEFS:
        return _PRESET_DEFS[name]
    # Treat as a direct path
    # Guess dimension from SentenceTransformer
    return (name, 0, "", "", True)


# Auto-discover: scan models/ for sentence-transformers compatible models
def _discover_models() -> dict:
    discovered = dict(_PRESET_DEFS)
    models_root = os.path.join(PROJECT_ROOT, "models")
    for vendor in os.listdir(models_root):
        vendor_dir = os.path.join(models_root, vendor)
        if not os.path.isdir(vendor_dir):
            continue
        for model_name in os.listdir(vendor_dir):
            model_dir = os.path.join(vendor_dir, model_name)
            if os.path.isdir(model_dir) and os.path.exists(os.path.join(model_dir, "config_sentence_transformers.json")):
                key = model_name.lower().replace("-", "").replace("_", "")
                if key not in discovered:
                    # Read dimension from pooling config if available
                    dim = 0
                    pool_cfg = os.path.join(model_dir, "1_Pooling", "config.json")
                    if os.path.exists(pool_cfg):
                        with open(pool_cfg) as f:
                            dim = json.load(f).get("word_embedding_dimension", 0)
                    discovered[key] = (model_dir, dim, "", "", True)
    return discovered


EMBED_MODELS = _discover_models()

# Selection: EMBED_MODEL env var → default "bge"
_selected = os.environ.get("EMBED_MODEL", "bge")
if _selected in EMBED_MODELS:
    EMBED_MODEL_PATH, EMBED_DIM, QUERY_PREFIX, DOC_PREFIX, EMBED_NORMALIZE = EMBED_MODELS[_selected]
else:
    print(f"⚠️  Unknown EMBED_MODEL='{_selected}', falling back to 'bge'")
    print(f"   Available: {sorted(EMBED_MODELS.keys())}")
    EMBED_MODEL_PATH, EMBED_DIM, QUERY_PREFIX, DOC_PREFIX, EMBED_NORMALIZE = EMBED_MODELS["bge"]
    _selected = "bge"

# If dimension wasn't in preset, detect from model config
if EMBED_DIM == 0:
    pool_cfg = os.path.join(EMBED_MODEL_PATH, "1_Pooling", "config.json")
    if os.path.exists(pool_cfg):
        with open(pool_cfg) as f:
            EMBED_DIM = json.load(f).get("word_embedding_dimension", 1024)
    else:
        EMBED_DIM = 1024  # fallback; will likely fail if wrong

# Model-specific index directory (e.g., index/bge/, index/qwen3-0.6b/)
INDEX_DIR = os.path.join(INDEX_ROOT, _selected)
os.makedirs(INDEX_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# Embedder
# ═══════════════════════════════════════════════════════════════

class Embedder:
    """Load embedding model (bge or qwen3), encode text in batches."""

    def __init__(
        self,
        model_path: str = EMBED_MODEL_PATH,
        query_prefix: str = QUERY_PREFIX,
        doc_prefix: str = DOC_PREFIX,
        normalize: bool = EMBED_NORMALIZE,
    ):
        print(f"Loading embedding model: {model_path} ...")
        self.model = SentenceTransformer(model_path, trust_remote_code=True)
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.normalize = normalize
        if torch.cuda.is_available():
            self.model = self.model.cuda()
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("  CPU mode")
        print(f"  dim={self.model.get_sentence_embedding_dimension()}, "
              f"prefix={bool(query_prefix)}, normalize={normalize}")

    def encode(self, texts: list[str], show_progress: bool = True,
               is_query: bool = False) -> np.ndarray:
        """Encode texts. Set is_query=True to prepend the query prompt prefix."""
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        elif not is_query and self.doc_prefix:
            texts = [self.doc_prefix + t for t in texts]
        with torch.inference_mode():
            return self.model.encode(
                texts,
                batch_size=BATCH_SIZE,
                show_progress_bar=show_progress,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
            )


# ═══════════════════════════════════════════════════════════════
# Search result
# ═══════════════════════════════════════════════════════════════

@dataclass
class Hit:
    chunk_id: int
    text: str
    title: str
    url: str
    score: float
    category: str = ""
    document_id: int = 0


# ═══════════════════════════════════════════════════════════════
# Vector Store
# ═══════════════════════════════════════════════════════════════

class VectorStore:
    """FAISS IVF index with metadata."""

    def __init__(self):
        self.index: faiss.Index | None = None
        self.meta: list[dict] = []

    # ---- build -----------------------------------------------------------
    def build(self, chunks: list[dict], embedder: Embedder):
        print(f"\nBuilding FAISS IndexIVF for {len(chunks):,} chunks ...")
        texts = [c["text"] for c in chunks]
        embeddings = embedder.encode(texts, is_query=False)  # documents, not queries
        print(f"  embeddings: {embeddings.shape}, {embeddings.dtype}")

        n = len(chunks)
        # Auto-adjust nlist: min(sqrt(n), n/39) rounded to power-of-2, at least 4
        nlist = int(2 ** max(2, int(np.log2(min(int(np.sqrt(n)), max(n // 39, 4))))))
        nprobe = min(IVF_NPROBE, nlist // 2)

        quant = faiss.IndexFlatIP(EMBED_DIM)
        self.index = faiss.IndexIVFFlat(quant, EMBED_DIM, nlist, faiss.METRIC_INNER_PRODUCT)

        self.index.train(embeddings)
        self.index.add(embeddings)
        self.index.nprobe = nprobe
        self.meta = chunks
        print(f"  done: {self.index.ntotal:,} vectors, nlist={nlist}, nprobe={nprobe}")
        # IVF stays on CPU — search is sub-ms; embedding model on GPU is the bottleneck.

    # ---- persist ---------------------------------------------------------
    def save(self, dirpath: str = INDEX_DIR):
        fp = os.path.join(dirpath, "faiss.index")
        mp = os.path.join(dirpath, "metadata.jsonl")
        faiss.write_index(self.index, fp)
        with open(mp, "w", encoding="utf-8") as f:
            for m in self.meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        print(f"  saved: {fp}  +  {mp}")

    def load(self, dirpath: str = INDEX_DIR):
        fp = os.path.join(dirpath, "faiss.index")
        mp = os.path.join(dirpath, "metadata.jsonl")
        self.index = faiss.read_index(fp)
        if hasattr(self.index, 'nlist'):
            self.index.nprobe = min(IVF_NPROBE, self.index.nlist // 2)
        else:
            self.index.nprobe = IVF_NPROBE
        self.meta = []
        with open(mp, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.meta.append(json.loads(line))
        print(f"  loaded: {self.index.ntotal:,} vectors, {len(self.meta):,} meta")

    # ---- search (with dedup: skip same document_id) ------------------
    def search(self, query_emb: np.ndarray, top_k: int = 5) -> list[Hit]:
        if self.index is None:
            raise RuntimeError("Index not built/loaded")
        scores, ids = self.index.search(query_emb.reshape(1, -1), top_k * 2)
        hits = []
        seen_docs = set()
        for s, i in zip(scores[0], ids[0]):
            if i < 0 or i >= len(self.meta):
                continue
            m = self.meta[i]
            doc_id = m.get("document_id", 0)
            if doc_id in seen_docs:
                continue
            seen_docs.add(doc_id)
            hits.append(Hit(
                chunk_id=m["id"], text=m["text"],
                title=m.get("title", ""), url=m.get("url", ""),
                score=float(s),
                category=m.get("category", ""),
                document_id=doc_id,
            ))
            if len(hits) >= top_k:
                break
        return hits


# ═══════════════════════════════════════════════════════════════
# Retriever (high-level)
# ═══════════════════════════════════════════════════════════════

class Retriever:
    """Facade: query → embed → search → formatted context."""

    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 5) -> list[Hit]:
        q_emb = self.embedder.encode([query], show_progress=False, is_query=True)
        return self.store.search(q_emb, top_k)

    def format_context(self, hits: list[Hit]) -> str:
        parts = []
        for i, h in enumerate(hits):
            parts.append(
                f"【来源 {i + 1}】{h.title}\n"
                f"URL: {h.url}\n"
                f"内容:\n{h.text}"
            )
        return "\n\n---\n\n".join(parts)


# ═══════════════════════════════════════════════════════════════
# Convenience functions
# ═══════════════════════════════════════════════════════════════

def build_index(chunks_path: str = FINAL_CHUNKS, max_chunks: int | None = None) -> Retriever:
    """Full pipeline: load chunks → embed → build FAISS index → save → return Retriever."""
    print("=" * 50)
    print(f"  Building Vector Index  [model: {_selected}]")
    print(f"  dim={EMBED_DIM}, path={EMBED_MODEL_PATH}")
    print(f"  index dir: {INDEX_DIR}")
    print("=" * 50)

    chunks = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    if max_chunks:
        chunks = chunks[:max_chunks]
    print(f"Loaded {len(chunks):,} chunks")

    emb = Embedder()
    store = VectorStore()
    store.build(chunks, emb)
    store.save(INDEX_DIR)
    return Retriever(store, emb)


def load_index() -> Retriever:
    """Load pre-built index from disk (model-specific subdirectory)."""
    print(f"Loading retriever [model: {_selected}, dim={EMBED_DIM}]")
    print(f"  index dir: {INDEX_DIR}")
    emb = Embedder()
    store = VectorStore()

    # Check if index exists in model-specific dir
    idx_path = os.path.join(INDEX_DIR, "faiss.index")
    if not os.path.exists(idx_path):
        # Fallback: check legacy flat index dir (old behavior)
        legacy_idx = os.path.join(INDEX_ROOT, "faiss.index")
        if os.path.exists(legacy_idx):
            print(f"⚠️  Found legacy index at {INDEX_ROOT}/ — please migrate:")
            print(f"   mkdir -p {INDEX_DIR}")
            print(f"   mv {INDEX_ROOT}/faiss.index {INDEX_ROOT}/metadata.jsonl {INDEX_DIR}/")
        print(f"\n❌ No index found for model '{_selected}'.")
        print(f"   Build it first: EMBED_MODEL={_selected} python retrieval.py build")
        print(f"   Or set EMBED_MODEL to one of: {sorted(EMBED_MODELS.keys())}")
        raise FileNotFoundError(f"Index not found: {idx_path}")

    store.load(INDEX_DIR)
    # Validate dimension match
    actual_dim = store.index.d
    if actual_dim != EMBED_DIM:
        print(f"⚠️  WARNING: Index dimension ({actual_dim}) ≠ model dimension ({EMBED_DIM})!")
        print(f"   Was the index built with a different EMBED_MODEL?")
        print(f"   Rebuild with: EMBED_MODEL={_selected} python retrieval.py build")
    return Retriever(store, emb)


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build_index()
        print("\n✅ Index built. Ready to start retriever_service.py")
    else:
        print("Usage: python retrieval.py build")
        print(f"\nAvailable embedding models (set EMBED_MODEL env var):")
        for name, (path, dim, qp, dp, norm) in sorted(EMBED_MODELS.items()):
            marker = " ← current" if name == _selected else ""
            print(f"  {name:<20}  dim={dim:<5}  {path}{marker}")