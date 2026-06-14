"""
Data Pipeline - Configuration
Central config for the ShanghaiTech RAG data collection pipeline.
"""
import os

# ===== Base paths =====
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIST_DATA = os.path.join(PROJECT_ROOT, "sist_data", "sist")
RAW_HTML = os.path.join(SIST_DATA, "raw")
DOCUMENTS_JSONL = os.path.join(SIST_DATA, "jsonl", "documents.jsonl")
EXTERNAL = os.path.join(PROJECT_ROOT, "sist_data", "external")
PDF_OUT = os.path.join(EXTERNAL, "pdf")
WEB_OUT = os.path.join(EXTERNAL, "web_texts")

# ===== Output files =====
KB_DIR = os.path.join(PROJECT_ROOT, "knowledge_base")
FINAL_CHUNKS = os.path.join(KB_DIR, "chunks.jsonl")   # ← THE single knowledge base
CLEANED_PURE = os.path.join(SIST_DATA, "jsonl", "cleaned_chunks_pure.jsonl")  # Phase 1 cache

# ===== Chunking settings =====
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
CHUNK_SEPARATORS = ["\n\n", "\n", "。", "！", "？", " ", ""]

# ===== HTTP settings =====
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ShanghaiTechRAG/1.0)"}
HTTP_TIMEOUT = 10   # seconds — keep short; run on AI platform for full access

# ===== PDF filtering =====
# Keywords to skip (research papers, not relevant to ShanghaiTech Q&A)
PDF_SKIP_KEYWORDS = [
    "nips", "iclr", "icml", "acl", "emnlp", "cvpr", "aaai", "ijcai",
    "neurips", "siggraph", "eccv", "iccv", "naacl", "coling",
    "paper", "poster", "slides", "arxiv",
]

# ===== Document ID ranges (avoid collisions) =====
DOC_ID_START_PDF = 4000    # PDF documents start here
DOC_ID_START_WEB = 5000    # Web documents start here (university + sister colleges)

# Ensure output directories exist
os.makedirs(PDF_OUT, exist_ok=True)
os.makedirs(WEB_OUT, exist_ok=True)
