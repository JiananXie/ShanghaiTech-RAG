# 🏫 ShanghaiTech RAG

> Retrieval-Augmented Generation for answering questions about ShanghaiTech University and SIST.
Built with **Qwen3-Embedding** for retrieval, **FAISS** IVF search, **Qwen3-Reranker** for re-ranking, and **Qwen2.5-7B / Qwen3-8B** served via **vLLM** — all local, no commercial APIs.


## 🖥️ Environment Setup

### Hardware Requirements

- **GPU**: NVIDIA H20 (96 GB VRAM)
- **CPU**: 16+ cores recommended
- **RAM**: 64+ GB
- **Disk**: ~100 GB for models + knowledge base

### Software Environment

**Create the environment:**

```bash
conda create -n rag python=3.12 -y
conda activate rag

pip install -r requirements.txt
```

---

## 📥 Model Downloads (ModelScope)

All models are downloaded from **ModelScope** (modelscope.cn), not HuggingFace. The models will be placed under `models/`.

### Required Models Overview

| Model | Type | Size | Purpose |
|-------|------|------|---------|
| `Qwen/Qwen3-Embedding-0.6B` | Embedding | ~1.2 GB | Dense retrieval (1024d) |
| `Qwen/Qwen3-Embedding-4B` | Embedding | ~8 GB | Dense retrieval (2560d) |
| `Qwen/Qwen3-Reranker-0.6B` | Reranker | ~1.2 GB | Cross-encoder re-ranking |
| `Qwen/Qwen2.5-7B-Instruct` | LLM | ~14 GB | Text generation (stable) |
| `Qwen/Qwen3-8B` | LLM | ~16 GB | Text generation + thinking mode |

---

## 📚 Knowledge Base Preparation

The KB is built from two data sources:

1. **SIST offline HTML** (`sist_data/`) — Offline crawled SIST website pages
2. **University-wide pages** — Live-scraped from shanghaitech.edu.cn subdomains during `build_kb.py` execution


```bash
# Step 1: Run the standalone crawler
cd scraper_pack
pip install -r requirements.txt
python3 crawl.py --max-pages 50000 --depth 10
# → scraper_pack/crawled_chunks.jsonl
cd ..

# Step 2: Build KB with imported crawled data
python3 build_kb.py --from-cache --import-crawled scraper_pack/crawled_chunks.jsonl
```

To re-clean the existing KB without re-scraping:

```bash
python3 clean_kb.py
```
This performs:
- Navigation text stripping (removes sidebar menus, headers, footers)
- MD5-based text deduplication (same content different URLs → removed)

### KB Pipeline Architecture

```
build_kb.py
├── Phase 1: Clean SIST HTML  →  cleaned_chunks_pure.jsonl (cached)
│   └── sist_data/sist/raw/*.html  →  trafilatura + BeautifulSoup  →  chunks
├── Phase 2: Scrape university pages  →  chunks
│   └── 25+ target URLs across 6 colleges + main site
└── Phase 3: Merge + noise filter + MD5 dedup  →  knowledge_base/chunks.jsonl
```

### KB Statistics

| Phase | Count | Notes |
|-------|-------|-------|
| Raw chunks (SIST HTML) | ~400K | From offline HTML files |
| Raw chunks (scraped) | ~25K | From live university pages |
| After nav-stripping | ~390K | Menus, headers, footers removed |
| After MD5 dedup | **362K** | 63K duplicates removed |
| Chunk size | 600 chars | With 100-char overlap |

### KB Chunk Format (chunks.jsonl)

```json
{
  "id": 1,
  "document_id": 42,
  "chunk_index": 0,
  "title": "信息学院本科培养方案",
  "url": "https://sist.shanghaitech.edu.cn/ugrad/program",
  "text": "信息科学与技术学院本科生培养方案...",
  "char_count": 587,
  "category": "school_info"
}
```

---

## 🔨 Building FAISS Indices

After the KB is built, you need to build FAISS IVF indices for the embedding models you plan to use.

```bash
conda activate rag
cd /2025233253/project3

# Build index for Qwen3-Embedding-0.6B (1024d, lightweight, fast)
EMBED_MODEL=qwen3-0.6b python3 retrieval.py build

# Build index for Qwen3-Embedding-4B (2560d, higher quality)
EMBED_MODEL=qwen3-4b python3 retrieval.py build
```

The indices are saved to:
```
knowledge_base/index/
├── qwen3-0.6b/
│   ├── faiss.index
│   └── metadata.jsonl
└── qwen3-4b/
    ├── faiss.index
    └── metadata.jsonl
```

---

## 🚀 Starting Services

The system consists of **4 services** that must be started in separate terminals:

### Terminal 1 — Retriever Service (`:8100`)

```bash
conda activate rag
EMBED_MODEL=qwen3-0.6b python3 retriever_service.py
# Or for 4B model:
# EMBED_MODEL=qwen3-4b python3 retriever_service.py
```

The retriever loads the FAISS index + embedding model at startup. It supports:
- `GET  /health` — health check with model name and vector count
- `POST /search` — dense FAISS + sparse BM25 with RRF fusion

### Terminal 2 — LLM Service (`:8200`)

```bash
conda activate rag
LLM_MODEL=qwen3-8b python3 llm_service.py
# Or other models:
# LLM_MODEL=qwen2.5-7b python3 llm_service.py
```

The LLM service uses vLLM to serve models with an OpenAI-compatible API.
- `POST /v1/chat/completions` — streaming chat completions
- Supports `enable_thinking` mode for Qwen3 models

### Terminal 3 — Reranker Service (`:8300`) [Optional]

```bash
conda activate rag
python3 reranker_service.py
```

The reranker uses the Qwen3-Reranker cross-encoder architecture:
- Formats query + document as a chat template
- Computes yes/no token logits at the last position
- Returns softmax probability as relevance score
- `POST /rerank` — re-rank a list of documents for a query

### Terminal 4 — Web UI (`:8000`) [Optional]

```bash
conda activate rag
python3 web_server.py
```

Then open **http://localhost:8000** in your browser.
The Web UI communicates with the Retriever (:8100) and LLM (:8200) services.

---

## 🧪 Test Set

The test set is in `datasets/test.jsonl` — **100 questions across 5 categories** (20 each).

### Test Set Categories

| Category | Description | Example |
|----------|-------------|---------|
| **Factual** (事实型) | Single objective data point | "信息学院本科专业有哪些？" |
| **Multi-hop** (多跳推理) | Requires multihop reasoning chain | "《自然语言处理》任课老师的博士毕业于哪所大学？" |
| **Comparative** (对比型) | Compare two entities objectively | "学硕和专硕的毕业学分要求有何不同？" |
| **Conditional** (条件型) | Recommendation given a condition | "想做AI方向有哪些导师？" |
| **Time-sensitive** (时效型) | Time-bound information | "信息学院2025年推免报名截止日期？" |

### Test Set Format

```jsonl
{"category":"Factual","query":"信息学院本科专业有哪些？","gt_answer":"计算机科学与技术和电子信息工程","reason":"该题只查询本科专业名称这一客观事实，不涉及推理或对比。","gt_url":""}
{"category":"Multi-hop","query":"《自然语言处理》任课老师的博士毕业于哪所大学？","gt_answer":"美国爱荷华州立大学","reason":"该题属于Multi-hop，需先查《自然语言处理》任课老师是屠可伟，再查其博士毕业院校为美国爱荷华州立大学。","gt_url":""}
```
### Generating a New Test Set

```bash
# Requires dashscope API key (set in generate.py)
python3 generate.py
# → datasets/test.jsonl
```

The generator uses the Qwen3.7-Max model with `web_search` + `web_extractor` tools to search the actual ShanghaiTech website, then generates QA pairs based on real content.

---

## 📊 Evaluation

Evaluation follows a strict **2-phase** design: inference and judging are completely separated.

### Phase 1: Batch Inference

```bash
conda activate rag

# Basic: RAG only (no reranker)
TOP_K=5 EMBED_MODEL=qwen3-4b python3 evaluate.py infer datasets/test.jsonl
# → results/qwen3-8b/answers_qwen3-4b_5.jsonl

# With reranker (make sure reranker service is running on :8300)
TOP_K=5 RETRIEVAL_K=50 EMBED_MODEL=qwen3-4b python3 evaluate.py infer datasets/test.jsonl
# RETRIEVAL_K=50: retrieves 50 docs, reranker picks top 5
```

**What it does:**
1. Reads the test set
2. For each question, concurrently:
   - Retrieves docs from FAISS
   - Optionally re-ranks via Reranker API
   - Calls LLM for all modes: No-RAG, RAG, RAG+Rerank (+ Think variants)
3. Saves all answers to `results/{LLM_MODEL}/answers_{EMBED_MODEL}_{TOP_K}.jsonl`

### Phase 2: LLM-as-Judge

```bash
python3 evaluate.py judge results/qwen3-8b/answers_qwen3-4b_5.jsonl
# → results/qwen3-8b/answers_qwen3-4b_5_judged.jsonl
```

**What it does:**
1. Reads inference results
2. For each answer, sends (query, ground truth, model answer) to Qwen3.6-Flash judge
3. Judge returns 1 (correct) or 0 (incorrect) — semantic match, not exact string match
4. Computes per-category and overall accuracy
5. Appends a summary line at the end of the judged file

**Judged output format:**

```json
// Per-question row:
{"category":"Factual","query":"...","gt_answer":"...","answer_rag":"...","correct_rag":"1",...}

// Final summary line:
{"_type":"summary","total":100,"correct_rag":"33/100 (33.0%)",
 "category_Factual":{"count":20,"correct_rag":"9/20 (45.0%)"},
 "category_Comparative":{"count":20,"correct_rag":"10/20 (50.0%)"},...}
```

### Reranker Auto-Detection

`evaluate.py` checks `RERANKER_URL/health` before each batch:
- ✅ **Online**: Retrieves `RETRIEVAL_K` docs from FAISS → sends all to reranker → keeps top `TOP_K`. Produces `answer_rag_rerank` fields for direct comparison. Both RAG and RAG+Rerank receive exactly `TOP_K` docs (fair comparison, only ordering differs).
- ❌ **Offline**: Silently skips reranker columns (backward compatible).

### Convert Results to Excel

```bash
python3 convert_to_xlsx.py
# → xlsx/qwen2.5-7b/*.xlsx, xlsx/qwen3-8b/*.xlsx
```

---

## 🤖 Agent Mode

The project includes a **multi-turn Search-o1 style RAG agent** that autonomously decides when and what to search across multiple rounds.


### Running Agent Evaluation

```bash
MAX_ROUNDS=5 TOP_K=5 python3 eval_agent.py
```

### Using Agent from Python

```python
from agent import SearchAgent

agent = SearchAgent(max_rounds=5, top_k=5)
result = agent.ask("上海科技大学有几个学院？")

print(result.answer)         # Final answer
print(result.rounds)         # Number of retrieval rounds used
print(result.search_calls)   # List of (query, num_results) per call
```

---