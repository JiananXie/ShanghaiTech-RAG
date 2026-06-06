# 🏫 ShanghaiTech RAG

> Retrieval-Augmented Generation for answering questions about ShanghaiTech University and SIST.

Built with **bge-large-zh-v1.5** embeddings, **FAISS** IVF search, and **Qwen2.5-7B / Qwen3.5-9B** served via **vLLM** — all local, no commercial APIs.

---

## ✨ Features

- **410K+ document chunks** — SIST faculty pages, 69 program PDFs (2017–2025), news, events, university-wide data
- **Clean HTML pipeline** — trafilatura + BeautifulSoup, icon-font removal, encoding auto-detection
- **PDF table extraction** — pdfplumber with credit-table parsing
- **FAISS IVF index** — 410K × 1024-dim, sub-millisecond search
- **vLLM inference** — OpenAI-compatible `/v1/chat/completions`, selectable model
- **Microservice architecture** — retriever :8100 + LLM :8200, composed by orchestrator
- **Interactive Web UI** — Immersive front-end web interface featuring a RAG enhancement toggle, real-time Temperature/Top-K adjustments, and collapsible source citations.
- **Batch evaluation** — evaluate.py eval automatically generates an Excel evaluation report comparing responses before optimization (pure LLM) and after optimization (with RAG).
  **rag_pipeline.py** — The core RAG orchestrator script, supporting quick terminal-based Q&A testing and basic JSONL output.
  **evaluate.py** — An automated script dedicated to final evaluations, supporting dual-track comparative testing and exporting comprehensive Excel analysis reports.


---

## 📁 Structure

```
project3/
├── run_pipeline.py              # Data collection entry point
├── retrieval.py                 # Embedder, FAISS VectorStore, Retriever
├── retriever_service.py         # FastAPI :8100  /search  /health
├── llm_service.py               # vLLM :8200  /v1/chat/completions
├── rag_pipeline.py              # Orchestrator: RAGPipeline.ask() / .evaluate()
├── evaluate.py                  # Orchestrator & Evaluation (formerly rag_pipeline.py)
├── web_server.py                # Web UI Backend (FastAPI :8000)
├── index.html                   # Web UI Frontend (HTML/CSS/JS)
│
├── data_pipeline/
│   ├── config.py                # Paths, URLs, constants
│   ├── pipeline.py              # 3-phase orchestrator
│   ├── extractors.py            # HTML→text, PDF→text, chunking
│   ├── collectors.py            # PDF discovery, university-page scraping
│   └── utils.py                 # I/O, HTTP, noise filter
│
├── sist_data/sist/
│   ├── jsonl/final_chunks.jsonl # Knowledge base — 410,369 chunks
│   └── index/                   # FAISS index (1.6 GB) + metadata (501 MB)
│
└── models/
    ├── BAAI/bge-large-zh-v1.5/  # Embedding (1024-dim)
    └── Qwen/                    # LLMs (auto-discovered)
        ├── Qwen2.5-7B-Instruct/ # 7B, stable, ~14 GB
        └── Qwen3.5-9B/          # 9B, FlashInfer required
```

---

## 🚀 Quick Start

### Prerequisites

```bash
conda activate rag
# Required: PyTorch + CUDA, FAISS, sentence-transformers, vLLM, ninja
```

### 1. Build FAISS Index (one-time)

```bash
python3 retrieval.py build
```

### 2. Start Services

```bash
# Terminal 1 — Retriever
python3 retriever_service.py

# Terminal 2 — LLM (select model via env var)
LLM_MODEL=qwen25-7b python3 llm_service.py

# Terminal 3 — Web UI Server (New!)
python3 web_server.py

#After starting the Web UI server, open your browser and visit http://localhost:8000 to interact with the RAG system.
```


### 3. Ask Questions

```bash
python3 rag_pipeline.py ask "上海科技大学有几个学院？"
python3 rag_pipeline.py eval test_questions.jsonl

# Single question test in terminal
python3 evaluate.py ask "上海科技大学有几个学院？"
# Batch evaluation to generate Excel report
python3 evaluate.py eval test_questions.jsonl
```

---

## 🔧 Module Reference

### Retrieval (`retrieval.py`)

| Class | Description |
|-------|-------------|
| `Embedder` | bge-large-zh-v1.5 on CPU, 1024-dim normalized vectors |
| `VectorStore` | FAISS IVF index, auto-adjusted nlist/nprobe |
| `Retriever` | `retrieve(query, top_k)` → `list[Hit]` |
| `Hit` | dataclass: `chunk_id, text, title, url, score` |

### Retriever API (`retriever_service.py`)

| Endpoint | Method | Body |
|----------|--------|------|
| `/health` | GET | `{"status":"ok","vectors":410369}` |
| `/search` | POST | `{"query":"...","top_k":5}` → `{"hits":[...]}` |

### LLM Service (`llm_service.py`)

```bash
LLM_MODEL=qwen25-7b   # Qwen2.5-7B-Instruct (default, stable)
LLM_MODEL=qwen35-9b   # Qwen3.5-9B (needs ninja + FlashInfer)
LLM_MODEL=/path/to/model  # any local model directory
```

Endpoint: `POST http://localhost:8200/v1/chat/completions` (OpenAI-compatible).

### Orchestrator (`rag_pipeline.py`)

```python
from rag_pipeline import RAGPipeline
rag = RAGPipeline()
result = rag.ask("上海科技大学有几个学院？")
# → {"question": "...", "answer": "...", "sources": [...]}

results = rag.evaluate(test_set)  # batch: list of {query, gt_answer}
```
### Orchestrator (`evaluate.py`)

```python
from evaluate import RAGPipeline
rag = RAGPipeline()
result = rag.ask("上海科技大学有几个学院？")
# → {"question": "...", "answer": "...", "sources": [...]}

results = rag.evaluate(test_set)  # batch: outputs Excel comparison
```

### Data Pipeline (`data_pipeline/`)

| Module | Key Function |
|--------|-------------|
| `extractors.py` | `clean_html_to_text()`, `parse_pdf_to_text()`, `build_chunks()` |
| `collectors.py` | `collect_pdf_chunks()`, `extract_university_facts()` |
| `utils.py` | `load_jsonl()`, `filter_noise()` |
| `pipeline.py` | `run()` — full 3-phase flow |

---

## 📊 Knowledge Base

| Category | Chunks |
|----------|--------|
| `faculty` | 372,260 |
| `pdf` | 19,317 |
| `leadership` | 10,094 |
| `program` | 4,865 |
| `program_requirements_pdf` | 827 (69 PDFs) |
| `university` | 22 |
| others | 2,984 |

---

## 🧪 Evaluation

Test questions in JSONL format:

```jsonl
{"query": "上海科技大学一共有几个学院？", "gt_answer": "17个院所。"}
{"query": "计算机科学硕士需要多少学分？", "gt_answer": "总学分不低于33学分。"}
```

Run:

```bash
python3 rag_pipeline.py eval test_questions.jsonl
python3 evaluate.py eval test_questions.jsonl
```

Output (`test_questions_results.jsonl`) adds `sys_resp` and `sources` for each query.

Output: Generates test_questions_results.xlsx which includes dual-track comparisons:
sys_resp_before_opt (Pure LLM baseline / Zero-shot)
sys_resp_after_opt (RAG enhanced response)
is_correct columns for manual grading.
---

## ⚙️ Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_MODEL` | `qwen25-7b` | Model selection |
| `LLM_PORT` | `8200` | vLLM API port |
| `RETRIEVER_URL` | `http://localhost:8100` | Retriever API |
| `LLM_URL` | `http://localhost:8200/v1` | LLM API |




📐 Query A: '上海科技大学有几个学院'
📐 Query B: '上海科技大学有几个学院？'

📊 Embedding Comparison (1024-dim):
   Cosine Similarity:  0.967152  🔴 significant diff
   L2 Distance:        0.256313
   L2 per dimension:   0.00025031

📋 Top-5 Overlap Analysis:
   Shared:      4 / 5
   Only in A:   1
   Only in B:   1

──────────────────────────────────────────────────────────────────────
Rank   Query A                                       Query B                                      
──────────────────────────────────────────────────────────────────────
1      本科生招生 [0.6903]                                上海科技大学-院系设置 [0.6464]                          ✗ DIFF
2      本科生招生 [0.6903]                                本科生招生 [0.6338]                                ✓
3      本科生招生 [0.6903]                                本科生招生 [0.6338]                                ✓
4      本科生招生 [0.6903]                                本科生招生 [0.6338]                                ✓
5      新闻 [0.6889]                                   本科生招生 [0.6338]                                ✗ DIFF

──────────────────────────────────────────────────────────────────────
🔎 Detailed Diff:

  📌 Only in Query A:
     [0.6889] 新闻
     → 信息科学与技术学院
English
学校首页
导航
首 页
学院概况
使命和愿景
学院介绍
院长寄语
顾问委员会
院务委员会
科学研究
研究中心
联合实验室
省部级研究中心
规章制度
采购公告
EHS
最新动向
规章制度
常用资料
科研设备...

  📌 Only in Query B:
     [0.6464] 上海科技大学-院系设置
     → 上海科技大学院系设置：
物质科学与技术学院
生命科学与技术学院
信息科学与技术学院
创业与管理学院
创意与艺术学院
人文科学研究院
思想政治理论课教研部
生物医学工程学院
免疫化学研究所
iHuman研究所
数学科学研究所
材料器件中心
大...
