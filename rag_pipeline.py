"""
rag_pipeline.py — Main RAG orchestrator.

Composes the retriever API and LLM API into a full RAG pipeline.
Designed for both evaluation (batch) and web UI (single query) use.

Quick start:
    # 1. Start retriever
    python3 retriever_service.py &

    # 2. Start LLM
    LLM_MODEL=qwen2.5-7b python3 llm_service.py &

    # 3. Use RAG pipeline
    python rag_pipeline.py ask "上海科技大学有几个学院？"

    # Or from Python:
    from rag_pipeline import RAGPipeline
    rag = RAGPipeline()
    result = rag.ask("上海科技大学有几个学院？")

    # Batch evaluation:
    python rag_pipeline.py eval test_questions.jsonl
"""
import sys, os, json
from dataclasses import dataclass
from typing import Optional
import httpx

# ═══════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════

RETRIEVER_URL = os.environ.get("RETRIEVER_URL", "http://localhost:8100")
LLM_URL = os.environ.get("LLM_URL", "http://localhost:8200/v1")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL", "qwen")

RAG_PROMPT = """你是一个上海科技大学（ShanghaiTech）的智能问答助手。请根据以下提供的参考资料回答用户问题。

要求：
1. 只根据参考资料中的信息回答，不要编造。
2. 如果参考资料不足以回答，请诚实说明"参考资料中未找到相关信息"。
3. 回答要简洁准确，引用来源时标注【来源 X】。
4. 如果涉及数字、日期、名称，务必与参考资料一致。
5. 如果参考资料中列出了多个项目（如学院、课程等），请帮用户总结并清点数量。

---
参考资料：
{context}
---

用户问题：{question}

请回答："""


# ═══════════════════════════════════════════════════════════════
# RAG Pipeline
# ═══════════════════════════════════════════════════════════════

class RAGPipeline:
    """Composes retriever + LLM into a full RAG system via HTTP APIs."""

    def __init__(
        self,
        retriever_url: str = RETRIEVER_URL,
        llm_url: str = LLM_URL,
        llm_model: str = LLM_MODEL_NAME,
        timeout: float = 60.0,
    ):
        self.retriever_url = retriever_url.rstrip("/")
        self.llm_url = llm_url.rstrip("/")
        self.llm_model = llm_model
        self.client = httpx.Client(timeout=timeout)

    # ── retrieval ──────────────────────────────────────────────
    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Call retriever API, return hits."""
        r = self.client.post(
            f"{self.retriever_url}/search",
            json={"query": query, "top_k": top_k},
        )
        r.raise_for_status()
        return r.json()["hits"]

    # ── generation ─────────────────────────────────────────────
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        """Call LLM API (OpenAI-compatible, vLLM or any OAI server)."""
        r = self.client.post(
            f"{self.llm_url}/chat/completions",
            json={
                "model": self.llm_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.3,
            },
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    # ── build context ──────────────────────────────────────────
    def format_context(self, hits: list[dict]) -> str:
        parts = []
        for i, h in enumerate(hits):
            parts.append(
                f"【来源 {i + 1}】{h['title']}\n"
                f"URL: {h['url']}\n"
                f"内容:\n{h['text']}"
            )
        return "\n\n---\n\n".join(parts)

    # ── RAG ask ────────────────────────────────────────────────
    def ask(self, question: str, top_k: int = 5) -> dict:
        """Full RAG: retrieve → build prompt → generate → return answer + sources."""
        hits = self.retrieve(question, top_k=top_k)
        context = self.format_context(hits)
        prompt = RAG_PROMPT.format(context=context, question=question)
        answer = self.generate(prompt)
        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"title": h["title"], "url": h["url"], "score": h["score"]}
                for h in hits
            ],
        }

    # ── batch evaluation ───────────────────────────────────────
    def evaluate(
        self,
        test_set: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """
        Run batch evaluation.
        
        test_set: list of {"query": str, "gt_answer": str}
        Returns list with added keys: "sys_resp", "sources"
        (Scoring left to the caller — see evaluate.py)
        """
        results = []
        for i, item in enumerate(test_set):
            print(f"[{i+1}/{len(test_set)}] {item['query'][:60]}...")
            try:
                result = self.ask(item["query"], top_k=top_k)
                item["sys_resp"] = result["answer"]
                item["sources"] = result["sources"]
            except Exception as e:
                item["sys_resp"] = f"ERROR: {e}"
                item["sources"] = []
            results.append(item)
        return results

    def close(self):
        self.client.close()


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    rag = RAGPipeline()

    if len(sys.argv) >= 3 and sys.argv[1] == "ask":
        question = " ".join(sys.argv[2:])
        result = rag.ask(question)
        print(f"\n📝 问题: {result['question']}")
        print(f"💡 答案:\n{result['answer']}\n")
        print("📚 来源:")
        for s in result["sources"]:
            print(f"  [{s['score']}] {s['title']} — {s['url']}")

    elif len(sys.argv) >= 2 and sys.argv[1] == "eval":
        # Load test set from JSONL: {query, gt_answer}
        test_path = sys.argv[2] if len(sys.argv) > 2 else "test_questions.jsonl"
        if not os.path.exists(test_path):
            print(f"Test file not found: {test_path}")
            print("Expected format (JSONL):")
            print('  {"query": "问题", "gt_answer": "参考答案"}')
            sys.exit(1)
        test_set = []
        with open(test_path) as f:
            for line in f:
                if line.strip():
                    test_set.append(json.loads(line))
        print(f"Evaluating {len(test_set)} questions...")
        results = rag.evaluate(test_set)
        out_path = test_path.replace(".jsonl", "_results.jsonl")
        with open(out_path, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Results saved to {out_path}")

    else:
        print("Usage:")
        print("  python rag_pipeline.py ask '你的问题'       # single query")
        print("  python rag_pipeline.py eval test.jsonl     # batch evaluation")

    rag.close()
