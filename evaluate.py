"""
rag_pipeline.py — Main RAG orchestrator.

Composes the retriever API and LLM API into a full RAG pipeline.
Designed for both evaluation (batch) and web UI (single query) use.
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

# 采用最新统一优化的 Prompt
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
        timeout: float = 120.0,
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
                "temperature": 0.1,
            },
        )
        r.raise_for_status()
        # 处理可能的返回值异常
        resp_data = r.json()
        if "choices" in resp_data:
            return resp_data["choices"][0]["message"]["content"].strip()
        else:
            return f"API Error: {resp_data.get('message', 'Unknown error')}"

    # ── build context ──────────────────────────────────────────
    def format_context(self, hits: list[dict]) -> str:
        parts = []
        seen_titles = set()
        count = 1
        for h in hits:
            # 统一为【来源 X】格式
            parts.append(
                f"【来源 {count}】{h['title']}\n"
                f"URL: {h['url']}\n"
                f"内容:\n{h['text']}"
            )
            count += 1
        return "\n\n---\n\n".join(parts)

    # ── RAG ask ────────────────────────────────────────────────
    def ask(self, question: str, top_k: int = 3) -> dict:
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

    # ── No RAG ask (For baseline evaluation) ───────────────────
    def ask_no_rag(self, question: str, max_tokens: int = 512) -> str:
        """纯 LLM 回答（Before Optimization），不携带任何检索上下文。"""
        prompt = f"你是一个上海科技大学的智能问答助手。请回答用户问题：\n\n用户问题：{question}\n\n请回答："
        return self.generate(prompt, max_tokens)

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
        import pandas as pd
        
        test_path = sys.argv[2] if len(sys.argv) > 2 else "test_questions.jsonl"
        if not os.path.exists(test_path):
            print(f"找不到测试集文件: {test_path}")
            sys.exit(1)
            
        test_set = []
        with open(test_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    test_set.append(json.loads(line))
                    
        print(f"🚀 开始评测 {len(test_set)} 个问题，正在对比 优化前(纯模型) 和 优化后(RAG)...")
        
        excel_data = []
        for i, item in enumerate(test_set):
            query = item["query"]
            gt_answer = item.get("gt_answer", "")
            print(f"[{i+1}/{len(test_set)}] 正在评估: {query[:40]}...")
            
            try:
                # 1. 优化前（纯大模型）
                resp_before = rag.ask_no_rag(query)
                # 2. 优化后（RAG增强）
                result_after = rag.ask(query)
                resp_after = result_after["answer"]
            except Exception as e:
                resp_before = f"ERROR: {e}"
                resp_after = f"ERROR: {e}"
                
            excel_data.append({
                "query": query,
                "gt_answer": gt_answer,
                "sys_resp_before_opt": resp_before,
                "sys_resp_after_opt": resp_after,
                "is_correct_before_opt": "", # 导出后留给人工打分
                "is_correct_after_opt": ""   # 导出后留给人工打分
            })
            
        # 导出为 Excel
        df = pd.DataFrame(excel_data)
        out_path = test_path.replace(".jsonl", "_results.xlsx")
        df.to_excel(out_path, index=False)
        print(f"✅ 评测完成！结果已保存至 Excel 文件: {out_path}")
        print("💡 请打开 Excel 文件，对比生成结果，并人工填写 is_correct 列 (1为正确，0为错误)。")

    else:
        print("Usage:")
        print("  python rag_pipeline.py ask '你的问题'      # single query")
        print("  python rag_pipeline.py eval test.jsonl     # batch evaluation")

    rag.close()