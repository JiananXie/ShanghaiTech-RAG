"""
agent.py — Multi-turn RAG Agent (Search-o1 style)

The agent can autonomously call a search() tool across multiple rounds
to gather context before producing the final answer. Uses Qwen3-8B's
native tool-calling capability via vLLM's OpenAI-compatible API.

Usage:
    from agent import SearchAgent
    agent = SearchAgent()
    result = agent.ask("上海科技大学有几个学院？")
    print(result["answer"])
    print(result["rounds"])       # number of retrieval rounds
    print(result["search_calls"]) # list of (query, result_count) per call
"""

import json
import httpx
from dataclasses import dataclass, field

# ── Config ──────────────────────────────────────────────────────
LLM_URL = "http://localhost:8200/v1/chat/completions"
RETRIEVER_URL = "http://localhost:8100/search"
MODEL_NAME = "qwen3-8b"
MAX_ROUNDS = 5          # max retrieval rounds
MAX_TOKENS = 2048
TOP_K_PER_SEARCH = 5    # docs per search call

# ── Tool Schema (OpenAI function calling format) ─────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "在上海科技大学知识库中搜索信息。"
                "用于查找事实、政策、教师信息、课程详情等。"
                "可以多次调用，用不同的查询词收集所需信息。"
                "查询词应使用中文，并尽量使用可能出现在学校文档中的关键词。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索查询词，使用中文，尽量具体且使用学校文档中可能出现的关键词。"
                    }
                },
                "required": ["query"]
            }
        }
    }
]

SYSTEM_PROMPT = (
    "你是上海科技大学（ShanghaiTech）及信息科学与技术学院（SIST）的智能问答助手。\n\n"
    "你有一个 search() 工具，可以在学校的知识库中搜索信息。"
    "当你需要事实性信息时，务必使用搜索工具——不要猜测或编造答案。\n\n"
    "规则：\n"
    "1. 将复杂问题拆分为多个子问题，分别搜索。\n"
    "2. 如果搜索结果不够，尝试换一种方式重新搜索。\n"
    "3. 收集足够信息后，给出清晰、准确的回答。\n"
    "4. 引用来源（提及文档标题或URL）。\n"
    "5. 始终使用中文回答，搜索查询词也用中文。\n"
)


# ── Search Agent ─────────────────────────────────────────────────

@dataclass
class AgentResult:
    answer: str
    rounds: int = 0
    search_calls: list = field(default_factory=list)  # [(query, num_hits), ...]
    chat_history: list = field(default_factory=list)   # full message trace


class SearchAgent:
    """Multi-turn RAG agent with autonomous tool calling."""

    def __init__(
        self,
        llm_url: str = LLM_URL,
        retriever_url: str = RETRIEVER_URL,
        model: str = MODEL_NAME,
        max_rounds: int = MAX_ROUNDS,
        top_k: int = TOP_K_PER_SEARCH,
    ):
        self.llm_url = llm_url
        self.retriever_url = retriever_url
        self.model = model
        self.max_rounds = max_rounds
        self.top_k = top_k

    def _search(self, query: str) -> list[dict]:
        """Call the retriever API and return top hits."""
        try:
            r = httpx.post(
                self.retriever_url,
                json={"query": query, "top_k": self.top_k},
                timeout=30,
            )
            r.raise_for_status()
            hits = r.json().get("hits", [])
        except Exception:
            return []

        # Format results for the LLM
        formatted = []
        for i, h in enumerate(hits, 1):
            formatted.append({
                "index": i,
                "title": h.get("title", ""),
                "url": h.get("url", ""),
                "text": h.get("text", ""),  # truncate
            })
        return formatted

    def _format_search_result(self, results: list[dict]) -> str:
        """Format search results as text for the LLM."""
        if not results:
            return "[]"
        return json.dumps(results, ensure_ascii=False)

    def _call_llm(self, messages: list[dict]) -> dict:
        """Call vLLM with OpenAI tools API, return full message dict."""
        body = {
            "model": self.model,
            "messages": messages,
            "tools": TOOLS,
            "max_tokens": MAX_TOKENS,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
        }
        try:
            r = httpx.post(self.llm_url, json=body, timeout=120)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]
        except Exception as e:
            return {"role": "assistant", "content": f"ERROR: {e}"}

    def ask(self, question: str) -> AgentResult:
        """
        Run the agent on a single question.
        Returns AgentResult with answer, rounds, and trace.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        result = AgentResult(answer="", chat_history=[])

        for turn in range(self.max_rounds):
            msg = self._call_llm(messages)
            result.chat_history.append(msg)

            # Check for tool calls (OpenAI format)
            tool_calls = msg.get("tool_calls", [])
            if not tool_calls:
                result.answer = msg.get("content", "") or ""
                result.rounds = turn + 1
                return result

            # Execute tool calls, feed results back
            messages.append(msg)
            for tc in tool_calls:
                func = tc.get("function", {})
                name = func.get("name", "")
                args = json.loads(func.get("arguments", "{}"))
                query = args.get("query", "")

                if name == "search" and query:
                    hits = self._search(query)
                    result.search_calls.append((query, len(hits)))
                    tool_result = self._format_search_result(hits)
                else:
                    tool_result = json.dumps({"error": f"Unknown tool: {name}"})

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "content": tool_result,
                })

        # Max rounds exceeded
        messages.append({
            "role": "user",
            "content": "请基于目前已收集到的所有信息，立即给出最终答案。不要再进行搜索。"
        })
        msg = self._call_llm(messages)
        result.answer = msg.get("content", "No answer produced.")
        result.rounds = self.max_rounds
        return result


# ── Quick test ───────────────────────────────────────────────────

if __name__ == "__main__":
    agent = SearchAgent()
    questions = [
        "上海科技大学一共有几个学院？",
        "信息学院的创始院长是谁？她同时也是哪个公司的创始人？",
    ]
    for q in questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        res = agent.ask(q)
        print(f"Rounds: {res.rounds}, Searches: {len(res.search_calls)}")
        for sq, n in res.search_calls:
            print(f"  search({sq!r}) → {n} hits")
        print(f"A: {res.answer[:300]}...")
