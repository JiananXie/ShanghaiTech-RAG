from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from pydantic import BaseModel
import httpx
import uvicorn
import os
import json

app = FastAPI()

# ═══════════════════════════════════════════════════════════════
# Prompt — aligned with evaluate.py
# ═══════════════════════════════════════════════════════════════

# Unified system prompt — same identity regardless of RAG
SYSTEM_PROMPT = "你是上海科技大学（ShanghaiTech，简称上科大）的智能问答助手。请用中文回答，语气专业、友善、简洁。"

RAG_PROMPT = """请根据以下参考资料回答用户问题。

要求：
1. 只根据参考资料中的信息回答，不要编造。
2. 如果参考资料不足以回答，请诚实说明"参考资料中未找到相关信息"。
3. 回答要简洁准确，引用来源时标注【来源 X】。
4. 如果涉及数字、日期、名称，务必与参考资料一致。

---
参考资料：
{context}
---

用户问题：{question}

请回答："""

NO_RAG_PROMPT = "用户问题：{question}\n\n请回答："

# Qwen3-8B thinking mode best practices (from official docs)
THINKING_PARAMS = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 4096}


class ChatRequest(BaseModel):
    query: str
    use_rag: bool
    enable_thinking: bool = False
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 5
    model_name: str = "qwen"


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    # ── Phase 1: RAG retrieval ──
    sources = []
    rag_context = ""

    if req.use_rag:
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                retriever_res = await client.post(
                    "http://localhost:8100/search",
                    json={"query": req.query, "top_k": req.top_k}
                )
                hits = retriever_res.json().get("hits", [])

                context_blocks = []
                seen_titles = set()

                for i, h in enumerate(hits):
                    idx = i + 1
                    context_blocks.append(
                        f"【来源 {idx}】{h['title']}\n"
                        f"URL: {h['url']}\n"
                        f"内容:\n{h['text']}"
                    )

                    if h["title"] not in seen_titles:
                        seen_titles.add(h["title"])
                        preview_text = h["text"][:150] + "..." if len(h["text"]) > 150 else h["text"]
                        sources.append({"title": h["title"], "url": h["url"], "text": preview_text})

                rag_context = "\n\n---\n\n".join(context_blocks)
                prompt = RAG_PROMPT.format(context=rag_context, question=req.query)

        except Exception as e:
            print(f"Retriever Error: {e}")
            prompt = NO_RAG_PROMPT.format(question=req.query)
    else:
        prompt = NO_RAG_PROMPT.format(question=req.query)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    if req.enable_thinking:
        temperature = THINKING_PARAMS["temperature"]
        top_p = THINKING_PARAMS["top_p"]
    else:
        temperature = req.temperature
        top_p = req.top_p

    llm_payload = {
        "model": req.model_name,   # from frontend, matches vLLM --served-model-name
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": 4096 if req.enable_thinking else 512,
        "stream": True,
    }

    # Official vLLM API: control thinking via chat_template_kwargs
    llm_payload["chat_template_kwargs"] = {"enable_thinking": req.enable_thinking}

    # Ensure stream_options for proper SSE
    llm_payload["stream_options"] = {"include_usage": False}

    async def event_stream():
        chunk_count = 0
        full_answer = ""

        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                async with client.stream("POST", "http://localhost:8200/v1/chat/completions", json=llm_payload) as llm_res:
                    if llm_res.status_code != 200:
                        body = await llm_res.aread()
                        yield f"data: {json.dumps({'type': 'error', 'content': f'模型服务异常: {body.decode()[:200]}'})}\n\n"
                        return

                    async for line in llm_res.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            break

                        try:
                            chunk = json.loads(data_str)
                            choices = chunk.get("choices", [])
                            if not choices:
                                continue

                            delta = choices[0].get("delta", {})

                            chunk_count += 1
                            if chunk_count <= 5:
                                print(f"[DEBUG] Chunk {chunk_count} keys: {list(delta.keys())}")

                            # vLLM: "reasoning" (0.17+) or "reasoning_content" (legacy)
                            reasoning = (delta.get("reasoning") or delta.get("reasoning_content") or "")
                            content = (delta.get("content") or "")

                            if reasoning and req.enable_thinking:
                                yield f"data: {json.dumps({'type': 'thinking', 'content': reasoning})}\n\n"

                            if content:
                                full_answer += content
                                yield f"data: {json.dumps({'type': 'content', 'content': content})}\n\n"

                        except json.JSONDecodeError:
                            continue

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': f'请求大模型失败: {str(e)}'})}\n\n"
            return

        # Send sources at the end
        if sources:
            yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        # Done signal
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.get("/api/model")
async def get_model():
    """Return the currently loaded model name from vLLM."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get("http://localhost:8200/v1/models")
            if resp.status_code == 200:
                data = resp.json()
                models = data.get("data", [])
                if models:
                    model_id = models[0].get("id", "unknown")
                    return {"model": model_id}
    except Exception:
        pass
    return {"model": "unknown"}


@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/sidebar.png")
async def get_sidebar():
    if os.path.exists("sidebar.png"):
        return FileResponse("sidebar.png")
    return HTMLResponse(content="Sidebar Image Not Found", status_code=404)

@app.get("/watermark.png")
async def get_watermark():
    if os.path.exists("watermark.png"):
        return FileResponse("watermark.png")
    return HTMLResponse(content="Watermark Image Not Found", status_code=404)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)