"""
evaluate.py ── RAG 评测（推理/裁判分离，true batch）

Phase 1: python evaluate.py infer <test.jsonl>   并发推理，保存 answers
Phase 2: python evaluate.py judge <answers.jsonl>  并发裁判，输出 stats
"""
import sys, os, json, asyncio
import httpx

RETRIEVER_URL = os.environ.get("RETRIEVER_URL", "http://localhost:8100")
RERANKER_URL = os.environ.get("RERANKER_URL", "http://localhost:8300")
LLM_URL = os.environ.get("LLM_URL", "http://localhost:8200/v1")
LOCAL_LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3-8b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "qwen3-0.6B-embedding")
TOP_K = int(os.environ.get("TOP_K", "5"))              # 最终喂给 LLM 的文档数
RETRIEVAL_K = int(os.environ.get("RETRIEVAL_K", str(TOP_K * 10)))  # 检索器召回数 = TOP_K × 10（可覆盖）
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "50"))
SUPPORTS_THINK = "qwen3" in LOCAL_LLM_MODEL
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", LOCAL_LLM_MODEL)

NO_RAG_PROMPT = "你是上科大助手，请回答问题：\n{question}"

RAG_PROMPT = """你是一个上海科技大学（ShanghaiTech）的智能问答助手。请根据以下提供的参考资料回答用户问题。

要求：
1. 只根据参考资料中的信息回答，不要编造。
2. 回答要简洁准确，引用来源时标注【来源 X】。
3. 如果涉及数字、日期、名称，务必与参考资料一致。

---
参考资料：
{context}
---

用户问题：{question}

请回答："""

# ── Util ──────────────────────────────────────────────────────────

async def retrieve_docs_async(client, query, top_k=5):
    try:
        r = await client.post(f"{RETRIEVER_URL}/search",
                              json={"query": query, "top_k": top_k}, timeout=30)
        r.raise_for_status()
        return r.json().get("hits", [])
    except:
        return []

def format_context(hits):
    parts = []
    for i, h in enumerate(hits, 1):
        text = h.get('text', '')
        parts.append(f"【来源 {i}】{h.get('title','')}\nURL: {h.get('url','')}\n内容:\n{text}")
    return "\n\n---\n\n".join(parts)

async def ask_llm_async(client, prompt, think=False, max_tokens=1024):
    # Qwen3-8B 官方推荐采样参数
    if think and SUPPORTS_THINK:
        body = {"model": LOCAL_LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}
    else:
        body = {"model": LOCAL_LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
    try:
        r = await client.post(f"{LLM_URL}/chat/completions", json=body, timeout=180)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"].get("content")
        return content.strip() if content else "ERROR: empty response"
    except Exception as e:
        return f"ERROR: {e}"

async def check_reranker(client):
    """检测 reranker 是否可用（每次检测，不缓存）"""
    try:
        r = await client.get(f"{RERANKER_URL}/health", timeout=20)
        return r.status_code == 200
    except:
        return False

async def rerank_docs_async(client, query, hits):
    """将检索结果送 reranker 重排，返回 reranked top-K"""
    docs = [{"text": h.get("text", ""), "title": h.get("title", ""),
             "url": h.get("url", ""), "score": h.get("score", 0)} for h in hits]
    try:
        r = await client.post(f"{RERANKER_URL}/rerank",
                              json={"query": query, "documents": docs, "top_k": TOP_K}, timeout=600)
        r.raise_for_status()
        return r.json().get("hits", [])
    except:
        return hits[:TOP_K]  # fallback: no reranking


# ═══════════════════════════════════════════════════════════════
# Phase 1: 真正批量并发推理
# ═══════════════════════════════════════════════════════════════

async def _infer_batch(items, out_f, sem):
    """并发推理一批题目：先批量检索 → 可选重排 → 批量 LLM 调用"""
    async with sem:
        limits = httpx.Limits(max_connections=200, max_keepalive_connections=100)
        async with httpx.AsyncClient(http2=True, limits=limits, timeout=180) as client:
            # Step 1: 批量检索
            # 有 reranker → 多召回一些给重排器筛选；无 reranker → 直接取 TOP_K
            use_reranker = await check_reranker(client)
            fetch_k = RETRIEVAL_K if use_reranker else TOP_K
            retrieve_tasks = [retrieve_docs_async(client, it["query"], fetch_k) for it in items]
            all_hits_raw = await asyncio.gather(*retrieve_tasks)
            print(f"  检索完成 ({len(all_hits_raw)} 题, top_{fetch_k})" + (" (给 reranker 筛选)" if use_reranker else ""))

            # Step 1.5: 重排（如有）
            all_reranked = []
            if use_reranker:
                rerank_tasks = [rerank_docs_async(client, it["query"], hits)
                                for it, hits in zip(items, all_hits_raw)]
                all_reranked = await asyncio.gather(*rerank_tasks)
                print(f"  重排完成 → 保留 top_{TOP_K}")

            # RAG 基线始终只用 TOP_K 条，保证和 reranker 公平对比
            all_hits = [h[:TOP_K] for h in all_hits_raw]

            # 验证：打印第 1 题两个路径的文档标题，确保无交叉
            if use_reranker and items:
                rag_titles = [h.get("title","")[:30] for h in all_hits[0]]
                rr_titles = [h.get("title","")[:30] for h in all_reranked[0]]
                same = set(rag_titles) == set(rr_titles)
                print(f"  [验证] RAG来源: {rag_titles}")
                print(f"  [验证] Rerank来源: {rr_titles}  (文档集{'相同' if same else '不同'}, 排序不同)")

            # Step 2: 构建所有 prompts
            all_no_rag = [NO_RAG_PROMPT.format(question=it["query"]) for it in items]
            all_rag = [RAG_PROMPT.format(context=format_context(h), question=it["query"])
                       for it, h in zip(items, all_hits)]
            all_rag_rerank = [RAG_PROMPT.format(context=format_context(r), question=it["query"])
                              for it, r in zip(items, all_reranked)] if use_reranker else []

            # Step 3: 并发 LLM 推理 —— 所有请求同时发出！
            llm_tasks = []
            for p in all_no_rag:
                llm_tasks.append(ask_llm_async(client, p, think=False))
            for p in all_rag:
                llm_tasks.append(ask_llm_async(client, p, think=False, max_tokens=2048))
            if use_reranker:
                for p in all_rag_rerank:
                    llm_tasks.append(ask_llm_async(client, p, think=False, max_tokens=2048))
            if SUPPORTS_THINK:
                for p in all_no_rag:
                    llm_tasks.append(ask_llm_async(client, p, think=True))
                for p in all_rag:
                    llm_tasks.append(ask_llm_async(client, p, think=True, max_tokens=2048))
                if use_reranker:
                    for p in all_rag_rerank:
                        llm_tasks.append(ask_llm_async(client, p, think=True, max_tokens=2048))

            results = await asyncio.gather(*llm_tasks)
            extra = " +rerank" if use_reranker else ""
            print(f"  LLM 完成 ({len(results)} 个回答{extra})")

            # Step 4: 拆解结果
            n = len(items)
            idx = 0
            no_rag_answers = results[idx:idx+n]; idx += n
            rag_answers = results[idx:idx+n]; idx += n
            rag_rerank_answers = results[idx:idx+n] if use_reranker else [None]*n; idx += n if use_reranker else 0
            no_rag_think = results[idx:idx+n] if SUPPORTS_THINK else [None]*n; idx += n if SUPPORTS_THINK else 0
            rag_think = results[idx:idx+n] if SUPPORTS_THINK else [None]*n; idx += n if SUPPORTS_THINK else 0
            rag_rerank_think = results[idx:idx+n] if (SUPPORTS_THINK and use_reranker) else [None]*n

            # Step 5: 写入
            for i, it in enumerate(items):
                hits = all_hits[i]
                entry = {
                    "category": it.get("category", "?"),
                    "query": it["query"],
                    "gt_answer": it.get("gt_answer", ""),
                    "gt_url": it.get("gt_url", ""),
                    "retrieved": [{"rank": j+1, "title": h.get("title",""), "url": h.get("url",""),
                                   "score": h.get("score",0), "text": h.get("text","")}
                                  for j, h in enumerate(hits)],
                    "answer_no_rag": no_rag_answers[i],
                    "answer_rag": rag_answers[i],
                    "answer_no_rag_think": no_rag_think[i],
                    "answer_rag_think": rag_think[i],
                }
                if use_reranker:
                    entry["retrieved_rerank"] = [{"rank": j+1, "title": h.get("title",""), "url": h.get("url",""),
                                                  "rerank_score": h.get("rerank_score",0), "text": h.get("text","")}
                                                 for j, h in enumerate(all_reranked[i])]
                    entry["answer_rag_rerank"] = rag_rerank_answers[i]
                    entry["answer_rag_rerank_think"] = rag_rerank_think[i]
                out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out_f.flush()
            return n

def cmd_infer(test_path):
    test_set = [json.loads(l) for l in open(test_path) if l.strip()]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"answers_{EMBED_MODEL}_{TOP_K}.jsonl")
    out_f = open(out_path, "w", encoding="utf-8")
    print(f"🚀 并发推理 → {out_path}")
    print(f"   {LOCAL_LLM_MODEL} | top_k={TOP_K} | embed={EMBED_MODEL} | {len(test_set)} 题")
    print(f"   每批 {BATCH_SIZE} 题，共 {len(test_set)//BATCH_SIZE + 1} 批，每批内全部并发")

    sem = asyncio.Semaphore(4)  # 最多 4 批同时处理
    total = 0
    for batch_start in range(0, len(test_set), BATCH_SIZE):
        batch = test_set[batch_start:batch_start + BATCH_SIZE]
        cats = set(it.get("category", "?") for it in batch)
        print(f"\n[批次 {batch_start//BATCH_SIZE+1}] {batch_start+1}-{batch_start+len(batch)}/{len(test_set)} 分类: {cats}")

        n = asyncio.run(_infer_batch(batch, out_f, sem))
        total += n

    out_f.close()
    print(f"\n✅ 推理完成 → {out_path}  ({total} 题)")


# ═══════════════════════════════════════════════════════════════
# Phase 2: 并发裁判
# ═══════════════════════════════════════════════════════════════

async def _judge_batch(batch, judge_client):
    """并发裁判一批：同时发送所有 judge 请求"""
    def judge_one(query, gt, resp):
        """同步函数，在线程池中运行"""
        if not resp or "ERROR" in resp:
            return "0"
        prompt = f"""判断回答是否与标准答案语义一致。

题目: {query}
标准答案: {gt}
系统回答: {resp}

语义一致、核心事实吻合判 1，否则判 0。只输出数字。"""
        try:
            r = judge_client.responses.create(model="qwen3.6-flash", input=prompt)
            ans = (r.output_text or "").strip()
            return "1" if "1" in ans else "0"
        except Exception as e:
            print(f"  judge err: {e}")
            return ""

    # 收集所有需要裁判的 (query, gt, answer, field) 四元组
    tasks = []
    cols = [("answer_no_rag", "correct_no_rag"), ("answer_rag", "correct_rag")]
    # 检测是否有 reranker 字段
    has_rerank = any(a.get("answer_rag_rerank") for a in batch)
    if has_rerank:
        cols.append(("answer_rag_rerank", "correct_rag_rerank"))
    if SUPPORTS_THINK:
        cols += [("answer_no_rag_think", "correct_no_rag_think"),
                 ("answer_rag_think", "correct_rag_think")]
        if has_rerank:
            cols.append(("answer_rag_rerank_think", "correct_rag_rerank_think"))

    # 需要裁判 = 有回答但没打分
    for a in batch:
        for ans_f, score_f in cols:
            if a.get(ans_f) and not a.get(score_f):
                tasks.append((a, ans_f, score_f))

    if not tasks:
        return

    # 并发发送所有 judge 请求（线程池跑同步阻塞 IO）
    import concurrent.futures
    loop = asyncio.get_event_loop()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(20, len(tasks))) as pool:
        futures = [loop.run_in_executor(pool, judge_one, a["query"], a["gt_answer"], a[ans_f])
                   for a, ans_f, score_f in tasks]
        results = await asyncio.gather(*futures)

    # 写回评分
    for (a, ans_f, score_f), score in zip(tasks, results):
        a[score_f] = score

def cmd_judge(answers_path):
    from openai import OpenAI
    judge_client = OpenAI(api_key="",
                          base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

    answers = [json.loads(l) for l in open(answers_path) if l.strip()]
    print(f"⚖️ 并发裁判 → {answers_path}")
    print(f"   共 {len(answers)} 题")

    async def run_all():
        for batch_start in range(0, len(answers), BATCH_SIZE):
            batch = answers[batch_start:batch_start + BATCH_SIZE]
            cats = set(a.get("category", "?") for a in batch)
            print(f"\r  [{batch_start+1}-{batch_start+len(batch)}/{len(answers)}] {cats}...", end="", flush=True)
            await _judge_batch(batch, judge_client)
        print()

    asyncio.run(run_all())

    # 统计
    cols = [("answer_no_rag", "correct_no_rag"), ("answer_rag", "correct_rag")]
    has_rerank = any(a.get("answer_rag_rerank") for a in answers)
    if has_rerank:
        cols.append(("answer_rag_rerank", "correct_rag_rerank"))
    if SUPPORTS_THINK:
        cols += [("answer_no_rag_think", "correct_no_rag_think"),
                 ("answer_rag_think", "correct_rag_think")]
        if has_rerank:
            cols.append(("answer_rag_rerank_think", "correct_rag_rerank_think"))
    tt = len(answers)

    # 按类别分组
    from collections import defaultdict
    by_cat = defaultdict(list)
    for a in answers:
        by_cat[a.get("category", "?")].append(a)
    cat_names = sorted(by_cat.keys())

    def score_pct(items, field):
        n = len(items)
        if not n: return "N/A"
        c = sum(1 for a in items if a.get(field) == "1")
        return f"{c}/{n} ({c/n:.1%})"

    # 写回每条 + 末尾追加统计摘要
    out = answers_path.replace(".jsonl", "_judged.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for a in answers:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

        # 末尾写入统计摘要
        summary = {"_type": "summary", "total": tt}
        for _, score_field in cols:
            summary[score_field] = score_pct(answers, score_field)
        # 分类型统计
        for cat in cat_names:
            items = by_cat[cat]
            cat_summary = {"count": len(items)}
            for _, score_field in cols:
                cat_summary[score_field] = score_pct(items, score_field)
            summary[f"category_{cat}"] = cat_summary
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    print(f"✅ 裁判完成 → {out}")

    # 终端输出
    print(f"\n📊 总计 {tt} 题")
    for _, score_field in cols:
        print(f"  {score_field}: {score_pct(answers, score_field)}")
    for cat in cat_names:
        items = by_cat[cat]
        print(f"\n  ▸ {cat} ({len(items)} 题)")
        for _, score_field in cols:
            print(f"    {score_field}: {score_pct(items, score_field)}")

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("用法:")
        print("  python evaluate.py infer <test.jsonl>    批量推理")
        print("  python evaluate.py judge <answers.jsonl>  批量裁判")
        sys.exit(1)
    cmd = sys.argv[1]
    path = sys.argv[2] if len(sys.argv) > 2 else "datasets/test.jsonl"
    if cmd == "infer":
        cmd_infer(path)
    elif cmd == "judge":
        cmd_judge(path)
    else:
        print(f"未知命令: {cmd}，请用 infer 或 judge")

if __name__ == "__main__":
    main()
