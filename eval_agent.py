"""
eval_agent.py — 单次 Agent 评测（Search-o1 风格多轮 RAG）

用法:
    python3 eval_agent.py                              # 评测 + 裁判
    python3 eval_agent.py --infer-only                 # 只推理
    python3 eval_agent.py --judge-only                 # 只裁判（需要已有 answers）
"""
import sys, os, json, asyncio

from agent import SearchAgent
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3-8b")
TEST_SET = os.environ.get("TEST_SET", "datasets/test.jsonl")
MAX_ROUNDS = int(os.environ.get("MAX_ROUNDS", "5"))
TOP_K = int(os.environ.get("TOP_K", "5"))
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", LLM_MODEL)
ANSWERS_FILE = os.path.join(RESULTS_DIR, "answers_agent.jsonl")
JUDGED_FILE = ANSWERS_FILE.replace(".jsonl", "_judged.jsonl")

MODE = sys.argv[1] if len(sys.argv) > 1 else "all"

# ═══════════════════════════════════════════════════════════════
# Phase 1: 推理
# ═══════════════════════════════════════════════════════════════

def cmd_infer():
    test_set = [json.loads(l) for l in open(TEST_SET) if l.strip()]
    # 清空旧结果
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(ANSWERS_FILE, "w", encoding="utf-8") as f:
        pass

    print(f"🤖 Agent 评测 → {ANSWERS_FILE}")
    print(f"   {LLM_MODEL} | max_rounds={MAX_ROUNDS} | top_k={TOP_K} | {len(test_set)} 题")
    print()

    agent = SearchAgent(max_rounds=MAX_ROUNDS, top_k=TOP_K)
    total = 0

    for i, item in enumerate(test_set, 1):
        q = item["query"]
        cat = item.get("category", "?")
        print(f"[{i}/{len(test_set)}] [{cat}] {q[:50]}...", end=" ", flush=True)

        res = agent.ask(q)
        entry = {
            "category": cat,
            "query": q,
            "gt_answer": item.get("gt_answer", ""),
            "gt_url": item.get("gt_url", ""),
            "answer_agent": res.answer,
            "rounds": res.rounds,
            "search_calls": res.search_calls,
        }
        with open(ANSWERS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        calls_str = " → ".join(f"{sq}({n})" for sq, n in res.search_calls)
        print(f"✓ {res.rounds}轮 [{calls_str}]")
        total += 1

    print(f"\n✅ 推理完成 → {ANSWERS_FILE}  ({total} 题)")

# ═══════════════════════════════════════════════════════════════
# Phase 2: 裁判
# ═══════════════════════════════════════════════════════════════

def cmd_judge():
    from openai import OpenAI
    judge_client = OpenAI(
        api_key="",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    answers = [json.loads(l) for l in open(ANSWERS_FILE) if l.strip()]
    import concurrent.futures

    def judge_one(query, gt, resp):
        if not resp or "ERROR" in resp:
            return "0"
        prompt = f"""判断回答是否与标准答案语义一致。

题目: {query}
标准答案: {gt}
系统回答: {resp[:500]}

语义一致、核心事实吻合判 1，否则判 0。只输出数字。"""
        try:
            r = judge_client.responses.create(model="qwen3.6-flash", input=prompt)
            ans = (r.output_text or "").strip()
            return "1" if "1" in ans else "0"
        except Exception as e:
            print(f"  judge err: {e}")
            return ""

    print(f"⚖️ Agent 裁判 → {ANSWERS_FILE}")
    print(f"   共 {len(answers)} 题")
    print()

    # 并发裁判
    loop = asyncio.get_event_loop()
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        futures = [loop.run_in_executor(
            pool, judge_one, a["query"], a["gt_answer"], a.get("answer_agent", "")
        ) for a in answers]
        scores = loop.run_until_complete(asyncio.gather(*futures))

    for a, score in zip(answers, scores):
        a["correct_agent"] = score

    # 写回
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

    tt = len(answers)
    out = ANSWERS_FILE.replace(".jsonl", "_judged.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for a in answers:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

        summary = {"_type": "summary", "total": tt, "correct_agent": score_pct(answers, "correct_agent")}
        for cat in cat_names:
            items = by_cat[cat]
            summary[f"category_{cat}"] = {"count": len(items), "correct_agent": score_pct(items, "correct_agent")}
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    print(f"✅ 裁判完成 → {out}")
    print(f"\n📊 总计 {tt} 题")
    print(f"  correct_agent: {score_pct(answers, 'correct_agent')}")
    for cat in cat_names:
        items = by_cat[cat]
        print(f"  ▸ {cat} ({len(items)} 题): {score_pct(items, 'correct_agent')}")

    # 统计检索轮数
    rounds_list = [a.get("rounds", 0) for a in answers if a.get("rounds")]
    calls_list = [len(a.get("search_calls", [])) for a in answers]
    if rounds_list:
        print(f"\n📈 平均检索轮数: {sum(rounds_list)/len(rounds_list):.1f}")
        print(f"   平均搜索次数: {sum(calls_list)/len(calls_list):.1f}")

# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if MODE == "--infer-only":
        cmd_infer()
    elif MODE == "--judge-only":
        cmd_judge()
    else:
        cmd_infer()
        cmd_judge()
