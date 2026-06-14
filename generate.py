"""
generate.py — 基于 web_search + web_extractor 自动生成 RAG 评测数据集。

新流程：模型先搜索 → 抓取全文 → 基于真实内容生成 QA 对。
使用 OpenAI Responses API（支持 web_extractor 全文抓取）。

Usage:
    pip install openai tqdm
    python3 generate.py
"""
import os
import json
import re
from openai import OpenAI
from tqdm import tqdm

# ── 配置 ──
API_KEY = ""
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen3.7-max"  # 支持 web_search + web_extractor

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


def extract_json_array(text: str) -> list:
    """从模型回复中提取 JSON 数组"""
    try:
        match = re.search(r'\[(.*?)\]', text, re.DOTALL)
        if match:
            return json.loads("[" + match.group(1) + "]")
    except Exception:
        pass
    return []

CATEGORIES = {
    "Factual": "事实型：单个客观数据点（人数、日期、学制、GPA门槛等）",
    "Multi-hop": "多跳推理：第一步答案决定第二步。如'信息学院院长博士毕业于哪所大学?'需先查院长是谁再查其博士院校。禁止两个独立问题拼接'）",
    "Time-sensitive": "时效型：含特定时间节点（2024级、本学期、截止日期等）",
    "Comparative": "对比型：两个事物的客观差异（学硕vs专硕的毕业要求、CS vs EE的课程）",
    "Conditional": "条件型：给出前提条件后推荐（'想做AI方向有哪些导师？''GPA 3.5能转CS吗？'）"
}

# ── 每个类别的探索主题（让模型先搜索这些领域，再基于结果出题）──
EXPLORE_TOPICS = {
    "Factual": "上海科技大学 信息科学与技术学院 学院概况 专业设置 本科 硕士 博士 学制 学位点 招生人数 毕业要求",
    "Multi-hop": "上海科技大学 信息科学与技术学院 师资队伍 教授 导师 博士毕业院校 课程先修要求 培养方案 研究方向 实验室 研究中心",
    "Time-sensitive": "上海科技大学 信息科学与技术学院 2024级 2025年 2026年 招生简章 夏令营 推免 截止日期 报名时间 复试 专业分流 招生简章 开学时间 答辩时间 选课时间",
    "Comparative": "上海科技大学 信息科学与技术学院 学硕 专硕 培养方案 学分 CS EE 课程对比 毕业要求 本科专业 电子信息 计算机",
    "Conditional": "上海科技大学 信息科学与技术学院 研究方向 导师 机器人 AI 计算机视觉 NLP FPGA 类脑计算 选课 转专业要求 科研项目",
}

def explore_and_generate(category_name: str, topic: str, num_questions: int) -> list[dict]:
    """使用 web_search + web_extractor 生成 QA 对。"""
    
    multihop_rule = ""
    if category_name == "Multi-hop":
        multihop_rule = """
【多跳题型特殊规则——极其重要！！】：
真正的多跳问题必须满足：第二步的答案依赖于第一步。先做第一步才知道第二步该查什么，第一步的答案绝对不可以直接出现在题目中，比如XX课程的先修课程春学期老师是谁，你绝对不能在题目中直接给出先修课程的名字。

✅ 真多跳举例：
  - "《深度学习》任课老师的博士毕业于哪所大学？" → 先查任课老师，再查老师背景
  - "《深度学习》秋季课程的主讲教师目前属于信息学院哪个研究中心？" → 先查任课老师，再查属于哪个中心
  - "《机器学习》先修课程的学分是多少？" → 先查机器学习的先修课程是什么，再查该课程学分

❌ 假多跳举例（禁止——这是两个独立问题拼接）：
  - "XX教授博士毕业于哪所大学？他担任什么职务？"
  - "XX教授在哪个研究中心？研究方向是什么？"
  - "信息学院有多少教授？其中多少有海外经历？"
  - "博士学制几年？直博学制几年？"
"""

    prompt = f"""你是一个专业的测试集生成助手。搜索上科大官网（shanghaitech.edu.cn），抓取页面，基于真实数据生成 {num_questions} 个多元化的客观问答对（同表达只改了个对象或参数的问题最多只允许出现一次），要求8-25字以内，题目尽量简单。

【搜索主题】：{topic}
【题型】：{category_name}
{multihop_rule}
【输出格式】：
每个题目输出三个字段：query（问题）、gt_answer（答案）、reason（为什么这个题属于"当前题型"的一两句话解释）。
严格输出 JSON 数组：
[{{"query": "...", "gt_answer": "...", "reason": "该题属于{category_name}，因为..."}}, ...]

【reason 字段示例】：
- 事实型："该题只查询单个客观数据点（本科专业数量），不涉及推理或对比。"
- 多跳型："需先查院长是谁，再查该人的博士毕业院校，第二步依赖第一步的结果。"
- 对比型："需要比较学硕和专硕的毕业学分差异，涉及两个不同对象的客观数据对比。"
- 条件型："给定'想做AI方向'这一前提条件，需要据此推荐匹配的导师，属于条件筛选。"
- 时效型："问题涉及2024级这一特定时间节点，查询的是具有时效性的截止日期。"
"""
    try:
        response = client.responses.create(
            model=MODEL_NAME,
            input=prompt,
            tools=[
                {"type": "web_search"},
                {"type": "web_extractor"},
            ],
        )
        content = response.output_text
        qa_pairs = extract_json_array(content)
        results = []
        for item in qa_pairs:
            if isinstance(item, dict) and "query" in item and "gt_answer" in item:
                a = item["gt_answer"]
                if isinstance(a, str) and len(a) >= 3 and not any(
                    kw in a for kw in ["未找到", "未公开", "没有明确", "未查到"]):
                    # 保留 reason 字段
                    if "reason" not in item:
                        item["reason"] = ""
                    results.append(item)
        return results
    except Exception as e:
        print(f"[-] 探索生成异常: {e}")
        return []

def main():
    print("==================================================")
    print("开始生成 RAG 评测数据集（web_search + web_extractor）")
    print(f"模型: {MODEL_NAME} | API: {BASE_URL}")
    print("==================================================")
    
    output_file = os.path.join("datasets", "test.jsonl")
    os.makedirs("datasets", exist_ok=True)
    target_per_category = 20
    
    if os.path.exists(output_file):
        os.remove(output_file)
    
    for cat_name, cat_desc in CATEGORIES.items():
        topic = EXPLORE_TOPICS[cat_name]
        print(f"\n开始收集【{cat_name}】类别 (目标: {target_per_category} 题)...")
        print(f"  探索主题: {topic[:80]}...")
        
        valid_cases = []
        retry_count = 0
        max_retries = 5
        
        pbar = tqdm(total=target_per_category, desc=f"  {cat_name}", unit="题")
        
        while len(valid_cases) < target_per_category and retry_count < max_retries:
            needed = target_per_category - len(valid_cases)
            print(f"   [Round {retry_count+1}] 搜索+抓取+生成 {needed} 个问答对...")
            
            qa_pairs = explore_and_generate(cat_name, topic, num_questions=needed + 3)
            
            if not qa_pairs:
                retry_count += 1
                continue
            
            for pair in qa_pairs:
                if len(valid_cases) >= target_per_category:
                    break
                test_case = {
                    "category": cat_name,
                    "query": pair["query"],
                    "gt_answer": pair["gt_answer"],
                    "reason": pair.get("reason", ""),
                    "gt_url": ""
                }
                valid_cases.append(test_case)
                with open(output_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(test_case, ensure_ascii=False) + "\n")
                pbar.update(1)
                tqdm.write(f"   ✅ Q: {pair['query'][:40]}...")
            
            retry_count = 0  # reset on success
        
        pbar.close()
        print(f" ✅ 【{cat_name}】{len(valid_cases)} 题收集完毕！")
            
    print(f"\n✅ 全部完成 → {output_file}")

if __name__ == "__main__":
    main()