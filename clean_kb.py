#!/usr/bin/env python3
"""clean_kb.py — 彻底清理知识库：剥离导航 + 按文本去重"""
import json, re, hashlib, sys, os

KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base", "chunks.jsonl")

# ═══ 导航词集合（从 SIST 页面提取的所有侧边栏项目）═══
NAV = {
    "首页","新闻","学校概况","活动","公告","科研进展","学校简介",
    "校务委员会","校领导","机构设置","大事记","影像报刊","联系我们",
    "院所设置","师资队伍","书院生活","教学培养","科学研究","学术期刊",
    "通知公告","科研基地","仪器平台","规章制度","成果转化","国际合作",
    "党群园地","招聘","招生","就业","招标","邮件","Egate","校历","图书馆",
    "信息公开","IT服务","人才招聘","资料下载","新闻信息","招生工作",
    "学院概况","学院介绍","院长寄语","顾问委员会","院务委员会","研究中心",
    "联合实验室","省部级研究中心","采购公告","EHS","最新动向","常用资料",
    "科研设备","常任教授","特聘教授","研究人员","支撑人员","行政人员",
    "学生培养","本科生培养","研究生培养","毕业答辩流程","培养方案",
    "培养与学位授予相关细则","远程答辩公示","本硕博课程体系",
    "本科生教学教务","研究生教学教务","技能培训","学生风采",
    "本科生招生","硕士研究生招生","博士研究生招生","暑期项目",
    "实习就业","宣讲会","企业导师","国际会议","Newsletter","国际交流",
    "年报","卓越讲座","青年论坛","En","中文","English","更多>>","更多+",
    "阅读更多","图书馆服务","信息化服务","访问","附属学校","附属幼儿园",
    "官方微信","新闻动态","学术活动","通知","学院新闻","讲座活动",
    "学院活动","ENG","导航","ENGLISH","MORE","Notice","News","Activities",
    "学校首页","首 页","招生Q&A","师生风采","通知公告","报考指南",
    "招生宣传","资料下载","研究生招生介绍一览","访问教授","使命和愿景",
    "视觉与数据智能","智能网络","后摩尔芯片","智慧电气","机器人",
    "系统安全","智能医学","信息科学与技术学院",
}

def strip_nav(text):
    """剥离导航行、短行、装饰行"""
    lines = text.split("\n")
    # 1) 去掉已知导航词
    lines = [l for l in lines if l.strip() not in NAV]
    # 2) 去掉含中文且 <15 字符的短行（菜单项）
    lines = [l for l in lines if not (len(l.strip()) < 15 and re.search(r'[\u4e00-\u9fff]', l))]
    # 3) 去掉纯符号行
    lines = [l for l in lines if not re.match(r'^[\s\|\-\/\\\+=>\.·•→←↑↓\u2500-\u257f]+$', l)]
    # 4) 连续去重
    deduped = []
    for l in lines:
        if not deduped or l.strip() != deduped[-1].strip():
            deduped.append(l)
    return "\n".join(deduped).strip()

def main():
    print("Loading KB...")
    with open(KB_PATH) as f:
        kb = [json.loads(l) for l in f if l.strip()]
    print(f"  原始: {len(kb):,} chunks")

    # Phase 1: strip nav
    cleaned = []
    dropped_nav = 0
    for c in kb:
        new_text = strip_nav(c["text"])
        if len(new_text) < 40:
            dropped_nav += 1
            continue
        c["text"] = new_text
        c["char_count"] = len(new_text)
        cleaned.append(c)
    print(f"  剥离导航后: {len(cleaned):,}（丢弃 {dropped_nav:,}）")

    # Phase 2: dedup by text content (same text → keep first, higher char_count wins)
    text_map = {}
    dropped_dup = 0
    for c in cleaned:
        key = hashlib.md5(c["text"].encode()).hexdigest()
        if key in text_map:
            # Keep the one with more chars (fuller content)
            if len(c["text"]) > len(text_map[key]["text"]):
                text_map[key] = c
            dropped_dup += 1
        else:
            text_map[key] = c
    final = list(text_map.values())
    print(f"  去重后: {len(final):,}（丢弃重复 {dropped_dup:,}）")

    # Phase 3: re-ID and save
    with open(KB_PATH, "w", encoding="utf-8") as f:
        for i, c in enumerate(final):
            c["id"] = i + 1
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"\n✅ {KB_PATH} — {len(final):,} chunks")
    print(f"   丢弃导航: {dropped_nav:,}  丢弃重复: {dropped_dup:,}")
    print(f"\n下一步: EMBED_MODEL=qwen3-4b conda run -n rag python3 retrieval.py build")

if __name__ == "__main__":
    main()
