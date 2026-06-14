#!/usr/bin/env python3
"""clean_crawled.py — 清理爬取数据：剥离导航 + 短行 + MD5 去重"""
import json, re, hashlib, sys, os

INPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crawled_chunks.jsonl")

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
    "系统安全","智能医学","信息科学与技术学院","Announcement",
    "Media","Campus","SEM News","SEM INSIGHTS","校园印象","传媒视角",
    "科研进展","科研成果","科研项目","设施资源","教职员工","行政团队",
    "教学平台","科研平台","教育培养","专业与课程体","本科教学培养",
    "研究生教学培","课题组介绍","课题组","查看更多","查看更多 > >",
    "阅读更多","Sem events","创管新知","SEM INSIGHTS",
}

def strip_nav(text):
    lines = text.split("\n")
    lines = [l for l in lines if l.strip() not in NAV]
    lines = [l for l in lines if not (len(l.strip()) < 15 and re.search(r'[\u4e00-\u9fff]', l))]
    lines = [l for l in lines if not re.match(r'^[\s\|\-\/\\\+=>\.·•→←↑↓\u2500-\u257f]+$', l)]
    deduped = []
    for l in lines:
        if not deduped or l.strip() != deduped[-1].strip():
            deduped.append(l)
    return "\n".join(deduped).strip()

def main():
    if not os.path.exists(INPUT):
        print(f"❌ 找不到: {INPUT}")
        sys.exit(1)

    with open(INPUT) as f:
        crawled = [json.loads(l) for l in f if l.strip()]
    print(f"原始: {len(crawled):,} chunks")

    # Phase 1: strip nav
    cleaned = []
    dropped_nav = 0
    for c in crawled:
        new = strip_nav(c["text"])
        if len(new) < 40:
            dropped_nav += 1
            continue
        c["text"] = new
        c["char_count"] = len(new)
        cleaned.append(c)
    print(f"去导航: {len(cleaned):,} (丢弃 {dropped_nav:,})")

    # Phase 2: MD5 dedup
    seen = {}
    deduped = []
    for c in cleaned:
        key = hashlib.md5(c["text"].encode()).hexdigest()
        if key not in seen:
            seen[key] = c
            deduped.append(c)
    dropped_dup = len(cleaned) - len(deduped)
    print(f"去重: {len(deduped):,} (丢弃 {dropped_dup:,})")

    with open(INPUT, "w", encoding="utf-8") as f:
        for c in deduped:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"\n✅ {INPUT} — {len(deduped):,} chunks")

if __name__ == "__main__":
    main()
