#!/usr/bin/env python3
"""
build_kb.py — One-stop knowledge base builder for ShanghaiTech RAG.

Usage:
    python3 build_kb.py              # Full build (Phase 1 + 2 + 3)
    python3 build_kb.py --scrape-only  # Only scrape university pages (Phase 2)
    python3 build_kb.py --from-cache   # Skip Phase 1, use existing SIST cache

Output:  knowledge_base/chunks.jsonl  (the single source of truth)

Architecture:
  Phase 1 — Clean raw SIST HTML files → chunks (cached as cleaned_chunks_pure.jsonl)
  Phase 2 — Scrape university & sister college pages → chunks
  Phase 3 — Merge all chunks → filter noise → save to knowledge_base/
"""
import sys, os, json, re, argparse
from collections import Counter

# Ensure we can import from data_pipeline/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_pipeline.config import (
    PROJECT_ROOT, SIST_DATA, DOCUMENTS_JSONL,
    CLEANED_PURE, FINAL_CHUNKS, KB_DIR,
    HTTP_TIMEOUT, HTTP_HEADERS, CHUNK_SIZE, CHUNK_OVERLAP,
)
from data_pipeline.extractors import clean_html_to_text, build_chunks
from data_pipeline.utils import load_jsonl, save_jsonl, filter_noise

# ═══════════════════════════════════════════════════════════════
# Phase 1 — Clean raw SIST HTML
# ═══════════════════════════════════════════════════════════════

def phase1_clean_sist_html(force: bool = False) -> list[dict]:
    """Clean all raw HTML files referenced by documents.jsonl → chunks."""
    if not force and os.path.exists(CLEANED_PURE):
        chunks = load_jsonl(CLEANED_PURE)
        if chunks:
            print(f"✅ Phase 1: using cached {len(chunks):,} chunks from {CLEANED_PURE}")
            return chunks

    print("=" * 60)
    print("Phase 1 — Clean raw SIST HTML files")
    print("=" * 60)

    docs = load_jsonl(DOCUMENTS_JSONL)
    print(f"  {len(docs)} document records")

    all_chunks, skipped = [], 0
    for doc in docs:
        raw_rel = doc.get("raw_path")
        if not raw_rel:
            skipped += 1; continue
        raw_path = os.path.join(SIST_DATA, raw_rel.replace("\\", "/"))
        if not os.path.exists(raw_path):
            skipped += 1; continue
        try:
            with open(raw_path, "rb") as fh:
                html_bytes = fh.read()
        except Exception:
            skipped += 1; continue

        text = clean_html_to_text(html_bytes)
        if not text or len(text) < 10:
            skipped += 1; continue

        full_text = f"文档标题: {doc.get('title', 'Unknown')}\n\n{text}"
        all_chunks.extend(build_chunks(
            full_text, doc_id=doc["id"],
            title=doc.get("title", ""), url=doc.get("url", ""),
            category=doc.get("category", "general"),
        ))

    save_jsonl(CLEANED_PURE, all_chunks)
    print(f"  → {len(all_chunks):,} chunks  (skipped {skipped})")
    return all_chunks


# ═══════════════════════════════════════════════════════════════
# Phase 2 — Scrape university & sister college pages
# ═══════════════════════════════════════════════════════════════

def _fetch_page(url: str, retries: int = 3, timeout: int = 15) -> str | None:
    """Fetch URL with retries, extract clean text via trafilatura."""
    import requests
    import trafilatura
    from bs4 import BeautifulSoup
    import re
    import time

    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout, headers=HTTP_HEADERS)
            if r.status_code == 410:
                return None  # page gone, don't retry
            if r.status_code != 200:
                if attempt < retries - 1:
                    time.sleep(1)
                    continue
                return None

            # Primary: trafilatura
            text = trafilatura.extract(
                r.content, output_format="txt",
                include_links=False, include_images=False,
            )
            if text and len(text.strip()) >= 60:
                return text.strip()

            # Fallback: BeautifulSoup (some pages have non-standard HTML)
            soup = BeautifulSoup(r.content, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()
            main = soup.find("article") or soup.find("main") or \
                   soup.find(class_=re.compile(r"content|article|main|body", re.I))
            container = main if main else soup
            text = container.get_text(separator="\n", strip=True)
            text = re.sub(r"\n{3,}", "\n\n", text)
            return text.strip() if len(text.strip()) >= 60 else None

        except requests.exceptions.Timeout:
            if attempt < retries - 1:
                print(f"    ⏳ retry {attempt+2}/{retries} for {url[:60]}...")
                time.sleep(2)
                continue
            return None
        except Exception:
            if attempt < retries - 1:
                time.sleep(1)
                continue
            return None
    return None


# ── Target pages: hand-picked to cover the 100 test questions ──
# Note: SIST subpages (education, research, faculty) are already covered
# by Phase 1's offline HTML. Phase 2 focuses on university-wide and
# sister-college pages that are NOT in the SIST crawl.
#
# Each page is fetched with 3 retries × 15s timeout.
# Failed pages (timeout/410) are silently skipped — the pipeline
# is designed to run on the AI platform with full network access.

TARGET_PAGES: list[tuple[str, str, str]] = [
    # ═══ University main site ═══
    ("上海科技大学-首页",        "https://www.shanghaitech.edu.cn/",                  "university"),
    ("上海科技大学-组织架构",    "https://www.shanghaitech.edu.cn/jgsz/list.htm",     "university"),
    ("上海科技大学-招生信息",    "https://www.shanghaitech.edu.cn/zs/list.htm",       "admission"),
    ("上海科技大学-信息公开",    "https://www.shanghaitech.edu.cn/xxgk/list.htm",     "university"),
    ("上海科技大学-教务处",      "https://www.shanghaitech.edu.cn/jwc/list.htm",      "university"),
    ("上海科技大学-研究生院",    "https://www.shanghaitech.edu.cn/yjs/list.htm",      "university"),
    ("上海科技大学-国际合作",    "https://www.shanghaitech.edu.cn/gjhz/list.htm",     "university"),

    # ═══ Research institutes (own subdomains, same pattern as sister colleges) ═══
    ("iHuman研究所",             "https://ihuman.shanghaitech.edu.cn/",              "research"),
    ("免疫化学研究所(SIAIS)",    "https://siais.shanghaitech.edu.cn/",               "research"),

    # ═══ SIST (re-fetch homepage; subpages covered by Phase 1) ═══
    ("SIST-信息科学与技术学院",  "https://sist.shanghaitech.edu.cn/",                "school_info"),

    # ═══ Sister colleges — homepage + key subpages ═══
    # SPST 物质科学与技术学院
    ("SPST-首页",               "https://spst.shanghaitech.edu.cn/",                "university"),
    ("SPST-学院概况",           "https://spst.shanghaitech.edu.cn/xygk/list.htm",   "university"),
    ("SPST-人才培养",           "https://spst.shanghaitech.edu.cn/rcpy/list.htm",   "university"),
    ("SPST-招生信息",           "https://spst.shanghaitech.edu.cn/zsxx/list.htm",   "admission"),
    ("SPST-科学研究",           "https://spst.shanghaitech.edu.cn/kxyj/list.htm",   "research"),
    # SLST 生命科学与技术学院
    ("SLST-首页",               "https://slst.shanghaitech.edu.cn/",                "university"),
    ("SLST-学院概况",           "https://slst.shanghaitech.edu.cn/xygk/list.htm",   "university"),
    ("SLST-人才培养",           "https://slst.shanghaitech.edu.cn/rcpy/list.htm",   "university"),
    ("SLST-招生信息",           "https://slst.shanghaitech.edu.cn/zsxx/list.htm",   "admission"),
    # SEM 创业与管理学院
    ("SEM-首页",                "https://sem.shanghaitech.edu.cn/",                 "university"),
    ("SEM-学院概况",            "https://sem.shanghaitech.edu.cn/xygk/list.htm",    "university"),
    ("SEM-人才培养",            "https://sem.shanghaitech.edu.cn/rcpy/list.htm",    "university"),
    # SCA 创意与艺术学院
    ("SCA-首页",                "https://sca.shanghaitech.edu.cn/",                 "university"),
    ("SCA-学院概况",            "https://sca.shanghaitech.edu.cn/xygk/list.htm",    "university"),
    ("SCA-人才培养",            "https://sca.shanghaitech.edu.cn/rcpy/list.htm",    "university"),
    # BME 生物医学工程学院
    ("BME-首页",                "https://bme.shanghaitech.edu.cn/",                 "university"),
    ("BME-学院概况",            "https://bme.shanghaitech.edu.cn/xygk/list.htm",    "university"),
    ("BME-人才培养",            "https://bme.shanghaitech.edu.cn/rcpy/list.htm",    "university"),
    ("BME-招生信息",            "https://bme.shanghaitech.edu.cn/zsxx/list.htm",    "admission"),
]


def phase2_scrape_university(doc_id_start: int = 9000) -> list[dict]:
    """Scrape university & sister college pages → chunks."""
    print("\n" + "=" * 60)
    print(f"Phase 2 — Scrape {len(TARGET_PAGES)} target pages")
    print("=" * 60)

    all_chunks = []
    doc_id = doc_id_start
    ok_pages = 0

    for title, url, category in TARGET_PAGES:
        text = _fetch_page(url)
        if text and len(text) >= 60:
            full = f"文档标题: {title}\n来源: {url}\n\n{text}"
            chunks = build_chunks(full, doc_id, title, url, category)
            all_chunks.extend(chunks)
            print(f"  ✅ {title}: {len(chunks)} chunks ({len(text):,} chars)")
            doc_id += 1
            ok_pages += 1
        else:
            print(f"  ⏭️  {title}: unreachable (timeout/410/empty)")

    print(f"\n  → {len(all_chunks)} chunks from {ok_pages}/{len(TARGET_PAGES)} pages")
    return all_chunks


# ═══════════════════════════════════════════════════════════════
# Phase 3 — Merge & filter → final knowledge base
# ═══════════════════════════════════════════════════════════════

# ── Navigation noise patterns ──
# trafilatura sometimes includes CMS nav menus as content.
# These lines are almost always <15 chars and appear as a dense block.
_NAV_LINES = {
    "首页", "新闻", "学校概况", "活动", "公告", "科研进展",
    "学校简介", "校务委员会", "校领导", "机构设置", "大事记", "影像报刊",
    "院所设置", "师资队伍", "书院生活", "教学培养", "科学研究",
    "学术期刊", "通知公告", "科研基地", "仪器平台", "规章制度",
    "成果转化", "国际合作", "党群园地", "招聘", "招生", "就业", "招标",
    "邮件", "Egate", "校历", "图书馆", "信息公开", "IT服务", "联系我们",
    "人才招聘", "资料下载", "新闻信息", "招生工作",
    "学院概况", "学院介绍", "院长寄语", "顾问委员会", "院务委员会",
    "研究中心", "联合实验室", "省部级研究中心", "采购公告", "EHS",
    "最新动向", "常用资料", "科研设备", "常任教授", "特聘教授",
    "研究人员", "支撑人员", "行政人员", "学生培养",
    "本科生培养", "研究生培养", "毕业答辩流程", "培养方案",
    "本科生教学教务", "研究生教学教务", "技能培训", "学生风采",
    "本科生招生", "硕士研究生招生", "博士研究生招生",
    "暑期项目", "实习就业", "宣讲会", "企业导师",
    "国际会议", "Newsletter", "国际交流", "年报", "卓越讲座",
    "青年论坛", "En", "中文", "English", "更多>>", "更多+",
    "阅读更多", "图书馆服务", "信息化服务", "访问",
    "附属学校", "附属幼儿园", "官方微信", "视觉与数据智能",
    "智能网络", "后摩尔芯片", "智慧电气", "机器人", "系统安全", "智能医学",
    "新闻动态", "学术活动", "通知", "学院新闻", "讲座活动", "学院活动",
    "招生信息", "招生动态", "培养与学位授予相关细则", "远程答辩公示",
    "本硕博课程体系", "科学研究", "科研成果", "科研项目",
    "设施资源", "教职员工", "行政团队", "教学平台", "科研平台",
    "教育培养", "专业与课程体", "本科教学培养", "研究生教学培",
    "ENG", "导航", "MORE", "Notice", "News", "Activities",
}


def _strip_nav_lines(text: str) -> str:
    """Remove known navigation-menu lines from text.
    Also strips dense blocks of very short lines at the start of text."""
    lines = text.split("\n")
    # Pass 1: remove known nav lines
    lines = [l for l in lines if l.strip() not in _NAV_LINES]
    # Pass 2: if the first 15 lines are mostly short (<20 chars), strip them
    prefix_end = 0
    short_count = 0
    for i, l in enumerate(lines[:15]):
        if len(l.strip()) < 20:
            short_count += 1
        else:
            prefix_end = i
            break
    if short_count >= 8:  # >50% of first 15 lines are short → nav block
        lines = lines[prefix_end:] if prefix_end > 0 else lines[short_count:]
    # Pass 3: remove lines that are purely punctuation or whitespace
    lines = [l for l in lines if l.strip() and not re.match(r'^[\s\-\|/\\\+=>\.·•→←↑↓➤►◄▲▼◆◇○●□■☆★]+$', l)]
    return "\n".join(lines)


def _clean_crawled_chunks(chunks: list[dict]) -> list[dict]:
    """Pre-clean crawled chunks: strip nav noise from each chunk's text."""
    cleaned = []
    for c in chunks:
        new_text = _strip_nav_lines(c["text"])
        if len(new_text) >= 30:
            c["text"] = new_text
            c["char_count"] = len(new_text)
            cleaned.append(c)
    return cleaned


def phase3_merge(sist_chunks: list[dict], uni_chunks: list[dict]) -> list[dict]:
    """Merge SIST chunks + university chunks, apply noise filter, save."""
    print("\n" + "=" * 60)
    print("Phase 3 — Merge & filter")
    print("=" * 60)

    # Pre-clean crawled chunks (strip navigation menus)
    uni_cleaned = _clean_crawled_chunks(uni_chunks)
    nav_removed = len(uni_chunks) - len(uni_cleaned)
    if nav_removed:
        print(f"  Nav strip: {len(uni_chunks)} → {len(uni_cleaned)} chunks ({nav_removed} nav-only removed)")

    merged = sist_chunks + uni_cleaned
    print(f"  Before merge: SIST={len(sist_chunks):,} + uni={len(uni_cleaned):,}")
    print(f"  Merged: {len(merged):,} chunks")

    cleaned = filter_noise(merged)
    removed = len(merged) - len(cleaned)
    print(f"  After noise filter: {len(cleaned):,} chunks ({removed} removed)")

    # Category breakdown
    cats = Counter(c.get("category", "?") for c in cleaned)
    print("\n  Category breakdown:")
    for cat, cnt in cats.most_common():
        bar = "█" * max(1, min(30, int(cnt / len(cleaned) * 30)))
        print(f"    {cat:<25s} {cnt:>8,}  {bar}")

    # Save
    save_jsonl(FINAL_CHUNKS, cleaned)
    print(f"\n  ✅ Saved to {FINAL_CHUNKS}")
    return cleaned


# ═══════════════════════════════════════════════════════════════
# Main entry
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="ShanghaiTech RAG Knowledge Base Builder")
    parser.add_argument("--scrape-only", action="store_true",
                        help="Only run Phase 2 (university scraping) and Phase 3 (merge)")
    parser.add_argument("--from-cache", action="store_true",
                        help="Skip Phase 1, use existing SIST cache")
    parser.add_argument("--force-phase1", action="store_true",
                        help="Force re-run Phase 1 even if cache exists")
    parser.add_argument("--import-crawled", type=str, default=None,
                        help="Import chunks from external crawler (scraper_pack/crawled_chunks.jsonl)")
    args = parser.parse_args()

    print("\n" + "█" * 55)
    print("  ShanghaiTech RAG — Knowledge Base Builder")
    print("█" * 55)
    print(f"  Output: {FINAL_CHUNKS}")

    os.makedirs(KB_DIR, exist_ok=True)

    # Phase 1
    if args.scrape_only:
        sist_chunks = load_jsonl(CLEANED_PURE)
        print(f"✅ Using cached SIST data: {len(sist_chunks):,} chunks")
    elif args.from_cache:
        sist_chunks = load_jsonl(CLEANED_PURE)
        print(f"✅ Using cached SIST data: {len(sist_chunks):,} chunks")
    else:
        sist_chunks = phase1_clean_sist_html(force=args.force_phase1)

    # Phase 2: university scraping OR import from external crawler
    if args.import_crawled:
        print(f"\n📥 Importing crawled chunks from: {args.import_crawled}")
        uni_chunks = load_jsonl(args.import_crawled)
        # Reassign document_ids to avoid collision
        max_id = max((c.get("document_id", 0) for c in sist_chunks), default=0)
        for c in uni_chunks:
            max_id += 1
            c["document_id"] = max_id
            if "category" not in c:
                c["category"] = "university"
        print(f"  → {len(uni_chunks):,} chunks imported")
    else:
        print(f"  Timeout: {HTTP_TIMEOUT}s per page")
        uni_chunks = phase2_scrape_university()

    # Phase 3
    final = phase3_merge(sist_chunks, uni_chunks)

    print("\n" + "=" * 55)
    print(f"  🎉 DONE — {len(final):,} chunks ready in knowledge_base/")
    print("=" * 55)
    print("\n  Next: python3 retrieval.py build   # rebuild FAISS index")
    print()

    return final


if __name__ == "__main__":
    main()
