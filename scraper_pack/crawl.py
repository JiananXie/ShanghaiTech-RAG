#!/usr/bin/env python3
"""
crawl.py — Ultimate Link-following Crawler for ShanghaiTech Websites.

Features:
- Discovers and crawls ShanghaiTech subdomains automatically.
- Skips SIST (sist.shanghaitech.edu.cn) subpages (covered elsewhere).
- Prevents Chinese garbled text (auto-detects utf-8).
- Robust BFS Queue logic for deep crawling.
- Parses <base> tags to avoid relative dead links.
- Downloads and extracts text/tables from PDF files.
- Robust dual-parser (Trafilatura + BeautifulSoup) for maximum text yield.

Usage:
    python3 crawl.py --max-pages 5000 --depth 5
"""
import sys, os, io, json, re, time, hashlib, warnings

# ── 屏蔽第三方库的烦人警告 ──
warnings.filterwarnings("ignore")

# ── UTF-8 Encoding Safeguard ──
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except: pass
if hasattr(sys.stderr, "reconfigure"):
    try: sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except: pass

from collections import deque
from urllib.parse import urljoin, urlparse, urldefrag
from dataclasses import dataclass
from typing import Optional

import requests
from bs4 import BeautifulSoup

# ═══════════════════════════════════════════════════════════════
# Config & Constraints
# ═══════════════════════════════════════════════════════════════

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"}
TIMEOUT = 15          # seconds per request
RETRIES = 2           # retries on timeout
MAX_PAGES = 5000      # default max pages to crawl
MAX_DEPTH = 5         # default link-hop depth
OUTPUT_FILE = "crawled_chunks.jsonl"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
MAX_PDF_SIZE_MB = 50  # 防爆内存：跳过大于50MB的PDF

# ── Allowed & Excluded Domains ──
ALLOWED_DOMAINS = {
    "www.shanghaitech.edu.cn",
    "spst.shanghaitech.edu.cn",       # 物质
    "slst.shanghaitech.edu.cn",       # 生命
    "sem.shanghaitech.edu.cn",        # 创管
    "sca.shanghaitech.edu.cn",        # 创艺
    "bme.shanghaitech.edu.cn",        # 生医工
    "ihuman.shanghaitech.edu.cn",     # iHuman
    "siais.shanghaitech.edu.cn",      # 免化所
    "openinfo.shanghaitech.edu.cn",   # 信息公开
    "library.shanghaitech.edu.cn",    # 图书馆
    "career.shanghaitech.edu.cn",     # 就业
    "yanzhao.shanghaitech.edu.cn",    # 研招
}

EXCLUDED_DOMAINS = {
    "sist.shanghaitech.edu.cn",
    "faculty.sist.shanghaitech.edu.cn",
}

# 跳过的静态资源和非目标路径
SKIP_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".svg", ".mp4",
                 ".mp3", ".zip", ".rar", ".tar", ".gz", ".doc", ".docx", 
                 ".xls", ".xlsx", ".ppt", ".pptx", ".css", ".js", ".ico"}

# 跳过无意义或者涉及隐私、登录的页面
SKIP_PATTERNS = [
    re.compile(p) for p in [
        r"/login", r"/admin", r"/wp-admin", r"/wp-login", r"auth\.", 
        r"mail\.", r"jobs\.", r"egate", r"mailto:", r"tel:"
    ]
]

PDF_SKIP_KEYWORDS = [
    "nips", "iclr", "icml", "acl", "emnlp", "cvpr", "aaai", "ijcai",
    "neurips", "siggraph", "eccv", "iccv", "paper", "poster", "slides", "arxiv"
]

SEED_URLS = [
    "https://www.shanghaitech.edu.cn/",
    "https://spst.shanghaitech.edu.cn/",
    "https://slst.shanghaitech.edu.cn/",
    "https://sem.shanghaitech.edu.cn/",
    "https://sca.shanghaitech.edu.cn/",
    "https://bme.shanghaitech.edu.cn/",
    "https://ihuman.shanghaitech.edu.cn/",
    "https://siais.shanghaitech.edu.cn/",
]


# ═══════════════════════════════════════════════════════════════
# Helpers & Parsers
# ═══════════════════════════════════════════════════════════════

@dataclass
class CrawlStats:
    fetched: int = 0
    skipped: int = 0
    failed: int = 0
    chunks: int = 0

def is_pdf_url(url: str) -> bool:
    return ".pdf" in url.lower().split("?")[0]

def is_research_paper_url(url: str) -> bool:
    url_lower = url.lower()
    return any(kw in url_lower for kw in PDF_SKIP_KEYWORDS)

def should_crawl(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    
    domain = parsed.netloc.lower()
    domain_clean = domain.removeprefix("www.")
    
    for ex in EXCLUDED_DOMAINS:
        if domain_clean == ex or domain.endswith("." + ex):
            return False
            
    allowed_clean = {d.removeprefix("www.") for d in ALLOWED_DOMAINS}
    if domain_clean not in allowed_clean and domain not in ALLOWED_DOMAINS:
        if domain.endswith(".shanghaitech.edu.cn"):
            if "sist" in domain:
                return False
            ALLOWED_DOMAINS.add(domain)
            print(f"  [NEW Domain Discovered] {domain}")
        else:
            return False
            
    path_lower = parsed.path.lower()
    if any(path_lower.endswith(s) for s in SKIP_SUFFIXES):
        return False
        
    if any(p.search(url.lower()) for p in SKIP_PATTERNS):
        return False
        
    return True

def fetch_page(url: str) -> Optional[tuple[str, str]]:
    for attempt in range(RETRIES + 1):
        try:
            r = requests.get(url, timeout=TIMEOUT, headers=HEADERS, allow_redirects=True)
            if r.status_code == 200:
                ct = r.headers.get("content-type", "").lower()
                if "html" in ct or not ct:
                    # 【核心修复：防中文乱码】
                    if r.encoding and r.encoding.lower() == 'iso-8859-1':
                        r.encoding = r.apparent_encoding or 'utf-8'
                    return (r.text, r.url)
            return None
        except Exception:
            if attempt < RETRIES:
                time.sleep(1)
                continue
            return None
    return None

def extract_links(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    
    # 【核心修复：处理 <base> 标签防死链】
    base_tag = soup.find("base", href=True)
    if base_tag:
        base_url = urljoin(base_url, base_tag["href"])
        
    links = []
    for a in soup.find_all("a", href=True):
        href = a.get("href", "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        full = urljoin(base_url, href)
        full, _ = urldefrag(full)
        links.append(full)
    return links

def extract_text(html: str, url: str) -> Optional[str]:
    # 策略 1：使用 Trafilatura 提取纯正文
    try:
        import trafilatura
        text = trafilatura.extract(html, output_format="txt", include_links=False, include_images=False, url=url)
        if text and len(text.strip()) >= 50:
            return text.strip()
    except Exception:
        pass
        
    # 策略 2：回退到 BeautifulSoup（擅长提取师资列表、零散导航的文本）
    try:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
            tag.decompose()
        main = soup.find("article") or soup.find("main") or soup.find(class_=re.compile(r"content|article|main|body", re.I))
        container = main if main else soup
        text = container.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip() if len(text.strip()) >= 30 else None
    except Exception:
        return None

# ═══════════════════════════════════════════════════════════════
# PDF Handling
# ═══════════════════════════════════════════════════════════════

def download_pdf(url: str) -> Optional[str]:
    try:
        r = requests.get(url, stream=True, timeout=TIMEOUT, headers=HEADERS)
        if r.status_code != 200: return None
        
        # 防爆内存机制：限制最大下载大小
        content_length = int(r.headers.get('content-length', 0))
        if content_length > MAX_PDF_SIZE_MB * 1024 * 1024:
            return None
            
        fname = hashlib.md5(url.encode()).hexdigest()[:16] + ".pdf"
        fpath = os.path.join(os.path.dirname(os.path.abspath(__file__)) or ".", fname)
        with open(fpath, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        return fpath
    except Exception:
        return None

def parse_pdf_to_text(pdf_path: str, url: str) -> Optional[str]:
    try:
        import pdfplumber
        parts = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text: parts.append(text)
                # 尝试提取PDF中的表格内容（如课表、招生指标）
                for table in page.extract_tables() or []:
                    if table:
                        lines = [" | ".join([str(c or "").strip() for c in row]) for row in table if any(row)]
                        parts.append("\n[表格数据]\n" + "\n".join(lines) + "\n")
        result = "\n".join(parts)
        return result.strip() if len(result.strip()) >= 30 else None
    except ImportError:
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(pdf_path)
            parts = [page.extract_text() or "" for page in reader.pages]
            result = "\n".join(parts)
            return result.strip() if len(result.strip()) >= 30 else None
        except Exception:
            return None
    except Exception:
        return None
    finally:
        if os.path.exists(pdf_path):
            try: os.remove(pdf_path)
            except: pass


# ═══════════════════════════════════════════════════════════════
# Chunking & Formatting
# ═══════════════════════════════════════════════════════════════

# ── Navigation noise filter ──
# trafilatura often includes CMS nav menus as body text.
# Strip them BEFORE chunking so chunks are clean from the start.

_NAV_NOISE = {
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
    "附属学校", "附属幼儿园", "官方微信",
    "新闻动态", "学术活动", "通知", "学院新闻", "讲座活动", "学院活动",
    "招生动态", "远程答辩公示", "本硕博课程体系",
    "科研成果", "科研项目", "设施资源", "教职员工", "行政团队",
    "教学平台", "科研平台", "教育培养", "专业与课程体",
    "本科教学培养", "研究生教学培", "ENG", "导航", "ENGLISH",
    "MORE", "Notice", "News", "Activities", "Announcement",
    "Media", "Campus", "SEM News", "SEM INSIGHTS",
}


def _strip_nav(text: str) -> str:
    """Remove navigation-menu lines and dense short-line prefixes."""
    lines = text.split("\n")
    # Pass 1: remove exact-match nav lines
    lines = [l for l in lines if l.strip() not in _NAV_NOISE]
    # Pass 2: detect dense nav block at start
    # If first N lines are mostly <20 chars, strip them until we hit real content
    cut = 0
    for i, l in enumerate(lines[:20]):
        if len(l.strip()) < 20:
            cut = i + 1
        else:
            break
    if cut >= 8:  # >8 consecutive short lines = nav block
        lines = lines[cut:]
    # Pass 3: remove lines that are pure decoration
    lines = [l for l in lines if l.strip() and not re.match(
        r'^[\s\-\|/\\\+=>\.·•→←↑↓➤►◄▲▼◆◇○●□■☆★\u2500-\u257f]+$', l)]
    return "\n".join(lines)


def chunk_text(text: str, doc_id: int, title: str, url: str) -> list[dict]:
    chunks = []
    sentences = re.split(r'(?<=[。！？.!?\n])\s*', text)
    current, idx = "", 0
    
    for sent in sentences:
        if len(current) + len(sent) <= CHUNK_SIZE:
            current += sent
        else:
            if len(current.strip()) >= 20:
                chunks.append({
                    "id": 0, "document_id": doc_id, "chunk_index": idx,
                    "title": title, "url": url, "text": current.strip(), 
                    "char_count": len(current.strip())
                })
                idx += 1
            overlap_text = current[-CHUNK_OVERLAP:] if len(current) > CHUNK_OVERLAP else ""
            current = overlap_text + sent
            
    if len(current.strip()) >= 20:
        chunks.append({
            "id": 0, "document_id": doc_id, "chunk_index": idx,
            "title": title, "url": url, "text": current.strip(), 
            "char_count": len(current.strip())
        })
    return chunks

# ═══════════════════════════════════════════════════════════════
# Core BFS Crawler
# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════
# Core BFS Crawler (实时写入版)
# ═══════════════════════════════════════════════════════════════

def crawl(seed_urls: list[str], max_pages: int, max_depth: int, output_file: str) -> CrawlStats:
    stats = CrawlStats()
    seen_urls = set()
    doc_id = 1
    global_chunk_id = 1  # 全局维护一个递增的 chunk ID
    
    queue: deque[tuple[str, int, str]] = deque()
    for seed in seed_urls:
        seed, _ = urldefrag(seed)
        queue.append((seed, 0, "seed"))
        seen_urls.add(seed)
    
    print(f"\n🚀 Starting Crawl: {len(seed_urls)} seeds | Max Pages: {max_pages} | Max Depth: {max_depth}")
    print(f"💾 Real-time saving to: {output_file}")
    print("=" * 70)
    
    # 【核心修改 1】：在最外层打开文件，准备实时写入
    with open(output_file, "w", encoding="utf-8") as f_out:
        
        while queue and stats.fetched < max_pages:
            url, depth, parent_title = queue.popleft()
            
            if not should_crawl(url):
                stats.skipped += 1
                continue
                
            # ── 1. PDF Handling (SIST only — other colleges skip PDFs) ──
            if is_pdf_url(url):
                domain = urlparse(url).netloc
                if "sist" not in domain:
                    stats.skipped += 1
                    continue
                if is_research_paper_url(url):
                    stats.skipped += 1
                    continue
                pdf_path = download_pdf(url)
                if pdf_path is None:
                    stats.failed += 1
                    continue
                pdf_text = parse_pdf_to_text(pdf_path, url)
                if pdf_text:
                    pdf_text = _strip_nav(pdf_text)
                    page_title = os.path.basename(urlparse(url).path) or url
                    chunks = chunk_text(pdf_text, doc_id, page_title, url)
                    
                    # 【核心修改 2】：生成 chunks 后立即逐条赋予 ID 并写入文件
                    for c in chunks:
                        c["id"] = global_chunk_id
                        global_chunk_id += 1
                        f_out.write(json.dumps(c, ensure_ascii=False) + "\n")
                    f_out.flush()  # 强制刷入硬盘，防止程序突然崩溃导致缓存丢失
                    
                    stats.chunks += len(chunks)
                    stats.fetched += 1
                    doc_id += 1
                    print(f"  📄 [PDF] [D{depth}] {page_title[:45]} ({len(chunks)} chunks)")
                else:
                    stats.failed += 1
                continue
                
            # ── 2. HTML Handling ──
            result = fetch_page(url)
            if result is None:
                stats.failed += 1
                continue
                
            html, final_url = result
            final_url, _ = urldefrag(final_url)
            
            if final_url != url:
                if final_url in seen_urls:
                    continue
                seen_urls.add(final_url)
                
            stats.fetched += 1
            text = extract_text(html, final_url)
            
            try:
                soup = BeautifulSoup(html, "html.parser")
                page_title = (soup.title.string or url).strip()[:45] if soup.title else url[:45]
            except:
                page_title = url[:45]
                
            page_title = page_title.replace("\n", " ").replace("\r", " ")
            
            if text:
                text = _strip_nav(text)  # ← strip nav menus BEFORE chunking
                chunks = chunk_text(text, doc_id, page_title, final_url)
                
                # 【核心修改 3】：实时写入 HTML 提取的 chunks
                for c in chunks:
                    c["id"] = global_chunk_id
                    global_chunk_id += 1
                    f_out.write(json.dumps(c, ensure_ascii=False) + "\n")
                f_out.flush()  # 强制刷入硬盘
                
                stats.chunks += len(chunks)
                doc_id += 1
                domain = urlparse(final_url).netloc
                print(f"  ✅ [HTML] [D{depth}] {domain:<28s} | {len(chunks):>3d} chunks | {page_title}")
                
            # ── 3. Queue Expansion (Next Depth) ──
            if depth < max_depth and stats.fetched < max_pages:
                links = extract_links(html, final_url)
                for link in links:
                    if link not in seen_urls and should_crawl(link):
                        queue.append((link, depth + 1, page_title))
                        seen_urls.add(link)
                        
            if stats.fetched % 50 == 0:
                print(f"  🔄 Progress: {stats.fetched} pages crawled | {len(queue)} items in queue")
                
    print(f"\n{'='*70}")
    print(f"🎉 CRAWL COMPLETE")
    print(f"   Pages Fetched : {stats.fetched}")
    print(f"   Pages Failed  : {stats.failed}")
    print(f"   Chunks Gen.   : {stats.chunks}")
    print(f"   Unique URLs   : {len(seen_urls)}")
    print(f"   Saved File    : {output_file}")
    print(f"{'='*70}")
    
    return stats

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="ShanghaiTech Crawler")
    parser.add_argument("--max-pages", type=int, default=MAX_PAGES)
    parser.add_argument("--depth", type=int, default=MAX_DEPTH)
    args = parser.parse_args()
    
    # 调用 crawl，现在不需要捕获返回的 chunks 列表了
    stats = crawl(SEED_URLS, args.max_pages, args.depth, OUTPUT_FILE)
    
if __name__ == "__main__":
    main()