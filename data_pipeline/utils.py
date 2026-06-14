"""
Shared utilities: JSONL I/O, HTTP, URL helpers, noise filter.
"""
import json
import os
import re
import hashlib
import requests
from collections import Counter
from urllib.parse import urlparse
from .config import PDF_OUT, HTTP_HEADERS, HTTP_TIMEOUT, PDF_SKIP_KEYWORDS

# ═══════════════════════════════════════════════════════════════
# JSONL I/O
# ═══════════════════════════════════════════════════════════════

def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def save_jsonl(path: str, records: list[dict], reassign_ids: bool = True) -> None:
    if reassign_ids:
        for i, r in enumerate(records):
            r["id"] = i + 1
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ═══════════════════════════════════════════════════════════════
# HTTP
# ═══════════════════════════════════════════════════════════════

def fetch(url: str, timeout: int = HTTP_TIMEOUT):
    try:
        r = requests.get(url, timeout=timeout, headers=HTTP_HEADERS)
        return r if r.status_code == 200 else None
    except Exception:
        return None


def download_pdf(url: str) -> str | None:
    try:
        r = requests.get(url, timeout=30, headers=HTTP_HEADERS)
        if r.status_code != 200:
            return None
        fname = hashlib.md5(url.encode()).hexdigest()[:16] + ".pdf"
        fpath = os.path.join(PDF_OUT, fname)
        with open(fpath, "wb") as f:
            f.write(r.content)
        return fpath
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════
# URL helpers
# ═══════════════════════════════════════════════════════════════

def normalize_url(url: str) -> str:
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc}{p.path}"


def is_pdf_url(url: str) -> bool:
    return ".pdf" in url.lower()


def is_research_paper_url(url: str) -> bool:
    return any(kw in url.lower() for kw in PDF_SKIP_KEYWORDS)


def _domain_key(url: str) -> str:
    """Coarse domain bucket for noise-filter grouping."""
    for kw in ["spst.", "slst.", "sem.", "sca.", "bme."]:
        if kw in url:
            return kw.split(".")[0]
    return "main" if "www.shanghaitech.edu.cn" in url else "sist"


# ═══════════════════════════════════════════════════════════════
# Noise filter
# ═══════════════════════════════════════════════════════════════

_NOISE_PATS = [
    re.compile(r"^©\s.*"), re.compile(r"^Copyright\s.*"),
    re.compile(r"^\d{4}-\d{2}(-\d{2})?$"),
    re.compile(r"^更多[>+]*$"), re.compile(r"^[一二三四五六七八九十]$"),
    re.compile(r"^沪公网安备.*"), re.compile(r"^沪ICP备.*"),
    re.compile(r"^附属[学校幼儿园].*"), re.compile(r"^官方微信$"),
    re.compile(r"^上海市浦东新区.*"), re.compile(r"^上海市徐汇区.*"),
    re.compile(r"^(En|中文|English)$"),
    re.compile(r"^(图书馆|信息化)服务$"),
    re.compile(r"^访问\n?图书馆服务\n?访问\n?信息化服务$"),
]


def filter_noise(chunks: list[dict]) -> list[dict]:
    """Remove boilerplate lines (navigation menus) from chunks.

    Strategy:
    - For domains with MANY chunks (e.g. faculty.sist with 370K+), use
      frequency analysis: lines appearing in >50% of chunks are noise.
    - For domains with FEW chunks (< 50, e.g. spst, slst, main site),
      skip frequency analysis — trafilatura already cleaned them.
    - Always apply regex-based noise patterns (copyright lines, etc.).
    """
    # Split chunks into "large" vs "small" domains
    domain_chunks: dict[str, list[dict]] = {}
    for c in chunks:
        dom = _domain_key(c.get("url", ""))
        domain_chunks.setdefault(dom, []).append(c)

    cleaned = []

    for dom, dom_chunks in domain_chunks.items():
        n = len(dom_chunks)

        if n >= 50:
            # Large domain: frequency-based noise detection
            freq: Counter = Counter()
            for c in dom_chunks:
                seen = {l.strip() for l in c["text"].split("\n") if len(l.strip()) > 2}
                for line in seen:
                    freq[line] += 1
            # Line is noise if it appears in >50% of chunks in this domain
            noise_set = {l for l, cnt in freq.items() if cnt >= max(2, int(n * 0.50))}
        else:
            # Small domain (university pages, sister colleges):
            # trafilatura already extracted clean content — only apply regex patterns
            noise_set = set()

        for c in dom_chunks:
            lines = c["text"].split("\n")
            kept = []
            for line in lines:
                s = line.strip()
                if len(s) <= 2:
                    continue
                if s in noise_set:
                    continue
                if any(p.match(s) for p in _NOISE_PATS):
                    continue
                # Dedup consecutive identical lines
                if kept and s == kept[-1]:
                    continue
                kept.append(s)
            if kept:
                new_text = "\n".join(kept).strip()
                if len(new_text) >= 10:
                    c["text"] = new_text
                    c["char_count"] = len(new_text)
                    cleaned.append(c)

    return cleaned
