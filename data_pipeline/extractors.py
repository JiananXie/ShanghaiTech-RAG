"""
Content extractors: HTML → text, PDF → text, text chunking.
"""
import re
import trafilatura
import pdfplumber
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_SEPARATORS

# ═══════════════════════════════════════════════════════════════
# Text splitter (singleton)
# ═══════════════════════════════════════════════════════════════

_splitter = None

def _get_splitter():
    global _splitter
    if _splitter is None:
        _splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
            separators=CHUNK_SEPARATORS,
        )
    return _splitter


def build_chunks(text: str, doc_id: int, title: str, url: str, category: str) -> list[dict]:
    """Split text into standard-format chunk dicts."""
    chunks = []
    for i, chunk in enumerate(_get_splitter().split_text(text)):
        chunks.append({
            "id": 0, "document_id": doc_id, "chunk_index": i,
            "title": title, "url": url, "category": category,
            "text": chunk, "char_count": len(chunk),
        })
    return chunks


# ═══════════════════════════════════════════════════════════════
# HTML → clean plain text
# ═══════════════════════════════════════════════════════════════

def clean_html_to_text(html_bytes: bytes) -> str:
    """Extract clean plain text from raw HTML bytes.  No Markdown, no nav noise."""
    # Pass 1: trafilatura (handles encoding detection from bytes)
    try:
        text = trafilatura.extract(
            html_bytes, output_format="txt",
            include_links=False, include_images=False,
        )
        if text and len(text.strip()) >= 50:
            return _post_clean(text)
    except Exception:
        pass

    # Pass 2: BeautifulSoup fallback (with encoding robustness)
    try:
        # Try common encodings if bytes look garbled
        html_str = None
        for enc in ["utf-8", "gb2312", "gbk", "gb18030", "latin-1"]:
            try:
                html_str = html_bytes.decode(enc)
                if any("\u4e00" <= c <= "\u9fff" for c in html_str[:2000]):
                    break  # found Chinese chars → correct encoding
            except (UnicodeDecodeError, ValueError):
                continue
        if html_str is None:
            html_str = html_bytes.decode("utf-8", errors="replace")

        soup = BeautifulSoup(html_str, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
            tag.decompose()
        for tag in soup.find_all(class_=lambda c: c and any(
            kw in str(c).lower() for kw in ("icon", "fa-", "iconfont")
        )):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        return _post_clean(text)
    except Exception:
        return ""


def _post_clean(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ═══════════════════════════════════════════════════════════════
# PDF → text + tables
# ═══════════════════════════════════════════════════════════════

def parse_pdf_to_text(pdf_path: str, title: str, source_url: str) -> str:
    """Extract text and tables from a PDF file."""
    parts = [f"文档标题: {title}\n来源: {source_url}\n"]
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                parts.append(text)
            for table in page.extract_tables() or []:
                if table and any(any(c for c in row if c) for row in table):
                    lines = [" | ".join([str(c or "") for c in row]) for row in table]
                    parts.append("\n[表格]\n" + "\n".join(lines) + "\n")
    return "\n".join(parts)
