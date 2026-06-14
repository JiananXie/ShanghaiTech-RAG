"""
Data collectors: PDF discovery & parsing.
(University page scraping has moved to project-root build_kb.py)
"""
import os
import json
import requests
from tqdm import tqdm
from .config import DOCUMENTS_JSONL, DOC_ID_START_PDF, HTTP_HEADERS, HTTP_TIMEOUT
from .utils import download_pdf, is_pdf_url, is_research_paper_url
from .extractors import parse_pdf_to_text, build_chunks


# ═══════════════════════════════════════════════════════════════
# PDF collection
# ═══════════════════════════════════════════════════════════════

def collect_pdf_chunks() -> list[dict]:
    """Scan documents.jsonl, download & parse all relevant PDFs, return chunks."""
    pdf_urls: dict[str, str] = {}
    with open(DOCUMENTS_JSONL, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            url = doc.get("url", "")
            if not is_pdf_url(url) or is_research_paper_url(url):
                continue
            if url not in pdf_urls:
                pdf_urls[url] = doc.get("title", "") or os.path.basename(url)

    print(f"  Discovered {len(pdf_urls)} relevant PDFs")
    chunks = []
    doc_id = DOC_ID_START_PDF

    for url, title in tqdm(pdf_urls.items(), desc="  PDFs"):
        fpath = download_pdf(url)
        if not fpath:
            continue
        try:
            text = parse_pdf_to_text(fpath, title, url)
            if len(text.strip()) >= 50:
                chunks.extend(build_chunks(text, doc_id, title, url, "program_requirements_pdf"))
                doc_id += 1
        except Exception:
            pass

    print(f"  → {len(chunks)} chunks from {doc_id - DOC_ID_START_PDF} PDFs")
    return chunks
