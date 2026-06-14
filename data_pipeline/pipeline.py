"""
Pipeline orchestrator — single entry point for the full data collection flow.

Usage:
    from data_pipeline.pipeline import run
    run()
"""
import os
import json
import sys

from .config import (
    DOCUMENTS_JSONL, CLEANED_PURE, FINAL_CHUNKS, SIST_DATA,
)
from .utils import load_jsonl, save_jsonl, filter_noise
from .extractors import clean_html_to_text, build_chunks
from .collectors import collect_pdf_chunks


# ---------------------------------------------------------------------------
# Phase 1 — clean raw HTML
# ---------------------------------------------------------------------------
def _phase_clean_html() -> list[dict]:
    """Read each HTML file referenced by documents.jsonl, extract clean text, chunk."""
    print("=" * 60)
    print("PHASE 1 — Clean raw HTML files")
    print("=" * 60)

    docs = load_jsonl(DOCUMENTS_JSONL)
    print(f"  Loaded {len(docs)} document records")

    all_chunks = []
    skipped = 0

    for doc in docs:
        raw_rel = doc.get("raw_path")
        if not raw_rel:
            skipped += 1
            continue

        raw_path = os.path.join(SIST_DATA, raw_rel.replace("\\", "/"))
        if not os.path.exists(raw_path):
            skipped += 1
            continue

        try:
            with open(raw_path, "rb") as fh:
                html_bytes = fh.read()
        except Exception:
            skipped += 1
            continue

        text = clean_html_to_text(html_bytes)
        if not text or len(text) < 10:
            skipped += 1
            continue

        full_text = f"文档标题: {doc.get('title', 'Unknown')}\n\n{text}"
        all_chunks.extend(
            build_chunks(
                full_text,
                doc_id=doc["id"],
                title=doc.get("title", ""),
                url=doc.get("url", ""),
                category=doc.get("category", "general"),
            )
        )

    save_jsonl(CLEANED_PURE, all_chunks)
    print(f"  → {len(all_chunks)} chunks saved to {CLEANED_PURE}")
    print(f"  (skipped {skipped} empty documents)")
    return all_chunks


# ---------------------------------------------------------------------------
# Phase 2 — collect external data (PDFs only; uni scraping is in build_kb.py)
# ---------------------------------------------------------------------------
def _phase_collect_external() -> list[dict]:
    print("\n" + "=" * 60)
    print("PHASE 2 — Collect external data (PDFs)")
    print("=" * 60)

    pdf_chunks = collect_pdf_chunks()
    print(f"\n  PDF: {len(pdf_chunks)} chunks")
    return pdf_chunks


# ---------------------------------------------------------------------------
# Phase 3 — merge & filter
# ---------------------------------------------------------------------------
def _phase_merge_and_filter(existing: list[dict], pdf_chunks: list[dict]) -> list[dict]:
    print("\n" + "=" * 60)
    print("PHASE 3 — Merge & noise filter")
    print("=" * 60)

    merged = existing + pdf_chunks
    print(f"  Before merge: existing={len(existing)} + PDF={len(pdf_chunks)}")
    print(f"  Merged: {len(merged)} chunks")

    cleaned = filter_noise(merged)
    removed = len(merged) - len(cleaned)
    print(f"  After noise filter: {len(cleaned)} chunks ({removed} removed)")

    save_jsonl(FINAL_CHUNKS, cleaned)
    print(f"  → Saved to {FINAL_CHUNKS}")
    return cleaned


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run():
    """Execute the data pipeline (SIST + PDFs only).
    
    For full university scraping, use project-root build_kb.py instead.
    """
    print("\n" + "█" * 60)
    print("  ShanghaiTech RAG — Data Pipeline (SIST + PDFs)")
    print("  💡 For university scraping, use: python3 build_kb.py")
    print("█" * 60)

    existing = _phase_clean_html()
    pdf_chunks = _phase_collect_external()
    final = _phase_merge_and_filter(existing, pdf_chunks)

    from collections import Counter
    cats = Counter(c.get("category", "?") for c in final)
    print("\n  Category breakdown:")
    for cat, cnt in cats.most_common():
        bar = "█" * max(1, int(cnt / len(final) * 40))
        print(f"    {cat:<25s} {cnt:>8,}  {bar}")
    print()

    return final


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run()
