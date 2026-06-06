"""
ShanghaiTech RAG — Data Pipeline

Collect, clean, chunk, and filter all data for the
ShanghaiTech / SIST Retrieval-Augmented Generation system.

Modules (6 files):
    config.py      — paths, constants, settings
    utils.py       — JSONL I/O, HTTP, URL helpers, noise filter
    extractors.py  — HTML→text, PDF→text, text chunking
    collectors.py  — PDF discovery, university page scraping
    pipeline.py    — orchestrator (3-phase flow)
    __init__.py    — public API

Usage:
    from data_pipeline import run_pipeline
    run_pipeline()
"""
from .pipeline import run as run_pipeline

__all__ = ["run_pipeline"]
