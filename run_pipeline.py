#!/usr/bin/env python3
"""
ShanghaiTech RAG — Full Data Pipeline

Single entry point.  Runs the complete data collection & cleaning flow:
  1. Clean raw HTML files → pure-text chunks
  2. Download & parse program PDFs (cultivation plans, credit tables)
  3. Extract university facts (college list, departments, stats)
  4. Merge & noise-filter → final knowledge base

Usage:
    python run_pipeline.py
"""
from data_pipeline import run_pipeline

if __name__ == "__main__":
    run_pipeline()
