#!/usr/bin/env python3
"""Extract text from a PDF, one '=== page N ===' header per page (1-based).
Usage: pdf2txt.py in.pdf out.txt"""
import sys
from pypdf import PdfReader

r = PdfReader(sys.argv[1])
with open(sys.argv[2], "w") as o:
    for n, p in enumerate(r.pages, 1):
        o.write(f"\n=== page {n} ===\n")
        try:
            o.write(p.extract_text() or "")
        except Exception as e:
            o.write(f"[extract failed: {e}]")
