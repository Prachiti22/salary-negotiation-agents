"""Build the RAG salary store from a BLS OEWS file.

Usage:
    python -m scripts.build_salary_db path/to/MSA_M2025_dl.xlsx
Download the metropolitan-area OEWS file from https://www.bls.gov/oes/tables.htm first.
"""
import json
import sys
from pathlib import Path

from src.rag_tool import build_store
from src.salary_data import load_oews, rows_to_documents


def main(path: str):
    df = load_oews(path)
    docs = rows_to_documents(df)
    build_store(docs)
    jobs = [d.metadata for d in docs]
    Path("data/jobs.json").write_text(json.dumps(jobs, indent=1))
    print(f"Stored {len(docs)} salary documents ({df.OCC_TITLE.nunique()} occupations, "
          f"{df.AREA_TITLE.nunique()} areas). Example:\n{docs[0].page_content}")


if __name__ == "__main__":
    main(sys.argv[1])
