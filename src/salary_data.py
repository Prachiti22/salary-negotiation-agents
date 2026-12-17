"""Turn public salary tables into short text documents for the RAG store.

Primary source: U.S. Bureau of Labor Statistics, Occupational Employment and Wage
Statistics (OEWS). Download the metropolitan-area file (e.g. "MSA_M2025_dl.xlsx")
from https://www.bls.gov/oes/tables.htm and pass its path to scripts/build_salary_db.py.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from langchain_core.documents import Document

# Software / data / engineering roles the experiments focus on (SOC codes).
DEFAULT_OCCUPATIONS = {
    "15-1252": "Software Developers",
    "15-2051": "Data Scientists",
    "15-1212": "Information Security Analysts",
    "15-1211": "Computer Systems Analysts",
    "17-2071": "Electrical Engineers",
    "13-2051": "Financial and Investment Analysts",
}

OEWS_COLS = ["AREA_TITLE", "OCC_CODE", "OCC_TITLE", "TOT_EMP",
             "A_MEAN", "A_PCT10", "A_PCT25", "A_MEDIAN", "A_PCT75", "A_PCT90"]


def load_oews(path: str | Path, occupations: dict | None = None) -> pd.DataFrame:
    """Load a BLS OEWS xlsx/csv and keep the chosen occupations with numeric wages."""
    path = Path(path)
    df = pd.read_excel(path) if path.suffix in {".xlsx", ".xls"} else pd.read_csv(path)
    df.columns = [c.upper() for c in df.columns]
    occ = occupations or DEFAULT_OCCUPATIONS
    df = df[df["OCC_CODE"].isin(occ.keys())][[c for c in OEWS_COLS if c in df.columns]]
    for col in ["A_MEAN", "A_PCT10", "A_PCT25", "A_MEDIAN", "A_PCT75", "A_PCT90"]:
        # BLS uses '*' / '#' for suppressed or top-coded values
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["A_MEDIAN", "A_PCT25", "A_PCT75"]).reset_index(drop=True)


def rows_to_documents(df: pd.DataFrame, source: str = "BLS OEWS") -> list[Document]:
    """One short, retrievable sentence block per (occupation, area)."""
    docs = []
    for r in df.itertuples(index=False):
        def fmt(x):
            return "n/a" if pd.isna(x) else f"${x:,.0f}"
        text = (
            f"{r.OCC_TITLE} in {r.AREA_TITLE}. "
            f"Annual salary: 10th percentile {fmt(r.A_PCT10)}, 25th percentile {fmt(r.A_PCT25)}, "
            f"median {fmt(r.A_MEDIAN)}, 75th percentile {fmt(r.A_PCT75)}, 90th percentile {fmt(r.A_PCT90)}. "
            f"Mean {fmt(r.A_MEAN)}. Source: {source}."
        )
        docs.append(Document(page_content=text, metadata={
            "occupation": r.OCC_TITLE, "area": r.AREA_TITLE, "occ_code": r.OCC_CODE,
            "median": float(r.A_MEDIAN), "p25": float(r.A_PCT25), "p75": float(r.A_PCT75),
        }))
    return docs
