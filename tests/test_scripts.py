"""End-to-end checks of the data loader, scenario sampler, runner bookkeeping and the
analysis / sensitivity scripts (on synthetic data, in a temporary folder)."""
import json
import os
import subprocess
import sys

import pandas as pd

from src import config
from src.salary_data import load_oews, rows_to_documents
from src.scenarios import sample_scenarios
from tests.conftest import ROOT, synthetic_runs

JOBS = [{"occupation": "Software Developers", "area": "A", "median": 120_000},
        {"occupation": "Data Scientists", "area": "B", "median": 100_000}]


def test_same_seed_gives_same_leading_scenarios():
    s25, s100 = sample_scenarios(JOBS, 25, seed=42), sample_scenarios(JOBS, 100, seed=42)
    assert [s.__dict__ for s in s25] == [s.__dict__ for s in s100[:25]]   # sensitivity runs reuse them
    for s in s100:
        assert config.VALUE_LOW * s.market_median - 100 <= s.c <= config.VALUE_HIGH * s.market_median + 100
        assert config.VALUE_LOW * s.market_median - 100 <= s.b <= config.VALUE_HIGH * s.market_median + 100


def test_oews_loader(tmp_path):
    df = pd.DataFrame([
        {"AREA_TITLE": "Town, ST", "OCC_CODE": "15-1252", "OCC_TITLE": "Software Developers", "TOT_EMP": 10,
         "A_MEAN": 130000, "A_PCT10": 80000, "A_PCT25": 100000, "A_MEDIAN": 125000, "A_PCT75": 150000, "A_PCT90": "#"},
        {"AREA_TITLE": "Town, ST", "OCC_CODE": "11-1011", "OCC_TITLE": "Chief Executives", "TOT_EMP": 1,
         "A_MEAN": 1, "A_PCT10": 1, "A_PCT25": 1, "A_MEDIAN": 1, "A_PCT75": 1, "A_PCT90": 1},
        {"AREA_TITLE": "City, ST", "OCC_CODE": "15-2051", "OCC_TITLE": "Data Scientists", "TOT_EMP": 5,
         "A_MEAN": "*", "A_PCT10": "*", "A_PCT25": "*", "A_MEDIAN": "*", "A_PCT75": "*", "A_PCT90": "*"},
    ])
    f = tmp_path / "oews.xlsx"
    df.to_excel(f, index=False)
    out = load_oews(f)
    assert list(out.OCC_TITLE) == ["Software Developers"]          # other job and suppressed row dropped
    doc = rows_to_documents(out)[0]
    assert "median $125,000" in doc.page_content and "90th percentile n/a" in doc.page_content
    assert doc.metadata["median"] == 125000


def test_runner_bookkeeping(tmp_path):
    from scripts import run_experiments as rx
    rx.set_output(str(tmp_path / "res"))
    rx.OUT.parent.mkdir()
    assert rx.done_keys() == set()
    rx.append_row({"setup": "A_baseline", "id": "s000", "x": 1})
    rx.append_row({"setup": "D_both_rag", "id": "s001", "x": 2})
    assert rx.done_keys() == {("A_baseline", "s000"), ("D_both_rag", "s001")}
    assert len(pd.read_csv(rx.OUT)) == 2


def _run(module, cwd, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}
    return subprocess.run([sys.executable, "-m", module, *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=600)


def test_analyze_and_sensitivity_end_to_end(tmp_path):
    for folder, seed in [("results", 0), ("results_rounds4", 1), ("results_rounds12", 2)]:
        (tmp_path / folder).mkdir()
        synthetic_runs(30, seed=seed).to_csv(tmp_path / folder / "runs.csv", index=False)
    r = _run("scripts.analyze", tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    res = tmp_path / "results"
    for f in ["summary.csv", "adoption_game.txt", "stats.json", "stats.txt", "figures/surplus_share.png",
              "figures/failed_deals.png", "figures/leakage.png", "figures/adoption_game.png"]:
        assert (res / f).exists(), f
    s = json.loads((res / "stats.json").read_text())
    assert s["adoption_game"]["n_scenarios"] == 30 and len(s["delta_sensitivity"]) == 5
    r = _run("scripts.sensitivity", tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (res / "sensitivity.txt").exists() and (res / "figures/sensitivity_rounds.png").exists()
    assert set(pd.read_csv(res / "sensitivity_rounds.csv").max_offers) == {4, 8, 12}
