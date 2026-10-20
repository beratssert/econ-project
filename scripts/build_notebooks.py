"""Generate and execute the walkthrough notebooks in notebooks/.

    python scripts/build_notebooks.py [--no-execute]

Notebooks only call library functions and display the committed reports and figures. They never
reopen the held-out test window: scenario results are read from reports/*.md.
"""

from __future__ import annotations

import argparse

import nbformat
from nbclient import NotebookClient

from bist_harness.settings import PROJECT_ROOT

NB = PROJECT_ROOT / "notebooks"
TEAM = "Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620"
SETUP = """import os

import pandas as pd
from IPython.display import Image, Markdown, display

from bist_harness.reporting.tables import read_md_table

if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)"""


def md(text):
    return nbformat.v4.new_markdown_cell(text)


def code(text):
    return nbformat.v4.new_code_cell(text)


def header(title, body):
    return [md(f"# {title}\n\nTeam: {TEAM}\n\n{body}\n\n*Educational research output; not "
               "investment advice.*"), code(SETUP)]


NOTEBOOKS = {
    "01_data_and_quality.ipynb": header(
        "Data layer and quality",
        "Frozen prices (freeze 2026-10-16), cleaning, quality reports, peer groups and the "
        "manual fundamentals audit.") + [
        code("from bist_harness.pipeline import build_dataset\n\nds = build_dataset()\n"
             "ds.quality_table().head(40)"),
        code("rows = [\n    {'ticker': t, 'tier': g.tier, 'n_peers': len(g.peers),\n"
             "     'peers': ', '.join(g.peers[:6])}\n"
             "    for t, g in ds.peer_groups.items()\n]\npd.DataFrame(rows)"),
        code("display(Markdown(open('reports/fundamentals_audit.md').read()))"),
    ],
    "02_scenario1_sector_catchup.ipynb": header(
        "Scenario 1 — sector laggards", "Results are read from the committed report.") + [
        code("for p in ['Train', 'Validation', 'Test']:\n"
             "    display(Markdown(f'### {p}'))\n"
             "    display(read_md_table('reports/scenario1_sector_catchup.md', f'## {p}', "
             "'### Main'))"),
        code("Image('reports/figures/scenario1_catchup.png')"),
        code("from bist_harness.pipeline import build_dataset\n"
             "from bist_harness.research.sector import rank_sector_laggards\n\n"
             "ds = build_dataset()\nlong = ds.sector_features(windows=(20,))\n"
             "rank_sector_laggards(long, '2026-06-15', 20).head(10)"),
    ],
    "03_scenario2_calendar.ipynb": header(
        "Scenario 2 — weekday and multi-day patterns", "Pre-registered results and the "
        "post-hoc drift-adjusted check.") + [
        code("for p in ['Train', 'Validation', 'Test']:\n"
             "    display(Markdown(f'### {p}'))\n"
             "    display(read_md_table('reports/scenario2_calendar_patterns.md', f'## {p}', "
             "'### Main'))"),
        code("read_md_table('reports/scenario2_calendar_patterns.md', "
             "'## Out-of-sample stability (train → test)')"),
        code("read_md_table('reports/scenario2_calendar_patterns.md', '### Test (adjusted)')"),
    ],
    "04_scenario3_reversals.ipynb": header(
        "Scenario 3 — technical reversals", "Raw vs market-adjusted strength.") + [
        code("read_md_table('reports/scenario3_technical_reversals.md', '## Test', '### Main')"),
        code("read_md_table('reports/scenario3_technical_reversals.md', '### Test (adjusted)')"),
        code("Image('reports/figures/scenario3_raw_vs_adjusted.png')"),
    ],
    "05_scenario4_fundamentals.ipynb": header(
        "Scenario 4 — post-disclosure reaction", "TMS 29 disclosures 2024Q4-2026Q2.") + [
        code("read_md_table('reports/scenario4_fundamental_reaction.md', '## Test', "
             "'### Main')"),
        code("read_md_table('reports/scenario4_fundamental_reaction.md', '## Test', "
             "'### Car By Reporting Basis')"),
        code("Image('reports/figures/scenario4_car_by_tercile.png')"),
    ],
    "06_backtests.ipynb": header(
        "Backtests and benchmarks", "Same engine, costs and rules for every variant.") + [
        code("pd.read_csv('reports/data/backtest_common.csv')[['variant','n_trades',"
             "'cumulative_return','sharpe','max_drawdown','excess_vs_xu100']]"),
        code("Image('reports/figures/backtest_equity_common.png')"),
        code("pd.read_csv('reports/data/backtest_sensitivity.csv')[['scenario','variant',"
             "'cumulative_return','sharpe','n_trades']]"),
    ],
    "07_macro_context.ipynb": header(
        "Macro and contextual evidence", "Publication-aware macro layer and KAP news.") + [
        code("from bist_harness.data.calendar import xist_calendar\n"
             "from bist_harness.data.macro import get_macro_context, load_macro_observations\n\n"
             "cal = xist_calendar()\nobs = load_macro_observations(cal.index)\n"
             "get_macro_context('2026-10-16', obs, cal.index)"),
        code("Image('reports/figures/macro_policy_vs_cpi.png')"),
    ],
    "08_harness_and_experiments.ipynb": header(
        "Stateful harness, MCP tools and experiments A-E", "") + [
        code("from bist_harness.harness.states import procedural_spec\n\nprocedural_spec()"),
        code("pd.read_csv('reports/experiments/summary.csv')"),
        code("Image('reports/figures/experiments_error_rates.png')"),
        code("display(Markdown(open('reports/decision_log_replay_demo.md').read()[:6000]))"),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-execute", action="store_true")
    args = ap.parse_args()
    NB.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbformat.v4.new_notebook(cells=cells)
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                     "language": "python"}
        if not args.no_execute:
            NotebookClient(nb, timeout=900, kernel_name="python3",
                           resources={"metadata": {"path": str(NB)}}).execute()
        nbformat.write(nb, NB / name)
        print("wrote", name)


if __name__ == "__main__":
    main()
