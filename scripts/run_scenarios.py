"""Run scenarios 1-3 on train/validation and open the held-out test window once per family.

    python scripts/run_scenarios.py                 # train + validation only
    python scripts/run_scenarios.py --open-test     # also evaluate the test window (once!)
"""

from __future__ import annotations

import argparse

from bist_harness.pipeline import build_dataset
from bist_harness.research.preregistration import TestWindowGuard
from bist_harness.research.runner import (
    append_robustness_section,
    prepare_inputs,
    run_family,
    run_robustness,
    write_family_report,
)
from bist_harness.settings import PROJECT_ROOT

REPORTS = {"F1": "scenario1_sector_catchup.md", "F2": "scenario2_calendar_patterns.md",
           "F3": "scenario3_technical_reversals.md"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="F1,F2,F3")
    ap.add_argument("--open-test", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--robustness", default=None,
                    help="reason; append drift-adjusted post-hoc tables for F2/F3")
    args = ap.parse_args()
    inputs = prepare_inputs(build_dataset())
    guard = TestWindowGuard()
    if args.robustness:
        for family in ("F2", "F3"):
            res = run_robustness(inputs, family, guard, args.robustness, args.n_boot)
            path = append_robustness_section(family, res, PROJECT_ROOT / "reports" /
                                             REPORTS[family], args.robustness)
            print(f"{family}: appended robustness to {path}")
        return
    for family in args.families.split(","):
        results = run_family(inputs, family, guard, args.open_test, args.n_boot)
        path = write_family_report(family, results, PROJECT_ROOT / "reports" / REPORTS[family])
        print(f"{family}: wrote {path}")


if __name__ == "__main__":
    main()
