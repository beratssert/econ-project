"""Re-check submission.json: files, SHA-256 hashes, trace fields, adapter identity, offline rule.

    python scripts/verify_submission.py      # exit code 1 if anything is wrong
"""

from __future__ import annotations

import json
import sys

from bist_harness.settings import PROJECT_ROOT
from bist_harness.submission import verify_manifest


def main() -> int:
    manifest = json.loads((PROJECT_ROOT / "submission.json").read_text())
    problems = verify_manifest(manifest, PROJECT_ROOT)
    if problems:
        print("submission check FAILED:")
        for p in problems:
            print("  -", p)
        return 1
    print("submission check passed: all files present, hashes match, traces valid, offline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
