"""Write submission.json (manifest of code, fine-tuning files, adapter, RAG and traces).

    python scripts/build_submission.py
"""

from __future__ import annotations

import json

from bist_harness.settings import PROJECT_ROOT
from bist_harness.submission import build_manifest, verify_manifest

TEAM = [{"name": "Hanifi Berat Sert", "student_id": "20230808617"},
        {"name": "Halit Dündar", "student_id": "20230808620"}]


def main() -> int:
    manifest = build_manifest(PROJECT_ROOT, TEAM)
    path = PROJECT_ROOT / "submission.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    problems = verify_manifest(manifest, PROJECT_ROOT)
    print(f"wrote {path}")
    for p in problems:
        print("  !", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
