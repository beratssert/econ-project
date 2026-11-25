"""Pack what the GPU notebook needs into one zip (upload it to Kaggle or Colab).

    python scripts/make_training_bundle.py   ->  finetune/bist_finetune_bundle.zip
"""

from __future__ import annotations

import zipfile

from bist_harness.settings import PROJECT_ROOT

FT = PROJECT_ROOT / "finetune"
FILES = ["config.json", "train_qlora.py", "data/train.jsonl", "data/dev.jsonl",
         "data/data_card.json"]
BUNDLE = FT / "bist_finetune_bundle.zip"


def main() -> None:
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(FT / f, f)
    print(f"wrote {BUNDLE} ({BUNDLE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
