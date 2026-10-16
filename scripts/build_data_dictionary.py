"""Write reports/data_dictionary.md from the code's schemas."""

from bist_harness.features.dictionary import write_data_dictionary
from bist_harness.settings import PROJECT_ROOT

if __name__ == "__main__":
    print(write_data_dictionary(PROJECT_ROOT / "reports" / "data_dictionary.md"))
