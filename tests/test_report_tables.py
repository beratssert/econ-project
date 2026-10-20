import pytest

from bist_harness.reporting.tables import read_md_table

DOC = """# R

## Train

### Main

| hypothesis | mean | ok |
|:--|--:|:--|
| H1 | 0.5 | True |
| H2 | -0.1 | False |

### Other

| a |
|--|
| 1 |

## Test

### Main

| hypothesis | mean | ok |
|:--|--:|:--|
| H1 | 0.9 | True |
"""


def test_read_md_table_follows_heading_chain(tmp_path):
    path = tmp_path / "r.md"
    path.write_text(DOC)
    train = read_md_table(path, "## Train", "### Main")
    assert train["mean"].tolist() == [0.5, -0.1] and train["ok"].tolist() == ["True", "False"]
    test = read_md_table(path, "## Test", "### Main")
    assert test.loc[0, "mean"] == 0.9
    with pytest.raises(KeyError):
        read_md_table(path, "## Validation")


def test_reads_committed_scenario_report():
    t = read_md_table("reports/scenario1_sector_catchup.md", "## Test", "### Main")
    assert {"hypothesis", "lookback", "horizon", "mean"} <= set(t.columns)
    assert len(t) == 9
