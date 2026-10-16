import bist_harness


def test_package_imports():
    assert bist_harness.__version__ == "0.1.0"


def test_disclaimer_present():
    assert "not investment advice" in bist_harness.DISCLAIMER
