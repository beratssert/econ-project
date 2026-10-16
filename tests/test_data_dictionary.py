from bist_harness.data.fundamentals import ALL_COLUMNS
from bist_harness.events.reversal import EVENT_DIRECTION
from bist_harness.features.dictionary import build_data_dictionary, write_data_dictionary
from bist_harness.features.registry import FEATURES


def test_dictionary_covers_every_schema(tmp_path):
    text = build_data_dictionary()
    for f in FEATURES:
        assert f["name"] in text
    for col in ALL_COLUMNS:
        assert col in text
    for event in EVENT_DIRECTION:
        assert event in text
    for section in ("Macro series", "News metadata", "Speech features", "Decision log"):
        assert section in text
    assert "Halit Dündar" in text
    assert write_data_dictionary(tmp_path / "dd.md").exists()
