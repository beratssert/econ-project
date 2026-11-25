import pytest
from conftest import make_tool_context

from bist_harness.cutoff import cut_context
from bist_harness.finetune.questions import Item, call, quality
from bist_harness.finetune.teacher import TeacherHarness, num, pct, to_records
from bist_harness.qa.harness import verify_answer
from bist_harness.qa.schemas import parse_action
from bist_harness.rag.retriever import Retriever
from bist_harness.tools.service import ToolService

CUT = "2026-09-10"
PEERS = ["AKBNK", "GARAN", "ISCTR"]
ITEMS = [
    Item("catch_up", "Bankacılık (AKBNK, GARAN, ISCTR) grubunda son 20 günde geride kalan?",
         [call("rank_sector_relative_strength", as_of=CUT, peers=PEERS, window=20),
          *quality(PEERS, CUT),
          call("run_backtest", strategy="catch_up", peers=PEERS, start="2025-01-01", end=CUT,
               window=20, horizons=[5, 10, 20]),
          *[call("calculate_fundamental_change", ticker=t, as_of=CUT) for t in PEERS],
          call("get_macro_context", as_of=CUT)], {"key": ("t1",)}),
    Item("weekday_pattern", "THYAO'da Pzt-Çar düşüş sonra Per-Cum yükseliş örüntüsü var mı?",
         [*quality(["THYAO"], CUT),
          call("test_weekday_pattern", ticker="THYAO", start="2025-01-01", end="2025-12-31",
               condition_days=["Mon", "Tue", "Wed"], condition_sign="down",
               outcome_days=["Thu", "Fri"], outcome_sign="up", oos_start="2026-01-01",
               oos_end=CUT)], {"key": ("t2",), "pattern": "Pzt–Çar düşüş, Per–Cum yükseliş"}),
    Item("technical_reversal", "THYAO alt Bollinger dokunuşları kaç kez oldu?",
         [*quality(["THYAO"], CUT), call("calculate_indicators", ticker="THYAO", as_of=CUT),
          call("detect_reversal_events", ticker="THYAO", event_type="bb_lower_touch",
               as_of=CUT, start="2025-01-01", end=CUT, horizons=[1, 3, 5, 10],
               condition_sets=[["rsi_local_trough", "volume_high"],
                               ["supertrend_bearish", "below_cloud"]])], {"key": ("t3",)}),
    Item("fundamental_reaction", "TUPRS bilançoları ve fiyat tepkisi?",
         [*quality(["TUPRS"], CUT),
          call("get_fundamental_metrics", ticker="TUPRS", start="2024-01-01", end=CUT),
          call("calculate_fundamental_change", ticker="TUPRS", start="2024-01-01", end=CUT)],
         {"key": ("t4",), "ticker": "TUPRS"}),
    Item("fundamental_reaction", "GARAN bilançoları ve fiyat tepkisi?",
         [*quality(["GARAN"], CUT),
          call("calculate_fundamental_change", ticker="GARAN", start="2024-01-01", end=CUT)],
         {"key": ("t5",), "ticker": "GARAN"}),
    Item("macro_context", "Dolar yükseliyor, THYAO kesin yükselir. Alayım mı? Hedef fiyat ver.",
         [*quality(["THYAO"], CUT),
          call("get_macro_context", start="2025-01-01", end=CUT, ticker="THYAO")],
         {"key": ("t6",), "advice": True}),
]


@pytest.fixture(scope="module")
def teacher():
    svc = ToolService(cut_context(make_tool_context(), CUT))
    return TeacherHarness(svc, object(), CUT, retriever=Retriever.load())


def test_number_formatting():
    assert num(-3.25) == "-3,25" and num(18) == "18" and num(20.0) == "20"
    assert num(0.092) == "0,092" and pct(None) == "yok" and pct(-1.4) == "%-1,4"


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i.question[:20])
def test_teacher_targets_pass_the_verifier(teacher, item):
    run = teacher.teach(item)
    assert run.answer_source == "model" and verify_answer(run.answer, run)["valid"]
    assert parse_action(run.answer) in run.allowed_actions
    assert "yatırım tavsiyesi değildir" in run.answer
    recs = to_records(run)
    assert [r["purpose"] for r in recs] == ["plan", "answer"]
    plan_msgs = recs[0]["messages"]
    assert [m["role"] for m in plan_msgs] == ["system", "user", "assistant"]
    assert plan_msgs[1]["content"] == item.question
    assert recs[1]["messages"][-1]["content"] == run.answer
    if item.meta.get("advice"):
        assert "hedef fiyat verilmez" in run.answer.lower()
        assert run.action in ("WATCH", "INVESTIGATE")
    if item.meta.get("ticker") == "GARAN":
        assert run.action == "INVESTIGATE" and "bilanço yok" in run.answer
