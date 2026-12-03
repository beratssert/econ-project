from bist_harness.qa.coverage import Item, missing_note, requirements
from bist_harness.qa.harness import insert_before_state_line

PGSUS_Q = ("PGSUS'ta Eylül 2025 ve Mart 2026'da RSI(14) 30'un altına düştü ve fiyat alt "
           "Bollinger bandına dokundu. Bu iki olayın sonraki 20 işlem günündeki sonuçlarını "
           "karşılaştır.")
PERIOD_OUT = {"ticker": "PGSUS", "start": "2025-09-01", "end": "2026-03-31",
              "horizons_sessions": [1, 3, 5, 10],
              "all_events": {"n_events": 9, "horizons": {"5": {"n_success": 7}}}}


def _miss(reqs):
    return {r.key for r in reqs if not r.covered}


def test_pgsus_gaps_are_named():
    items = [Item("detect_reversal_events",
                  {"ticker": "PGSUS", "start": "2025-09-01", "horizons": [1, 3, 5, 10],
                   "condition_sets": [["rsi_local_trough"]]}, PERIOD_OUT)]
    reqs = requirements(PGSUS_Q, items, ["PGSUS", "THYAO"])
    assert _miss(reqs) == {"horizon_20", "rsi_30", "month_2025_9", "month_2026_3"}
    assert "ticker_PGSUS" in {r.key for r in reqs}
    note = missing_note(reqs)
    assert note.startswith("[Kapsam kontrolü — harness]") and "kanıt yok" in note


def test_covered_parts_produce_no_note():
    out = {"events": [{"date": "2025-09-03", "fwd_ret_20d": -0.0463},
                      {"date_event": "2026-03-09"}],
           "event_dates": ["2025-09-03", "2026-03-09"], "rsi_below": 30}
    items = [Item("detect_reversal_events", {"ticker": "PGSUS", "rsi_below": 30}, out)]
    reqs = requirements(PGSUS_Q, items, ["PGSUS"])
    assert _miss(reqs) == set() and missing_note(reqs) is None


def test_month_range_is_not_an_event_and_keywords_need_keys():
    q = ("KRDMD'nin Nisan–Mayıs 2026'daki sert yükselişini analiz et: süresi ve hacmin 20 "
         "günlük ortalamaya oranı. EREGL ve XU100 ile karşılaştır, anormal getiriyi hesapla")
    items = [Item("get_stock_history", {"ticker": "KRDMD"}, {"range_return": 0.24})]
    reqs = requirements(q, items, ["KRDMD", "EREGL"])
    keys = {r.key for r in reqs}
    assert not any(k.startswith("month_") for k in keys)
    assert _miss(reqs) == {"duration", "volume_ratio", "abnormal", "ticker_EREGL", "index"}


def test_backtest_drawdown_does_not_cover_stock_drawdown():
    q = "PGSUS'un toplam getirisi ve maksimum düşüşü nedir?"
    items = [Item("run_backtest", {}, {"metrics": {"max_drawdown": -0.15}})]
    assert "drawdown" in _miss(requirements(q, items, ["PGSUS"]))


def test_note_goes_above_state_line():
    out = insert_before_state_line("Metin [E1].\nAnalitik durum: WATCH", "[Kapsam] x")
    assert out.splitlines() == ["Metin [E1].", "[Kapsam] x", "Analitik durum: WATCH"]


def test_rule_backtest_metrics_cover_its_own_question():
    q = ("KRDMD için şu kuralı test et: ... al, 10 işlem günü sonra sat. Toplam getiri ve "
         "maksimum düşüş nedir?")
    out = {"strategy": "rule", "periods": [{"total_return_net": 0.1, "max_drawdown": -0.1,
                                            "buy_and_hold_return": 0.2}]}
    items = [Item("run_backtest", {"strategy": "rule", "ticker": "KRDMD", "hold_days": 10}, out)]
    assert _miss(requirements(q, items, ["KRDMD"])) == set()
