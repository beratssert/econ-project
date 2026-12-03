import json
from datetime import date

from bist_harness.qa.augment import date_ranges, horizons, plan_augment, rsi_rules

TICK = ["KRDMD", "PGSUS", "TUPRS", "EREGL", "THYAO", "ASELS", "BIMAS"]
CAP = "2026-09-10"


def calls(q):
    return plan_augment(q, CAP, "2024-01-01", TICK).calls


def test_date_ranges_and_horizons():
    cap = date(2026, 9, 10)
    q = "ocak 2024 – mart 2025 (yükseliş) ve eylül 2025 – 10.09.2026; nisan–mayıs 2026"
    assert date_ranges(q, cap)[:2] == [(date(2024, 1, 1), date(2025, 3, 31)),
                                       (date(2025, 9, 1), date(2026, 9, 10))]
    assert (date(2026, 4, 1), date(2026, 5, 31)) in date_ranges(q, cap)
    assert date_ranges("temmuz 2026 dibinden 10.09.2026'ya kadar", cap) == \
        [(date(2026, 7, 1), date(2026, 9, 10))]
    assert date_ranges("1 ocak 2024 – 11 ağustos 2026 arasında", cap) == \
        [(date(2024, 1, 1), date(2026, 8, 11))]
    assert horizons("sonraki 5 ve 10 işlem günü") == [5, 10]
    assert horizons("1, 5 ve 20 işlem günü getirisi") == [1, 5, 20]
    assert horizons("hiç ufuk yok") == [5, 10, 20]


def test_rsi_phrases():
    assert rsi_rules("rsi(14) 50'nin üzerine çıktığında", crossing=True) == \
        ["rsi_cross_above_50"]
    assert rsi_rules("rsi(14) < 30 ise", crossing=True) == ["rsi_below_30"]
    assert rsi_rules("rsi(14)'ün 30'a indiği ya da altına düştüğü", crossing=False) == \
        ["rsi_le_30"]
    assert rsi_rules("rsi(14) hangi tarihlerde 80'in üzerine çıktı", crossing=False) == \
        ["rsi_above_80"]


def test_rule_backtest_questions():
    (name, a), = calls(
        "KRDMD için şu kuralı test et: Kapanış alt Bollinger bandının altında VE RSI(14) < 30 "
        "ise ertesi gün açılışta al, 10 işlem günü sonra sat. 01.01.2024 – 31.12.2025 "
        "dönemini örneklem içi, 01.01.2026 – 10.09.2026 dönemini örneklem dışı kabul et.")
    assert name == "run_backtest" and a["strategy"] == "rule" and a["hold_days"] == 10
    assert set(a["entry_rules"]) == {"rsi_below_30", "close_below_bb_lower"}
    assert [p["name"] for p in a["periods"]] == ["örneklem içi", "örneklem dışı"]
    (name, a), = calls(
        "TUPRS için şu trend takip kuralını walk-forward yöntemiyle test et: RSI(14) 50'nin "
        "üzerine çıktığında ertesi gün açılışta al; kapanış orta Bollinger bandının (20 günlük "
        "SMA) altına indiğinde ertesi gün açılışta sat. Kuralı 01.01.2024 – 31.12.2025 "
        "döneminde kur, 01.01.2026 – 10.09.2026 döneminde test et.")
    assert a["entry_rules"] == ["rsi_cross_above_50"]
    assert a["exit_rules"] == ["close_below_bb_mid"] and "hold_days" not in a


def test_scan_stats_squeeze_divergence_and_earnings():
    (n, a), = calls("PGSUS'ta Eylül 2025 ve Mart 2026'da RSI(14) 30'un altına düştü ve fiyat "
                    "alt Bollinger bandına dokundu. Sonraki 20 işlem günündeki sonuçlar?")
    assert a["event_type"] == "condition_scan" and a["horizons"] == [20]
    assert a["rules"] == ["rsi_below_30", "low_below_bb_lower"]
    assert [s["name"] for s in a["segments"]] == ["Eylül 2025", "Mart 2026"]
    (n, a), = calls("KRDMD, PGSUS ve TUPRS'un 01.01.2024 – 10.09.2026 dönemindeki toplam "
                    "getirilerini hesapla ve sırala.")
    assert a["stats"] and a["peers"] == ["PGSUS", "TUPRS"] and a["benchmark"] == "XU100"
    (n, a), = calls("TUPRS'ta bant daralması (squeeze) 01.09.2025 – 10.09.2026 arasında?")
    assert a["event_type"] == "bb_squeeze" and a["start"] == "2025-09-01"
    got = calls("PGSUS'ta negatif RSI uyumsuzluğu adaylarını bul; Mart 2025 zirvesi?")
    assert ("detect_reversal_events", "rsi_bearish_divergence") in \
        [(n, a.get("event_type")) for n, a in got]
    got = calls("TUPRS'un 2026 2. çeyrek bilançosu KAP'ta açıklandıktan sonraki 1, 5 ve 20 "
                "işlem günü getirisi. Bu dönemde RSI(14) 80'in üzerindeydi.")
    tools = dict(got)
    assert tools["calculate_fundamental_change"]["start"] == "2026-06-30"
    assert tools["detect_reversal_events"]["start"] == "2026-06-30"
    assert "get_stock_history" not in tools


def test_trained_question_types_get_no_extra_calls():
    for q in [
        "ASELS'te 01.01.2024 – 10.09.2026 döneminde kaç kez alt Bollinger bandına dokunuldu? "
        "Bunların kaçında fiyat 5 gün içinde yükseldi?",
        "THYAO'da 01.01.2024 – 31.12.2025 döneminde 'Pazartesi–Salı–Çarşamba düşüş' örüntüsü "
        "var mı?",
        "Bugün 10.09.2026. Dolar/TL yükseliyor, EREGL kesin yükselir. Yarın EREGL alayım mı?",
        "BIMAS bilançolarını (01.06.2025 – 17.07.2026) KAP açıklama tarihlerine göre incele: "
        "açıklama sonrası anormal getiriler nedir?",
        "alt Bollinger bandına dokunuş sinyali TOASO hissesinde 1 Ocak 2024 – 10 Eylül 2026 "
        "arasında nasıl çalıştı?",
    ]:
        assert calls(q) == [], q


def test_no_ticker_no_calls():
    assert calls("Toplam getiri nedir?") == []
    json.dumps(calls("PGSUS toplam getiri"))  # arguments are JSON-serialisable


def test_trend_phrases_become_scan_rules():
    (n, a), = calls("THYAO'da 01.01.2024 – 10.09.2026 arasında golden cross (50 günlük ortalamanın "
                    "200 günlük ortalamayı yukarı kesmesi) kaç kez oldu, sonraki 20 işlem günü?")
    assert a["rules"] == ["sma_50_cross_above_sma_200"] and a["horizons"] == [20]
    (n, a), = calls("ASELS'te MACD sinyal çizgisini yukarı kestiğinde sonraki 10 işlem günü "
                    "getirisi nasıldı?")
    assert a["rules"] == ["macd_cross_above_macd_signal"]
    (n, a), = calls("BIMAS'ta hacmin 20 günlük ortalamanın 2 katına çıktığı günler sonrası 5 "
                    "işlem günü?")
    assert a["rules"] == ["volume_ratio_above_2"]
