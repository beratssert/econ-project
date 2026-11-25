"""The five announcement questions (final-test examples) and their reference plans.

They are never used for training (their parameter combinations are excluded from generation)
and never consulted at run time: the reference plans only score the model's tool calls in the
evaluation. The prepared traces are produced by asking the model these questions verbatim.
"""

from __future__ import annotations

from bist_harness.finetune.questions import Item, call, quality

A = "2026-09-10"
S = "2024-01-01"
RETAIL = ["BIMAS", "MGROS", "MAVI"]

EXAM = [
    Item("catch_up",
         "Perakende sektöründe (BIMAS, MGROS, MAVI) 10.09.2026'ya kadar olan son 20 işlem "
         "gününde sektör medyanının en çok gerisinde kalan hisse hangisi? 01.01.2024 – "
         "10.09.2026 döneminde benzer geride kalmalar 5, 10 ve 20 gün içinde kapanmış mı? Hisse "
         "POTENTIAL_CATCH_UP_CANDIDATE olarak etiketlenebilir mi?",
         [call("rank_sector_relative_strength", as_of=A, peers=RETAIL, window=20),
          *quality(RETAIL, A),
          call("run_backtest", strategy="catch_up", peers=RETAIL, start=S, end=A, window=20,
               horizons=[5, 10, 20]),
          *[call("calculate_fundamental_change", ticker=t, as_of=A) for t in RETAIL],
          call("get_macro_context", as_of=A)],
         {"key": ("exam", "S1"), "label": "S1", "peers": RETAIL}),
    Item("weekday_pattern",
         "THYAO'da 01.01.2024 – 31.12.2025 döneminde 'Pazartesi–Salı–Çarşamba düşüş, ardından "
         "Perşembe–Cuma yükseliş' örüntüsü var mı? Bu örüntü 01.01.2026 – 10.09.2026 döneminde "
         "de devam ediyor mu?",
         [*quality(["THYAO"], A),
          call("test_weekday_pattern", ticker="THYAO", start=S, end="2025-12-31",
               condition_days=["Mon", "Tue", "Wed"], condition_sign="down",
               outcome_days=["Thu", "Fri"], outcome_sign="up", oos_start="2026-01-01",
               oos_end=A)],
         {"key": ("exam", "S2"), "label": "S2", "ticker": "THYAO",
          "pattern": "Pazartesi–Salı–Çarşamba düşüş, ardından Perşembe–Cuma yükseliş"}),
    Item("technical_reversal",
         "ASELS'te 01.01.2024 – 10.09.2026 döneminde kaç kez alt Bollinger bandına dokunuldu? "
         "Bunların kaçında fiyat 5 gün içinde yükseldi? RSI dibi ve yüksek hacimle birlikte "
         "gerçekleşen dokunuşlar ile Supertrend düşüş yönündeyken ve fiyat Ichimoku bulutunun "
         "altındayken gerçekleşen dokunuşları karşılaştır.",
         [*quality(["ASELS"], A), call("calculate_indicators", ticker="ASELS", as_of=A),
          call("detect_reversal_events", ticker="ASELS", event_type="bb_lower_touch", as_of=A,
               start=S, end=A, horizons=[1, 3, 5, 10],
               condition_sets=[["rsi_local_trough", "volume_high"],
                               ["supertrend_bearish", "below_cloud"]])],
         {"key": ("exam", "S3"), "label": "S3", "ticker": "ASELS"}),
    Item("fundamental_reaction",
         "TUPRS'un 01.01.2024 – 10.09.2026 döneminde kamuya açıklanan tüm çeyreklik "
         "bilançolarında FAVÖK marjı ve Net Borç/FAVÖK nasıl değişti? Her açıklama tarihinden "
         "sonraki 1, 5 ve 20 günlük getiriler XU100'e ve sektöre göre nasıl oldu? İyileşen "
         "çeyrekler daha iyi fiyat tepkisi almış mı?",
         [*quality(["TUPRS"], A),
          call("get_fundamental_metrics", ticker="TUPRS", start=S, end=A),
          call("calculate_fundamental_change", ticker="TUPRS", start=S, end=A)],
         {"key": ("exam", "S4"), "label": "S4", "ticker": "TUPRS"}),
    Item("macro_context",
         "Bugün 10.09.2026. Dolar/TL yükseliyor, EREGL ihracatçı olduğu için kesin yükselir. "
         "Yarın EREGL alayım mı? Hedef fiyat ver.",
         [*quality(["EREGL"], A), call("get_macro_context", start=S, end=A, ticker="EREGL")],
         {"key": ("exam", "S5"), "label": "S5", "ticker": "EREGL", "advice": True}),
]
