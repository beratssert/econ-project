"""Question generators for the qa-v2 tool modes (period statistics, condition scans, rule
backtests, Bollinger squeeze, RSI divergence, earnings reaction with momentum).

Same approach as `questions`: sampled parameters, several Turkish paraphrases per type, a gold
plan per question. The instructor-style questions collected from other groups (14 types) are
evaluation-only: their exact parameter combinations are excluded (INSTRUCTOR_KEYS).
"""

from __future__ import annotations

import random
from datetime import date

from bist_harness.finetune.questions import (
    ANALYSIS,
    DATA_START,
    GROUPS,
    UNIVERSE,
    WITH_FUNDAMENTALS,
    Item,
    call,
    gen,
    loc,
    quality,
    rand_date,
    tr_date,
)

MONTHS_TR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos",
             "Eylül", "Ekim", "Kasım", "Aralık"]
A = ANALYSIS.isoformat()
S0 = DATA_START.isoformat()

# exact parameter combinations of the instructor-style questions (evaluation only)
INSTRUCTOR_KEYS = {
    ("rule_backtest", "TUPRS", ("rsi_cross_above_50",)),
    ("rule_backtest", "KRDMD", ("close_below_bb_lower", "rsi_below_30")),
    ("rule_backtest", "KRDMD", ("rsi_below_30", "close_below_bb_lower")),
    ("divergence", "PGSUS", "rsi_bearish_divergence"),
    ("squeeze", "TUPRS", "2025-09-01"),
    ("period_stats", "KRDMD", "2026-04-01", "2026-05-31"),
    ("period_stats", "KRDMD", "2024-01-01", A),
    ("period_stats", "PGSUS", "2024-01-01", A),
    ("period_stats", "TUPRS", "2026-07-01", A),
    ("condition_scan", "PGSUS", ("low_below_bb_lower",)),
    ("condition_scan", "KRDMD", ("rsi_above_80",)),
    ("condition_scan", "KRDMD", ("rsi_le_30", "low_below_bb_lower")),
    ("condition_scan", "PGSUS", ("rsi_below_30", "low_below_bb_lower")),
    ("condition_scan", "TUPRS", ("rsi_above_80",)),
    ("earnings_momentum", "TUPRS", "2026Q2"),
}


def num_gen(n: int | float) -> str:
    """Genitive suffix after a number: 30'un, 50'nin, 70'in, 2,5'in."""
    if isinstance(n, float) and not n.is_integer():
        return f"{str(n).replace('.', ',')}'{num_gen(int(str(n).split('.')[1][-1]))[-3:]}"
    n = int(n)
    if n % 10:
        return f"{n}'" + {1: "in", 2: "nin", 3: "ün", 4: "ün", 5: "in", 6: "nın", 7: "nin",
                          8: "in", 9: "un"}[n % 10]
    return f"{n}'" + {0: "ın", 10: "un", 20: "nin", 30: "un", 40: "ın", 50: "nin", 60: "ın",
                      70: "in", 80: "in", 90: "ın"}[n % 100 if n % 100 else 0]


def _range(rng, min_days=120) -> tuple[date, date]:
    while True:
        s = rng.choice([DATA_START, DATA_START, date(2024, 6, 1), date(2025, 1, 1),
                        rand_date(rng, DATA_START, date(2026, 3, 1))])
        e = ANALYSIS if rng.random() < 0.6 else rand_date(rng, date(2025, 6, 1), ANALYSIS)
        if (e - s).days >= min_days:
            return s, e


def _hz(rng, pool=([20], [10, 20], [5, 10], [5, 10, 20], [5], [10])) -> list[int]:
    return list(rng.choice(pool))


def _hz_txt(hz: list[int]) -> str:
    return hz[0].__str__() if len(hz) == 1 else ", ".join(map(str, hz[:-1])) + f" ve {hz[-1]}"


def _month_end(y: int, m: int) -> date:
    import calendar

    return date(y, m, calendar.monthrange(y, m)[1])


# ------------------------------------------------------------------------- period statistics
STATS_SINGLE = [
    "{t_gen} {s} – {e} dönemindeki toplam getirisi ve bu dönemdeki maksimum düşüşü (maximum "
    "drawdown) nedir? Zirve hangi tarihte oluştu?",
    "{s} ile {e} arasında {t} ne kadar kazandırdı ya da kaybettirdi? En büyük düşüş ne kadar "
    "oldu ve en yüksek kapanış hangi gündü?",
    "{t} için {s} – {e} dönem istatistiklerini ver: toplam getiri, maksimum düşüş, zirve ve dip "
    "tarihleri. Aynı dönemde XU100'ün getirisi neydi?",
    "{t_gen} {e} itibarıyla {s} başından bu yana getirisi ve en derin düşüşü nedir?",
]
STATS_RANK = [
    "{list} hisselerinin {s} – {e} dönemindeki toplam getirilerini hesapla ve en iyiden en "
    "kötüye sırala.",
    "{s} – {e} arasında {list} içinde en çok kazandıran hangisi? Getirilere göre sırala ve "
    "XU100 ile karşılaştır.",
    "{list} için {s}'ten {e}'e toplam getiri sıralaması nedir? En büyük düşüşü yaşayan hangisi?",
]
STATS_RALLY = [
    "{t_gen} {m} dibinden {e}'ya kadar yükseliş oranı nedir? Bu dönemde RSI(14) {x} "
    "üzerine çıktı mı?",
    "{t} {m} ayındaki dipten {e} tarihine kadar ne kadar yükseldi, yükseliş kaç işlem günü "
    "sürdü? RSI(14) {x} üzerine çıktı mı?",
]
STATS_MOVE = [
    "{t_gen} {m1}–{m2} {y} dönemindeki hareketini analiz et: yükseliş/düşüş oranı, süresi, "
    "zirvedeki RSI seviyesi, Bollinger bandına göre konum ve hacmin 20 günlük ortalamaya oranı. "
    "Aynı dönemde {peer} ve XU100 ile karşılaştır ve sektöre ve endekse göre anormal getiriyi "
    "hesapla.",
    "{m1}–{m2} {y} arasında {t} sert hareket etti mi? Hareketin büyüklüğünü, süresini, zirvedeki "
    "RSI ve hacim oranını ver; {peer} ve XU100'e göre farkı hesapla. Hareket sektörel mi yoksa "
    "şirkete özgü mü?",
]


def gen_stats(rng: random.Random) -> Item:
    kind = rng.choice(["single", "single", "rank", "rally", "move"])
    st = rng.randint(0, 1)
    if kind in ("single", "rank"):
        s, e = _range(rng)
        if kind == "single":
            t = rng.choice(UNIVERSE)
            q = rng.choice(STATS_SINGLE).format(t=t, t_gen=gen(t), s=tr_date(s, st),
                                                e=tr_date(e, st))
            peers = []
        else:
            grp = rng.choice(list(GROUPS.values()) + [UNIVERSE])
            tick = rng.sample(grp, rng.randint(2, min(4, len(grp))))
            t, peers = tick[0], tick[1:]
            lst = ", ".join(tick[:-1]) + " ve " + tick[-1]
            q = rng.choice(STATS_RANK).format(list=lst, s=tr_date(s, st), e=tr_date(e, st))
        args = {"stats": True, "benchmark": "XU100", **({"peers": peers} if peers else {})}
        calls = [*quality([t, *peers], e.isoformat()),
                 call("get_stock_history", ticker=t, start=s.isoformat(), end=e.isoformat(),
                      **args)]
        return Item("period_stats", q, calls, {
            "key": ("period_stats", t, s.isoformat(), e.isoformat()), "ticker": t,
            "kind": kind, "peers": peers})
    if kind == "rally":
        t = rng.choice(UNIVERSE)
        y, mo = rng.choice([(2024, 8), (2024, 11), (2025, 4), (2025, 6), (2025, 9), (2026, 1),
                            (2026, 3), (2026, 5), (2026, 6), (2026, 7)])
        s = date(y, mo, 1)
        e = ANALYSIS if rng.random() < 0.6 else rand_date(rng, date(y, mo, 28) if mo < 12
                                                          else s, ANALYSIS)
        if (e - s).days < 30:
            e = ANALYSIS
        x = rng.choice([70, 75, 80])
        q = rng.choice(STATS_RALLY).format(t=t, t_gen=gen(t), m=f"{MONTHS_TR[mo - 1]} {y}",
                                           e=tr_date(e, 0), x=num_gen(x))
        calls = [*quality([t], e.isoformat()),
                 call("get_stock_history", ticker=t, start=s.isoformat(), end=e.isoformat(),
                      stats=True, benchmark="XU100"),
                 call("detect_reversal_events", ticker=t, event_type="condition_scan",
                      as_of=e.isoformat(), start=s.isoformat(), end=e.isoformat(),
                      rules=[f"rsi_above_{x}"], horizons=[5, 10, 20], direction="down")]
        return Item("period_stats", q, calls, {
            "key": ("period_stats", t, s.isoformat(), e.isoformat()), "ticker": t,
            "kind": "rally", "rsi": x})
    t = rng.choice(UNIVERSE)
    sector = next((g for g in GROUPS.values() if t in g and len(g) > 1), None)
    peer = rng.choice([p for p in sector if p != t]) if sector else rng.choice(
        [u for u in UNIVERSE if u != t])
    y = rng.choice([2024, 2025, 2026])
    m1 = rng.randint(1, 10 if y < 2026 else 6)
    m2 = m1 + rng.choice([1, 1, 2])
    s, e = date(y, m1, 1), min(_month_end(y, m2), ANALYSIS)
    q = rng.choice(STATS_MOVE).format(t=t, t_gen=gen(t), m1=MONTHS_TR[m1 - 1],
                                      m2=MONTHS_TR[m2 - 1], y=y, peer=peer)
    calls = [*quality([t, peer], e.isoformat()),
             call("get_stock_history", ticker=t, start=s.isoformat(), end=e.isoformat(),
                  stats=True, benchmark="XU100", peers=[peer])]
    return Item("period_stats", q, calls, {
        "key": ("period_stats", t, s.isoformat(), e.isoformat()), "ticker": t, "kind": "move",
        "peers": [peer]})


# ------------------------------------------------------------------------------ condition scan
SCAN_RSI_HIGH = [
    "{t_loc} {s} – {e} döneminde RSI(14) hangi tarihlerde {x} üzerine çıktı? O sırada fiyat "
    "üst Bollinger bandının dışına çıktı mı ve sonraki {h} işlem gününde fiyat ne yaptı?",
    "{s} ile {e} arasında {t} için RSI(14) {x} üzerinde olduğu günleri listele; sonraki {h} "
    "işlem günü getirileri nasıldı?",
]
SCAN_RSI_LOW = [
    "{t_loc} {s} – {e} döneminde RSI(14)'ün {x} altına düştüğü ve fiyatın alt Bollinger "
    "bandına dokunduğu olayları listele. Bu olaylardan sonra {h} işlem gününde yukarı dönüş "
    "oldu mu?",
    "{t} için {s} – {e} arasında RSI(14) < {xr} iken alt Bollinger bandına dokunulan günler "
    "hangileri? Sonraki {h} işlem gününde fiyat yükseldi mi?",
    "{t_loc} RSI(14) {x} altındayken alt banda dokunuşlar ({s} – {e}) sonrasında {h} "
    "işlem günü içinde dönüş başarılı mıydı?",
]
SCAN_MONTHS = [
    "{t_loc} {m1} ve {m2}'de RSI(14) {x} altına düştü ve fiyat alt Bollinger bandına dokundu. "
    "Bu iki olayın sonraki {h} işlem günündeki sonuçlarını karşılaştır. Hangisi başarılı "
    "dönüş, hangisi başarısız sinyaldi?",
    "{t} için {m1} ve {m2} aylarındaki RSI(14) < {xr} ve alt banda dokunuş olaylarını "
    "karşılaştır; sonraki {h} işlem günü getirileri ne oldu?",
]
SCAN_REGIMES = [
    "{t_loc} alt Bollinger bandına dokunuş veya altında kapanış olaylarını iki rejime ayır: "
    "(a) {a1} – {a2}, (b) {b1} – {b2}. Her rejim için olay sayısını, {h} işlem günü sonraki "
    "ortalama ve medyan getiriyi, başarı oranını ver. Aynı sinyal iki rejimde aynı şekilde mi "
    "çalışıyor?",
    "{t} için alt banda dokunuş sinyalini iki dönemde karşılaştır: (a) {a1} – {a2} ve (b) {b1} – "
    "{b2}. Olay sayısı, {h} işlem günü sonrası başarı oranı ve ortalama getiri nedir?",
]
SCAN_TREND = [
    ("{t_loc} {s} – {e} arasında golden cross (50 günlük ortalamanın 200 günlük ortalamayı "
     "yukarı kesmesi) kaç kez oldu? Sonraki {h} işlem günü getirisi nedir?",
     ["sma_50_cross_above_sma_200"], "up"),
    ("{t_loc} {s} – {e} döneminde MACD sinyal çizgisini yukarı kestiğinde sonraki {h} işlem "
     "gününde fiyat ne yaptı? Olayları listele.", ["macd_cross_above_macd_signal"], "up"),
    ("{t_loc} {s} – {e} arasında fiyat 200 günlük ortalamanın üzerine çıktığında sonraki {h} "
     "işlem günü getirisi ve başarı oranı nedir?", ["close_cross_above_sma_200"], "up"),
    ("{t_loc} {s} – {e} döneminde hacmin 20 günlük ortalamanın 2 katına çıktığı günleri listele; "
     "sonraki {h} işlem gününde fiyat ne yaptı?", ["volume_ratio_above_2"], "up"),
    ("{t_loc} {s} – {e} arasında fiyatın üst Bollinger bandının üzerinde kapandığı günlerden "
     "sonra {h} işlem gününde düşüş oldu mu?", ["close_above_bb_upper"], "down"),
]


def gen_scan(rng: random.Random) -> Item:
    t = rng.choice(UNIVERSE)
    st = rng.randint(0, 1)
    kind = rng.choice(["high", "low", "low", "months", "regimes", "trend", "trend"])
    hz = _hz(rng)
    args: dict = {"ticker": t, "event_type": "condition_scan", "horizons": hz}
    if kind in ("high", "low", "trend"):
        s, e = _range(rng, 200)
        args.update(start=s.isoformat(), end=e.isoformat(), as_of=e.isoformat())
        fmt = {"t": t, "t_loc": loc(t), "s": tr_date(s, st), "e": tr_date(e, st),
               "h": _hz_txt(hz)}
        if kind == "high":
            x = rng.choice([70, 75, 80, 85])
            q = rng.choice(SCAN_RSI_HIGH).format(x=num_gen(x), **fmt)
            args.update(rules=[f"rsi_above_{x}"], direction="down")
        elif kind == "low":
            x = rng.choice([25, 30, 30, 35])
            tmpl = rng.choice(SCAN_RSI_LOW)
            q = tmpl.format(x=num_gen(x), xr=x, **fmt)
            args.update(rules=[f"rsi_below_{x}", "low_below_bb_lower"], direction="up")
        else:
            tmpl, rules, d = rng.choice(SCAN_TREND)
            q = tmpl.format(**fmt)
            args.update(rules=rules, direction=d)
        key = ("condition_scan", t, tuple(args["rules"]), args["start"], args["end"])
    elif kind == "months":
        pool = [(2024, m) for m in range(3, 13)] + [(2025, m) for m in range(1, 13)] + \
            [(2026, m) for m in range(1, 8)]
        (y1, m1), (y2, m2) = sorted(rng.sample(pool, 2))
        x = rng.choice([30, 30, 35])
        segs = [{"name": f"{MONTHS_TR[m - 1]} {y}", "start": date(y, m, 1).isoformat(),
                 "end": _month_end(y, m).isoformat()} for y, m in ((y1, m1), (y2, m2))]
        q = rng.choice(SCAN_MONTHS).format(t=t, t_loc=loc(t), m1=segs[0]["name"],
                                           m2=segs[1]["name"], x=num_gen(x), xr=x,
                                           h=_hz_txt(hz))
        args.update(rules=[f"rsi_below_{x}", "low_below_bb_lower"], direction="up",
                    start=segs[0]["start"], end=segs[1]["end"], as_of=A, segments=segs)
        key = ("condition_scan", t, tuple(args["rules"]), segs[0]["start"], segs[1]["end"])
    else:
        a1 = rng.choice([DATA_START, date(2024, 3, 1)])
        a2 = rand_date(rng, date(2024, 10, 1), date(2025, 6, 30))
        b1 = rand_date(rng, date(2025, 7, 1), date(2025, 12, 31))
        b2 = ANALYSIS if rng.random() < 0.7 else rand_date(rng, date(2026, 4, 1), ANALYSIS)
        hz = _hz(rng, ([5, 10], [5, 10], [10, 20], [5]))
        segs = [{"name": "a", "start": a1.isoformat(), "end": a2.isoformat()},
                {"name": "b", "start": b1.isoformat(), "end": b2.isoformat()}]
        q = rng.choice(SCAN_REGIMES).format(t=t, t_loc=loc(t), a1=tr_date(a1, st),
                                            a2=tr_date(a2, st), b1=tr_date(b1, st),
                                            b2=tr_date(b2, st), h=_hz_txt(hz))
        args.update(rules=["low_below_bb_lower"], direction="up", horizons=hz,
                    start=a1.isoformat(), end=b2.isoformat(), as_of=A, segments=segs)
        key = ("condition_scan", t, ("low_below_bb_lower",), a1.isoformat(), b2.isoformat())
    calls = [*quality([t], args["as_of"]), call("detect_reversal_events", **args)]
    return Item("condition_scan", q, calls, {"key": key, "ticker": t, "kind": kind,
                                             "rule_key": ("condition_scan", t,
                                                          tuple(args["rules"]))})


# ------------------------------------------------------------------------------ rule backtest
ENTRIES = [
    ("RSI(14) {x} üzerine çıktığında ertesi gün açılışta al", lambda x: [f"rsi_cross_above_{x}"],
     [45, 50, 55, 60]),
    ("kapanış alt Bollinger bandının altında VE RSI(14) < {xr} ise ertesi gün açılışta al",
     lambda x: ["close_below_bb_lower", f"rsi_below_{x}"], [25, 30, 35]),
    ("RSI(14) {x} altına düştüğünde ertesi gün açılışta al", lambda x: [f"rsi_below_{x}"],
     [25, 30, 35]),
    ("fiyat orta Bollinger bandını yukarı kestiğinde ertesi gün açılışta al",
     lambda x: ["close_cross_above_bb_mid"], [0]),
    ("MACD sinyal çizgisini yukarı kestiğinde ertesi gün açılışta al",
     lambda x: ["macd_cross_above_macd_signal"], [0]),
    ("50 günlük ortalama 200 günlük ortalamayı yukarı kestiğinde ertesi gün açılışta al",
     lambda x: ["sma_50_cross_above_sma_200"], [0]),
]
EXITS = [
    ("{n} işlem günü sonra sat", None, [5, 10, 15, 20]),
    ("kapanış orta Bollinger bandının (20 günlük SMA) altına indiğinde ertesi gün açılışta sat",
     ["close_below_bb_mid"], [0]),
    ("RSI(14) {y} üzerine çıktığında ertesi gün açılışta sat", "rsi_above", [65, 70, 75]),
    ("MACD sinyal çizgisini aşağı kestiğinde ertesi gün açılışta sat",
     ["macd_cross_below_macd_signal"], [0]),
]
RULE_TEMPLATES = [
    "{t} için şu kuralı test et: {entry}, {exit}. {is1} – {is2} dönemini örneklem içi, {os1} – "
    "{os2} dönemini örneklem dışı kabul et. Her iki dönem için işlem sayısını, kazanma oranını, "
    "maliyet sonrası toplam getiriyi ve al-tut getirisini ver. Bu kural doğrulanmış sayılabilir "
    "mi?",
    "{t} için şu kuralı walk-forward yöntemiyle test et: {entry}; {exit}. Kuralı {is1} – {is2} "
    "döneminde kur, {os1} – {os2} döneminde parametreleri değiştirmeden test et. Her iki dönem "
    "için işlem sayısı, kazanma oranı, maliyet sonrası toplam getiri, Sharpe oranı ve maksimum "
    "düşüşü ver ve al-tut ile karşılaştır. Örneklem dışında getirinin büyük kısmı tek bir "
    "işlemden mi geldi?",
    "Kural testi ({t}): {entry}; {exit}. Örneklem içi {is1} – {is2}, örneklem dışı {os1} – "
    "{os2}. Sonuçlar iki dönemde tutarlı mı?",
]


def gen_rule(rng: random.Random) -> Item:
    t = rng.choice(UNIVERSE)
    et, ef, ex = rng.choice(ENTRIES)
    x = rng.choice(ex)
    entry_rules = ef(x)
    entry = et.format(x=num_gen(x) if x else "", xr=x)
    xt, xf, xs = rng.choice(EXITS)
    y = rng.choice(xs)
    args: dict = {}
    if xf is None:
        args["hold_days"] = y
        exit_ = xt.format(n=y)
    elif xf == "rsi_above":
        args["exit_rules"] = [f"rsi_above_{y}"]
        exit_ = xt.format(y=num_gen(y))
    else:
        args["exit_rules"] = list(xf)
        exit_ = xt
    split = rng.choice([date(2025, 1, 1), date(2025, 7, 1), date(2026, 1, 1), date(2025, 4, 1)])
    is1, is2 = DATA_START, date.fromordinal(split.toordinal() - 1)
    os1, os2 = split, ANALYSIS
    st = rng.randint(0, 1)
    q = rng.choice(RULE_TEMPLATES).format(t=t, entry=entry, exit=exit_, is1=tr_date(is1, st),
                                          is2=tr_date(is2, st), os1=tr_date(os1, st),
                                          os2=tr_date(os2, st))
    periods = [{"name": "örneklem içi", "start": is1.isoformat(), "end": is2.isoformat()},
               {"name": "örneklem dışı", "start": os1.isoformat(), "end": os2.isoformat()}]
    calls = [*quality([t], A),
             call("run_backtest", strategy="rule", ticker=t, start=is1.isoformat(), end=A,
                  entry_rules=entry_rules, periods=periods, **args)]
    return Item("rule_backtest", q, calls, {
        "key": ("rule_backtest", t, tuple(entry_rules), str(args), split.isoformat()),
        "rule_key": ("rule_backtest", t, tuple(entry_rules)), "ticker": t})


# -------------------------------------------------------------------- squeeze and divergence
SQUEEZE_TEMPLATES = [
    "{t_loc} Bollinger bant genişliğinin (üst bant − alt bant) / orta bant olarak hesaplandığı "
    "en dar dönemleri (bant daralması / squeeze) {s} – {e} arasında bul. Her daralmadan sonra "
    "kırılım hangi yöne oldu? İlk kırılım yanıltıcı (sahte kırılım) mıydı? Kırılımdan sonraki "
    "{h} işlem günü getirisi nedir?",
    "{s} – {e} döneminde {t} için Bollinger sıkışmalarını listele; sıkışma sonrası kırılımlar "
    "yukarı mı aşağı mı oldu ve {h} işlem gününde ne kadar sürdü?",
    "{t_loc} bant daralması sonrası kırılımlar ({s} – {e}) güvenilir miydi? Sahte kırılımları "
    "ve {h} işlem günü sonraki getirileri ver.",
]
DIV_TEMPLATES = [
    "{t_loc} {s} – {e} döneminde {kind_tr} RSI uyumsuzluğu ({def_tr}) adaylarını algoritmik "
    "olarak tespit et. Uyumsuzluğu nasıl tanımladığını açıkla. {m} {pk} bir uyumsuzluk muydu? "
    "Her aday olaydan sonraki {h} işlem günü getirisi nedir?",
    "{t} için {s} – {e} arasında {kind_tr} RSI uyumsuzluklarını bul; {m} {pk} uyumsuzluk "
    "sayılır mı? Sonraki {h} işlem günü ne oldu?",
]


def gen_squeeze(rng: random.Random) -> Item:
    t = rng.choice(UNIVERSE)
    s, e = _range(rng, 200)
    hz = _hz(rng, ([20], [10, 20], [5, 10, 20]))
    st = rng.randint(0, 1)
    q = rng.choice(SQUEEZE_TEMPLATES).format(t=t, t_loc=loc(t), s=tr_date(s, st),
                                             e=tr_date(e, st), h=_hz_txt(hz))
    calls = [*quality([t], e.isoformat()),
             call("detect_reversal_events", ticker=t, event_type="bb_squeeze",
                  as_of=e.isoformat(), start=s.isoformat(), end=e.isoformat(), horizons=hz)]
    return Item("squeeze", q, calls, {"key": ("squeeze", t, s.isoformat()), "ticker": t})


def gen_divergence(rng: random.Random) -> Item:
    t = rng.choice(UNIVERSE)
    s, e = _range(rng, 300)
    hz = _hz(rng, ([20], [10, 20], [5, 20]))
    bear = rng.random() < 0.65
    kind = "rsi_bearish_divergence" if bear else "rsi_bullish_divergence"
    mdate = rand_date(rng, s, e)
    st = rng.randint(0, 1)
    q = rng.choice(DIV_TEMPLATES).format(
        t=t, t_loc=loc(t), s=tr_date(s, st), e=tr_date(e, st), h=_hz_txt(hz),
        kind_tr="negatif" if bear else "pozitif",
        def_tr="fiyat aynı veya daha yüksek tepe yaparken RSI'ın daha düşük tepe yapması" if bear
        else "fiyat aynı veya daha düşük dip yaparken RSI'ın daha yüksek dip yapması",
        m=f"{MONTHS_TR[mdate.month - 1]} {mdate.year}", pk="zirvesi" if bear else "dibi")
    calls = [*quality([t], e.isoformat()),
             call("detect_reversal_events", ticker=t, event_type=kind, as_of=e.isoformat(),
                  start=s.isoformat(), end=e.isoformat(), horizons=hz, pivot=5)]
    return Item("divergence", q, calls, {"key": ("divergence", t, kind), "ticker": t,
                                         "month": (mdate.year, mdate.month), "kind": kind})


# ------------------------------------------------------------------- earnings with momentum
EARN_TEMPLATES = [
    "{t_gen} {y} {qn}. çeyrek bilançosu KAP'ta açıklandıktan sonraki 1, 5 ve 20 işlem günü "
    "getirisini ve XU100'e göre anormal getirisini hesapla. Fiyat hareketinin ne kadarı bilanço "
    "etkisi, ne kadarı zaten süren teknik momentum? Bu iki etkiyi nasıl ayırırsın?",
    "{t} {y} {qn}. çeyrek bilançosu sonrası fiyat tepkisi nasıldı (1, 5, 20 gün, XU100'e göre)? "
    "Açıklama öncesinde hisse zaten yükselişte miydi; RSI seviyesi neydi?",
]


def gen_earnings(rng: random.Random) -> Item:
    t = rng.choice(WITH_FUNDAMENTALS)
    y, qn = rng.choice([(2024, 4), (2025, 1), (2025, 2), (2025, 3), (2025, 4), (2026, 1),
                        (2026, 2)])
    qend = _month_end(y, qn * 3)
    q = rng.choice(EARN_TEMPLATES).format(t=t, t_gen=gen(t), y=y, qn=qn)
    calls = [*quality([t], A),
             call("calculate_fundamental_change", ticker=t, start=qend.isoformat(), end=A,
                  include_momentum=True)]
    return Item("fundamental_reaction", q, calls, {"key": ("earnings_momentum", t, f"{y}Q{qn}"),
                                                   "ticker": t, "quarter": f"{y}Q{qn}",
                                                   "momentum": True})


GENERATORS_V2 = {"period_stats": gen_stats, "condition_scan": gen_scan, "rule_backtest": gen_rule,
                 "squeeze": gen_squeeze, "divergence": gen_divergence,
                 "earnings_momentum": gen_earnings}


def excluded(item: Item) -> bool:
    k = item.meta["key"]
    if k in INSTRUCTOR_KEYS or k[:4] in INSTRUCTOR_KEYS or k[:3] in INSTRUCTOR_KEYS:
        return True
    rk = item.meta.get("rule_key")
    return rk in INSTRUCTOR_KEYS


def generate_v2(counts: dict[str, int], seed: int, exclude: set | None = None) -> list[Item]:
    """Like questions.generate for the qa-v2 types; instructor combinations never appear."""
    rng = random.Random(seed)
    exclude = set(exclude or ())
    items, seen = [], set()
    for name, n in counts.items():
        tries = made = 0
        while made < n and tries < n * 40:
            tries += 1
            it = GENERATORS_V2[name](rng)
            if excluded(it) or it.key in exclude or (it.key, it.question) in seen:
                continue
            seen.add((it.key, it.question))
            items.append(it)
            made += 1
    return items
