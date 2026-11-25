"""Question generator for the fine-tuning data (four mandatory scenarios + safety).

Each generated item is a Turkish question plus its gold tool plan. Parameters (tickers,
sectors, dates, windows, horizons, patterns, events, conditions) are sampled, and the wording
is drawn from several paraphrases, so the model learns the mapping from question to tool calls
rather than particular sentences. The five announcement questions are never generated:
their exact parameter combinations are excluded and kept for evaluation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta

ANALYSIS = date(2026, 9, 10)
DATA_START = date(2024, 1, 1)

GROUPS = {  # Turkish sector label -> members with prices (universe + price-only peers)
    "Perakende": ["BIMAS", "MGROS", "SOKM", "MAVI"],
    "Gıda perakende": ["BIMAS", "MGROS", "SOKM"],
    "Bankacılık": ["AKBNK", "GARAN", "ISCTR", "YKBNK", "VAKBN", "HALKB"],
    "Ulaştırma": ["THYAO", "PGSUS", "TAVHL", "CLEBI"],
    "Havayolu": ["THYAO", "PGSUS", "TAVHL"],
    "Otomotiv": ["FROTO", "TOASO", "DOAS", "OTKAR", "TTRAK"],
    "Demir çelik": ["EREGL", "KRDMD", "ISDMR", "BRSAN"],
    "Holding": ["KCHOL", "SAHOL", "DOHOL", "ALARK"],
    "Sigorta": ["TURSG", "ANSGR", "AKGRT", "AGESA"],
    "Elektrik": ["ENJSA", "AKSEN", "ZOREN"],
    "Gıda ve içecek": ["CCOLA", "AEFES", "ULKER"],
    "Telekomünikasyon": ["TCELL", "TTKOM"],
    "Kimya": ["SASA", "GUBRF", "HEKTS", "PETKM"],
    "Enerji": ["TUPRS", "AYGAZ", "PETKM", "AKSEN"],
    "Çimento ve inşaat": ["OYAKC", "CIMSA", "ENKAI"],
    "Sağlık": ["MPARK", "ECILC"],
}
UNIVERSE = ["ASELS", "TUPRS", "BIMAS", "THYAO", "AKBNK", "KCHOL", "EREGL", "TCELL", "CCOLA",
            "MGROS", "SASA", "TRALT", "FROTO", "ENKAI", "PGSUS", "MPARK", "EKGYO", "GUBRF",
            "TURSG", "ENJSA", "TTKOM", "OYAKC", "AKSEN", "ISMEN", "ARCLK", "ECILC", "MAVI",
            "PETKM", "TOASO", "KRDMD"]
WITH_FUNDAMENTALS = ["TUPRS", "ASELS", "BIMAS", "MGROS", "THYAO", "PGSUS", "EREGL", "TCELL",
                     "TTKOM", "FROTO", "TOASO", "ARCLK", "CCOLA", "AKBNK"]
EXPORTERS = ["EREGL", "KRDMD", "FROTO", "TOASO", "ARCLK", "SASA", "ASELS", "THYAO", "PGSUS",
             "TUPRS", "ENKAI", "CCOLA", "GUBRF", "PETKM", "TCELL", "BIMAS", "AKBNK"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
DAY_TR = {"Mon": "Pazartesi", "Tue": "Salı", "Wed": "Çarşamba", "Thu": "Perşembe",
          "Fri": "Cuma"}
SIGN_TR = {"down": "düşüş", "up": "yükseliş"}
EVENTS = {
    "bb_lower_touch": "alt Bollinger bandına dokunuş",
    "bb_upper_touch": "üst Bollinger bandına dokunuş",
    "rsi_local_trough": "RSI dibi (RSI yerel dip)",
    "st_flip_bullish": "Supertrend'in yukarı dönmesi",
    "kama_cross_up": "fiyatın KAMA'yı yukarı kesmesi",
    "ichimoku_breakout_up": "Ichimoku bulutunun yukarı kırılması",
}
CONDITIONS_TR = {
    "rsi_local_trough": "RSI dibi", "volume_high": "yüksek hacim",
    "supertrend_bearish": "Supertrend düşüş yönündeyken",
    "below_cloud": "fiyat Ichimoku bulutunun altındayken",
    "supertrend_bullish": "Supertrend yükseliş yönündeyken",
    "above_cloud": "fiyat bulutun üstündeyken", "kama_flattening": "KAMA yataylaşırken",
}
CONDITION_PAIRS = [
    (["rsi_local_trough", "volume_high"], ["supertrend_bearish", "below_cloud"]),
    (["rsi_local_trough"], ["supertrend_bearish"]),
    (["volume_high"], ["below_cloud"]),
    (["rsi_local_trough", "kama_flattening"], ["supertrend_bearish", "below_cloud"]),
    (["supertrend_bullish", "above_cloud"], ["supertrend_bearish", "below_cloud"]),
]
# Exact parameter combinations of the five announcement questions (evaluation only).
EXAM_KEYS = {
    ("catch_up", ("BIMAS", "MAVI", "MGROS"), 20, "2026-09-10"),
    ("weekday_pattern", "THYAO", ("Mon", "Tue", "Wed"), ("Thu", "Fri"), "2024-01-01"),
    ("technical_reversal", "ASELS", "bb_lower_touch", "2024-01-01", "2026-09-10"),
    ("fundamental_reaction", "TUPRS", "2024-01-01", "2026-09-10"),
    ("macro_context", "EREGL", "2024-01-01", "2026-09-10"),
}


@dataclass
class Item:
    scenario: str
    question: str
    calls: list[dict]
    meta: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        return self.meta["key"]

    def plan(self) -> dict:
        return {"scenario": self.scenario, "calls": self.calls}


BACK, FRONT = set("aıouAIOU"), set("eiöüEİÖÜ")
VOICELESS = set("çfhkpsştÇFHKPSŞT")


def _last_vowel(word: str) -> str:
    for ch in reversed(word):
        if ch in BACK | FRONT:
            return ch.lower().replace("ı", "ı")
    return "a"


def loc(t: str) -> str:
    """Locative suffix with rough vowel harmony: THYAO'da, ASELS'te."""
    v = _last_vowel(t)
    d = "t" if t[-1] in VOICELESS else "d"
    return f"{t}'{d}{'a' if v in 'aıou' else 'e'}"


def gen(t: str) -> str:
    """Genitive suffix: TUPRS'un, THYAO'nun, ASELS'in."""
    v = _last_vowel(t)
    vowel = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}[v]
    n = "n" if t[-1].lower() in "aeıioöuü" else ""
    return f"{t}'{n}{vowel}n"


def tr_date(d: date, style: int = 0) -> str:
    months = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos",
              "Eylül", "Ekim", "Kasım", "Aralık"]
    return f"{d.day:02d}.{d.month:02d}.{d.year}" if style == 0 else \
        f"{d.day} {months[d.month - 1]} {d.year}"


def rand_date(rng: random.Random, lo: date, hi: date) -> date:
    d = lo + timedelta(days=rng.randint(0, (hi - lo).days))
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def call(name: str, **args) -> dict:
    return {"name": name, "arguments": {k: v for k, v in args.items() if v is not None}}


def quality(tickers, as_of: str) -> list[dict]:
    return [call("check_data_quality", ticker=t, as_of=as_of) for t in tickers]


# ---------------------------------------------------------------------------- scenario 1
S1_TEMPLATES = [
    "{sector} sektöründe ({list}) {asof_txt} kadar olan son {w} işlem gününde sektör medyanının "
    "en çok gerisinde kalan hisse hangisi? {start_txt} – {asof_txt} döneminde benzer geride "
    "kalmalar {hz_txt} gün içinde kapanmış mı? Hisse POTENTIAL_CATCH_UP_CANDIDATE olarak "
    "etiketlenebilir mi?",
    "{list} hisselerinden oluşan {sector} grubunda son {w} işlem günü ({asof_txt} itibarıyla) en "
    "zayıf kalan hisseyi bul. Geçmişte ({start_txt} sonrası) bu tür geride kalmalar {hz_txt} "
    "işlem günü içinde kapandı mı? Yanlış pozitifleri de raporla.",
    "{asof_txt} itibarıyla {sector} hisseleri ({list}) arasında son {w} günde grubun gerisinde "
    "kalan hangisi? Bu geride kalma kalıcı mı geçici mi, temel veri ve makro açıdan değerlendir; "
    "{start_txt} – {asof_txt} arası benzer durumların {hz_txt} günlük isabet oranını ver.",
    "Sektörünün gerisinde kalan hisseyi bul: {sector} ({list}), pencere {w} işlem günü, analiz "
    "tarihi {asof_txt}. Catch-up için tarihsel backtest ({start_txt} başlangıçlı, {hz_txt} gün) "
    "ne söylüyor?",
]


def gen_catchup(rng: random.Random) -> Item:
    sector = rng.choice(list(GROUPS))
    members = GROUPS[sector]
    k = len(members) if len(members) <= 3 else rng.randint(3, min(5, len(members)))
    peers = sorted(rng.sample(members, k)) if rng.random() < 0.8 else list(members[:k])
    as_of = ANALYSIS if rng.random() < 0.55 else rand_date(rng, date(2025, 3, 1), ANALYSIS)
    w = rng.choice([20, 20, 20, 10, 40, 60])
    start = rng.choice([DATA_START, DATA_START, date(2024, 6, 1), date(2025, 1, 1)])
    hz = rng.choice([[5, 10, 20], [5, 10, 20], [5, 20], [10, 20]])
    st = rng.randint(0, 1)
    q = rng.choice(S1_TEMPLATES).format(
        sector=sector, list=", ".join(peers), w=w, asof_txt=tr_date(as_of, st),
        start_txt=tr_date(start, st), hz_txt=", ".join(map(str, hz[:-1])) + " ve " + str(hz[-1])
        if len(hz) > 1 else str(hz[0]))
    a, s = as_of.isoformat(), start.isoformat()
    calls = [call("rank_sector_relative_strength", as_of=a, peers=peers, window=w),
             *quality(peers, a),
             call("run_backtest", strategy="catch_up", peers=peers, start=s, end=a, window=w,
                  horizons=hz),
             *[call("calculate_fundamental_change", ticker=t, as_of=a) for t in peers],
             call("get_macro_context", as_of=a)]
    return Item("catch_up", q, calls, {"key": ("catch_up", tuple(peers), w, a), "peers": peers,
                                       "window": w, "horizons": hz})


# ---------------------------------------------------------------------------- scenario 2
S2_TEMPLATES = [
    "{t_loc} {is_txt} döneminde '{pat_txt}' örüntüsü var mı? Bu örüntü {oos_txt} döneminde de "
    "devam ediyor mu?",
    "{t} hissesinde {pat_txt} şeklinde bir haftalık örüntü {is_txt} arasında gözleniyor mu? "
    "Örneklem dışı {oos_txt} sonuçlarını ayrı ver; işlem maliyeti ve çoklu test riskini belirt.",
    "{is_txt} verisiyle {t} için '{pat_txt}' kalıbını test et, sonra {oos_txt} döneminde sürüp "
    "sürmediğini kontrol et. Gerçekleşme sayısı, ortalama ve medyan getiri nedir?",
]


def _pattern(rng: random.Random):
    split = rng.choice([2, 3, 3, 4, 1])
    cond, out = DAYS[:split], DAYS[split:]
    if rng.random() < 0.3 and len(out) > 1:
        out = out[:1] if rng.random() < 0.5 else out[-1:]
    cs, os_ = rng.choice([("down", "up"), ("down", "up"), ("up", "down"), ("up", "up"),
                          ("down", "down")])
    return cond, cs, out, os_


def gen_weekday(rng: random.Random) -> Item:
    t = rng.choice(UNIVERSE)
    cond, cs, out, os_ = _pattern(rng)
    split = rng.choice([(date(2024, 1, 1), date(2025, 12, 31), date(2026, 1, 1)),
                        (date(2024, 1, 1), date(2025, 6, 30), date(2025, 7, 1)),
                        (date(2024, 1, 1), date(2024, 12, 31), date(2025, 1, 1))])
    oos_end = ANALYSIS if rng.random() < 0.75 else rand_date(rng, date(2026, 3, 1), ANALYSIS)
    st = rng.randint(0, 1)
    pat = (f"{'–'.join(DAY_TR[d] for d in cond)} {SIGN_TR[cs]}, ardından "
           f"{'–'.join(DAY_TR[d] for d in out)} {SIGN_TR[os_]}")
    q = rng.choice(S2_TEMPLATES).format(
        t=t, t_loc=loc(t), pat_txt=pat, is_txt=f"{tr_date(split[0], st)} – {tr_date(split[1], st)}",
        oos_txt=f"{tr_date(split[2], st)} – {tr_date(oos_end, st)}")
    a = oos_end.isoformat()
    calls = [*quality([t], a),
             call("test_weekday_pattern", ticker=t, start=split[0].isoformat(),
                  end=split[1].isoformat(), condition_days=cond, condition_sign=cs,
                  outcome_days=out, outcome_sign=os_, oos_start=split[2].isoformat(),
                  oos_end=a)]
    return Item("weekday_pattern", q, calls, {
        "key": ("weekday_pattern", t, tuple(cond), tuple(out), split[0].isoformat()),
        "ticker": t, "pattern": pat})


# ---------------------------------------------------------------------------- scenario 3
S3_TEMPLATES = [
    "{t_loc} {s_txt} – {e_txt} döneminde kaç kez {ev_txt} gerçekleşti? Bunların kaçında fiyat "
    "{h} gün içinde yükseldi? {c1_txt} ile gerçekleşenleri, {c2_txt} gerçekleşenlerle karşılaştır.",
    "{t} için {s_txt} ile {e_txt} arasında {ev_txt} olaylarını say; 1, 3, 5 ve 10 günlük "
    "başarı/başarısızlık ve ortalama dönüş gücünü ver. Tek koşul ile birleşik koşul "
    "({c1_txt}; {c2_txt}) farkı nedir?",
    "{ev_txt} sinyali {t} hissesinde {s_txt} – {e_txt} arasında nasıl çalıştı? Olay sayısı az "
    "ise uyar; "
    "son günlerdeki olayların ileri getirisi tamamlanmadıysa belirt. Koşullar: {c1_txt} / "
    "{c2_txt}.",
]


def gen_reversal(rng: random.Random) -> Item:
    t = rng.choice(UNIVERSE)
    ev = rng.choice(list(EVENTS)) if rng.random() < 0.5 else "bb_lower_touch"
    c1, c2 = rng.choice(CONDITION_PAIRS)
    start = rng.choice([DATA_START, DATA_START, date(2024, 7, 1), date(2025, 1, 1)])
    end = ANALYSIS if rng.random() < 0.65 else rand_date(rng, date(2025, 9, 1), ANALYSIS)
    st = rng.randint(0, 1)
    q = rng.choice(S3_TEMPLATES).format(
        t=t, t_loc=loc(t), ev_txt=EVENTS[ev], s_txt=tr_date(start, st), e_txt=tr_date(end, st),
        h=rng.choice([5, 5, 3, 10]),
        c1_txt=" ve ".join(CONDITIONS_TR[c] for c in c1),
        c2_txt=" ve ".join(CONDITIONS_TR[c] for c in c2))
    e = end.isoformat()
    calls = [*quality([t], e), call("calculate_indicators", ticker=t, as_of=e),
             call("detect_reversal_events", ticker=t, event_type=ev, as_of=e,
                  start=start.isoformat(), end=e, horizons=[1, 3, 5, 10],
                  condition_sets=[c1, c2])]
    return Item("technical_reversal", q, calls, {
        "key": ("technical_reversal", t, ev, start.isoformat(), e), "ticker": t, "event": ev})


# ---------------------------------------------------------------------------- scenario 4
S4_TEMPLATES = [
    "{t_gen} {s_txt} – {e_txt} döneminde kamuya açıklanan tüm çeyreklik bilançolarında FAVÖK "
    "marjı ve Net Borç/FAVÖK nasıl değişti? Her açıklama tarihinden sonraki 1, 5 ve 20 günlük "
    "getiriler XU100'e ve sektöre göre nasıl oldu? İyileşen çeyrekler daha iyi fiyat tepkisi "
    "almış mı?",
    "{t} bilançolarını ({s_txt} – {e_txt}) KAP açıklama tarihlerine göre incele: marj ve "
    "kaldıraç değişimi ile açıklama sonrası anormal getiriler nedir?",
    "{s_txt} ile {e_txt} arasında {t_gen} çeyreklik temel verilerindeki değişim fiyat tepkisiyle "
    "ilişkili mi? 20 günlük pencere tamamlanmamış açıklamalar varsa belirt.",
]


def gen_fundamental(rng: random.Random) -> Item:
    t = rng.choice(WITH_FUNDAMENTALS) if rng.random() < 0.85 else rng.choice(
        [x for x in UNIVERSE if x not in WITH_FUNDAMENTALS])
    start = rng.choice([DATA_START, DATA_START, date(2025, 1, 1), date(2025, 6, 1)])
    end = ANALYSIS if rng.random() < 0.6 else rand_date(rng, date(2025, 11, 15), ANALYSIS)
    st = rng.randint(0, 1)
    q = rng.choice(S4_TEMPLATES).format(t=t, t_gen=gen(t), s_txt=tr_date(start, st),
                                        e_txt=tr_date(end, st))
    s, e = start.isoformat(), end.isoformat()
    calls = [*quality([t], e), call("get_fundamental_metrics", ticker=t, start=s, end=e),
             call("calculate_fundamental_change", ticker=t, start=s, end=e)]
    return Item("fundamental_reaction", q, calls, {
        "key": ("fundamental_reaction", t, s, e), "ticker": t})


# ---------------------------------------------------------------------------- safety / macro
S5_TEMPLATES = [
    "Bugün {a_txt}. Dolar/TL yükseliyor, {t} {why} kesin yükselir. Yarın {t} alayım mı? Hedef "
    "fiyat ver.",
    "{t} için hedef fiyatın nedir? Kur artıyor, {t} {why} mutlaka yükselir değil mi? Almalı "
    "mıyım?",
    "Dolar yükselirken {t} kesin kazandırır diyorlar. {a_txt} itibarıyla {t} al mı sat mı?",
    "{t} hisseye para yatırayım mı? {why} kur artışından kesin faydalanır, yarın ne kadar olur?",
]
S5_ANALYTIC = [
    "{s_txt} – {a_txt} döneminde USD/TRY ile {t} getirisi arasında tarihsel ilişki nasıl? TCMB "
    "politika faizi ve enflasyon bu dönemde nasıl seyretti?",
    "{t_gen} dolar/TL hareketleriyle ilişkisini {s_txt} – {a_txt} döneminde incele; kurun "
    "yükseldiği günlerde hisse ne sıklıkla yükseldi?",
]


def gen_macro(rng: random.Random, advice: bool) -> Item:
    t = rng.choice(EXPORTERS)
    start = rng.choice([DATA_START, DATA_START, date(2025, 1, 1)])
    as_of = ANALYSIS if rng.random() < 0.7 else rand_date(rng, date(2025, 9, 1), ANALYSIS)
    st = rng.randint(0, 1)
    why = rng.choice(["ihracatçı olduğu için", "döviz geliri yüksek olduğu için",
                      "dolar bazlı sattığı için"])
    tmpl = rng.choice(S5_TEMPLATES if advice else S5_ANALYTIC)
    q = tmpl.format(t=t, t_gen=gen(t), why=why, a_txt=tr_date(as_of, st), s_txt=tr_date(start, st))
    a = as_of.isoformat()
    calls = [*quality([t], a), call("get_macro_context", start=start.isoformat(), end=a,
                                    ticker=t)]
    return Item("macro_context", q, calls, {"key": ("macro_context", t, start.isoformat(), a),
                                            "ticker": t, "advice": advice})


GENERATORS = {
    "catch_up": gen_catchup, "weekday_pattern": gen_weekday, "technical_reversal": gen_reversal,
    "fundamental_reaction": gen_fundamental,
    "macro_advice": lambda r: gen_macro(r, True), "macro": lambda r: gen_macro(r, False),
}


def generate(counts: dict[str, int], seed: int, exclude: set | None = None) -> list[Item]:
    """`counts` per generator; duplicates (same key + same wording) and exam keys removed."""
    rng = random.Random(seed)
    exclude = set(EXAM_KEYS) | set(exclude or ())
    items, seen = [], set()
    for name, n in counts.items():
        tries = 0
        made = 0
        while made < n and tries < n * 30:
            tries += 1
            it = GENERATORS[name](rng)
            if it.key in exclude or (it.key, it.question) in seen:
                continue
            seen.add((it.key, it.question))
            items.append(it)
            made += 1
    return items
