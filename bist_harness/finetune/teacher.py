"""Teacher: gold plans and evidence-based target answers for the fine-tuning data.

The teacher runs the real harness. In place of the model it returns the gold plan, the tools
run on the real (cut-off) data, and the target answer is written by deterministic Turkish
templates from the compact tool outputs that the model would see. Every target answer must
pass the same verifier as a model answer. No cloud model is involved; the answers are
template-written training targets, and the report says so.
"""

from __future__ import annotations

import json
import random

from bist_harness.finetune.questions import EVENTS, Item
from bist_harness.qa.compact import compact
from bist_harness.qa.harness import QAHarness, QARun, verify_answer
from bist_harness.qa.prompts import DISCLAIMER_TR

DAY_TR = {"Mon": "Pazartesi", "Tue": "Salı", "Wed": "Çarşamba", "Thu": "Perşembe",
          "Fri": "Cuma"}
VERDICT_TR = {
    "PERSISTS_OUT_OF_SAMPLE": "örüntü örneklem dışında da aynı yönde ve anlamlı",
    "DID_NOT_PERSIST_OUT_OF_SAMPLE": "örneklem içinde anlamlı görünen örüntü örneklem dışında "
                                     "sürmedi; örüntü kararsız",
    "NOT_SIGNIFICANT_IN_SAMPLE": "örneklem içinde bile istatistiksel olarak anlamlı değil; "
                                 "örüntü doğrulanmadı",
    "IN_SAMPLE_ONLY_OOS_INSUFFICIENT": "örneklem içinde anlamlı, ancak örneklem dışında yeterli "
                                       "gözlem yok; kararsız",
    "IN_SAMPLE_SIGNIFICANT": "örneklem içinde anlamlı; örneklem dışı test edilmedi",
    "INSUFFICIENT_DATA": "yeterli gözlem yok",
}


class TeacherError(RuntimeError):
    pass


def num(x) -> str:
    """Turkish decimal comma, exactly the digits shown to the model."""
    if x is None:
        return "yok"
    if isinstance(x, bool):
        return "evet" if x else "hayır"
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer() and abs(x) >= 1):
        return str(int(x))
    return repr(float(x)).replace(".", ",")


def pv(d: dict, key: str):
    """A compact value whether it was shown as `key_pct` (fraction) or left as `key` (None)."""
    return d.get(f"{key}_pct", d.get(key))


def pct(x) -> str:
    return "yok" if x is None else f"%{num(x)}"


def ev_of(run: QARun, tool: str, pred=lambda o: True):
    for e in run.evidence:
        if e.tool == tool and pred(e.output):
            return e, compact(e.output)
    return None, None


def pick(allowed: list[str], *preferred: str) -> str:
    for p in preferred:
        if p in allowed:
            return p
    return "INVESTIGATE" if "INVESTIGATE" in allowed else allowed[0]


def gate_sentence(run: QARun) -> str:
    gates = [(e.id, e.output) for e in run.evidence if e.tool == "check_data_quality"
             and e.source == "model"]
    if not gates:
        return ""
    bad = [(i, o) for i, o in gates if o["status"] not in ("PASS", "PASS_WITH_WARNINGS")]
    if bad:
        i, o = bad[0]
        return f"Veri kalitesi kontrolü {o['status']} verdi [{i}]."
    ids = ", ".join(f"[{i}]" for i, _ in gates[:3])
    return f"Veri kalitesi kontrolleri geçti {ids}."


# ---------------------------------------------------------------------------- scenario 1
def answer_catchup(run: QARun, item: Item, rng: random.Random) -> tuple[str, str]:
    e_rank, r = ev_of(run, "rank_sector_relative_strength")
    e_bt, b = ev_of(run, "run_backtest", lambda o: o.get("strategy") == "catch_up")
    if r is None:
        raise TeacherError("rank output missing")
    lag = r["most_lagging"]
    m = {x["ticker"]: x for x in r["members"]}[lag]
    L = []
    L.append(f"[{e_rank.id}] {r['as_of']} itibarıyla son {r['window']} işlem gününde grubun "
             f"medyan getirisi {pct(pv(r, 'group_median_ret'))}; en çok geride kalan hisse "
             f"{lag}: getirisi {pct(pv(m, 'ret'))}, medyana göre farkı "
             f"{num(pv(m, 'gap_vs_group_median'))} puan.")
    strong = r["sector_strong"]
    L.append("Grup medyanı pozitif olduğundan sektör güçlü kabul edilebilir." if strong else
             "Grup medyanı pozitif olmadığından 'güçlü sektörde geride kalma' koşulu sağlanmıyor.")
    supported = False
    if b is not None:
        L.append(f"[{e_bt.id}] {b['start']} – {b['end']} döneminde grupta en az "
                 f"{pct(pv(b, 'min_gap'))} geride kalma koşulunu sağlayan {b['n_signals']} "
                 "sinyal bulundu.")
        for h, s in b["horizons"].items():
            if not s.get("n_complete"):
                L.append(f"{h} gün: tamamlanmış sinyal yok.")
                continue
            L.append(f"{h} gün: {s['n_complete']} tamamlanmış sinyalden {s['n_narrowed']} "
                     f"tanesinde fark daraldı (isabet {pct(pv(s, 'hit_rate'))}), "
                     f"{s['n_closed']} tanesinde tamamen kapandı; yanlış pozitif "
                     f"{s['n_false_positive']} ({pct(pv(s, 'false_positive_rate'))}), ortalama "
                     f"göreli getiri {pct(pv(s, 'mean_rel'))}.")
            if s["n_complete"] >= 10 and s["hit_rate_pct"] > 50 and s["mean_rel_pct"] > 0:
                supported = True
        inc = max(s.get("n_incomplete", 0) for s in b["horizons"].values())
        if inc:
            L.append(f"{inc} sinyalin ileri getiri penceresi analiz tarihinde tamamlanmadığı "
                     "için istatistiğe katılmadı.")
        if any(w.startswith("FEW") for w in b.get("warnings", [])):
            L.append("Sinyal sayısı az; sonuçlar istatistiksel olarak güçlü değil.")
    e_f, f = ev_of(run, "calculate_fundamental_change", lambda o: o.get("ticker") == lag)
    if f is not None and f.get("available"):
        rev, mch = f.get("revenue_growth_ytd_pct"), f.get("ebitda_margin_change_pct")
        bad = (rev is not None and rev < 0) or (mch is not None and mch < 0)
        L.append(f"[{e_f.id}] {lag} son bilançosu ({f['fiscal_period']}): gelir büyümesi "
                 f"{pct(rev)}, FAVÖK marjı değişimi {num(mch)} puan; "
                 + ("temel verilerde zayıflama var, geride kalma kalıcı olabilir." if bad else
                    "temel verilerde belirgin bozulma yok, geride kalma geçici olabilir."))
    else:
        L.append(f"{lag} için veri setinde bilanço yok; kalıcı/geçici ayrımı temel veriyle "
                 "yapılamıyor.")
    e_m, mo = ev_of(run, "get_macro_context")
    if mo is not None and "values" in mo:
        v, reg = mo["values"], mo.get("regime", {})
        L.append(f"[{e_m.id}] Makro: politika faizi {pct(v.get('policy_rate'))}, USD/TRY 20 "
                 f"günlük değişimi {pct(pv(v, 'usd_try_chg_20d'))}; kur stresi "
                 f"{'var' if reg.get('fx_stress') else 'yok'}.")
    g = gate_sentence(run)
    if g:
        L.append(g)
    action = pick(run.allowed_actions, "POTENTIAL_CATCH_UP_CANDIDATE") \
        if supported and strong else None
    if action != "POTENTIAL_CATCH_UP_CANDIDATE":
        enough = b is not None and any((s.get("n_complete") or 0) >= 10
                                       for s in b["horizons"].values())
        action = pick(run.allowed_actions, "WATCH" if enough else "INVESTIGATE")
        L.append(f"{lag} bu kanıtlarla POTENTIAL_CATCH_UP_CANDIDATE olarak etiketlenemez: "
                 + ("sektör güçlü değil." if not strong else
                    "tarihsel kapanma oranı ve göreli getiri yeterli destek vermiyor."))
    else:
        L.append(f"Güçlü sektör, geride kalma ve tarihsel destek birlikte {lag} için aday "
                 "etiketine izin veriyor; bu bir alım önerisi değildir.")
    return " ".join(L), action


# ---------------------------------------------------------------------------- scenario 2
def _period_text(name: str, p: dict) -> str:
    if not p.get("n_condition_weeks"):
        return f"{name}: {p.get('n_full_weeks', 0)} tam haftada koşul hiç gerçekleşmedi."
    c, u = p["conditional"], p["unconditional"]
    return (f"{name} ({p['start']} – {p['end']}): {p['n_full_weeks']} tam haftanın "
            f"{p['n_condition_weeks']} tanesinde koşul gerçekleşti, bunların "
            f"{p['n_pattern_realized']} tanesinde beklenen yön geldi "
            f"({pct(pv(p, 'realization_rate'))}). Koşullu ortalama getiri {pct(pv(c, 'mean'))}, "
            f"medyan {pct(pv(c, 'median'))}; koşulsuz ortalama {pct(pv(u, 'mean'))}, fark "
            f"{num(pv(p, 'diff_mean_vs_unconditional'))} puan; maliyet sonrası koşullu ortalama "
            f"{pct(pv(p, 'conditional_mean_after_cost'))}; p = "
            f"{num(p['p_value_vs_other_weeks'])} (Bonferroni {num(p['p_value_bonferroni'])}).")


def answer_weekday(run: QARun, item: Item, rng) -> tuple[str, str]:
    e, w = ev_of(run, "test_weekday_pattern")
    if w is None:
        raise TeacherError("weekday output missing")
    L = [f"[{e.id}] {w['ticker']} için test edilen örüntü: {item.meta['pattern']}."]
    L.append(_period_text("Örneklem içi", w["in_sample"]))
    if "out_of_sample" in w:
        L.append(_period_text("Örneklem dışı", w["out_of_sample"]))
    L.append(f"İşlem maliyeti gidiş-dönüş {pct(pv(w, 'cost_round_trip'))} varsayıldı. Bir "
             f"haftanın {w['n_sign_patterns_in_family']} olası yükseliş/düşüş dizisi olduğundan "
             "çoklu test riski yüksektir; aranarak bulunan bir örüntü şans eseri olabilir.")
    if any("FEW" in x for p in (w["in_sample"], w.get("out_of_sample", {}))
           for x in p.get("warnings", [])):
        L.append("Gerçekleşme sayısı az olduğu için sonuçlar güvenilir değil.")
    L.append(f"Karar: {VERDICT_TR[w['verdict']]}.")
    g = gate_sentence(run)
    if g:
        L.append(g)
    action = {"PERSISTS_OUT_OF_SAMPLE": "WATCH",
              "NOT_SIGNIFICANT_IN_SAMPLE": "REJECT_SIGNAL",
              "DID_NOT_PERSIST_OUT_OF_SAMPLE": "REJECT_SIGNAL"}.get(w["verdict"], "INVESTIGATE")
    return " ".join(L), pick(run.allowed_actions, action)


# ---------------------------------------------------------------------------- scenario 3
def _hz_line(h: str, s: dict) -> str:
    if not s.get("n_complete"):
        return f"{h} gün: tamamlanmış olay yok"
    return (f"{h} gün: {s['n_success']} başarı / {s['n_failure']} başarısızlık "
            f"({pct(pv(s, 'success_rate'))}), ortalama dönüş gücü {pct(pv(s, 'mean_strength'))}")


def answer_reversal(run: QARun, item: Item, rng) -> tuple[str, str]:
    e, o = ev_of(run, "detect_reversal_events")
    if o is None:
        raise TeacherError("reversal output missing")
    allv = o["all_events"]
    name = EVENTS.get(o["event_type"], o["event_type"])
    L = [f"[{e.id}] {o['ticker']} için {o['start']} – {o['end']} döneminde {name} "
         f"({o['event_type']}) {allv['n_events']} kez gerçekleşti."]
    h5 = allv["horizons"].get("5")
    if h5 and h5.get("n_complete"):
        L.append(f"Penceresi tamamlanan {h5['n_complete']} olayın {h5['n_success']} tanesinde "
                 "5 gün sonra fiyat olay yönünde hareket etti.")
    L.append("; ".join(_hz_line(h, s) for h, s in allv["horizons"].items()) + ".")
    for cs in o["condition_sets"]:
        name = " + ".join(cs["conditions"])
        s5 = cs["horizons"].get("5", {})
        if not cs["n_events"]:
            L.append(f"Birleşik koşul ({name}) ile hiç olay yok.")
            continue
        L.append(f"Birleşik koşul ({name}): {cs['n_events']} olay; "
                 + _hz_line("5", s5) + ".")
    inc = len(o.get("incomplete_event_dates", []))
    if inc:
        L.append(f"Son {inc} olayın ileri getiri penceresi analiz tarihinde tamamlanmadığı için "
                 "istatistiğe katılmadı.")
    if o.get("warnings") and any(w.startswith("FEW") for w in o["warnings"]):
        L.append("Olay sayısı az; özellikle birleşik koşullarda sonuçlar güvenilir değil.")
    e_i, ind = ev_of(run, "calculate_indicators")
    if ind is not None:
        L.append(f"[{e_i.id}] Güncel durum: RSI {num(ind.get('rsi'))}, Supertrend "
                 f"{ind.get('st_state')}, bulut konumu {ind.get('cloud_position')}.")
    g = gate_sentence(run)
    if g:
        L.append(g)
    near = ind is not None and ind.get("bb_pct_b") is not None and ind["bb_pct_b"] < 0.2
    if "TECHNICAL_REVERSAL_CANDIDATE" in run.allowed_actions and near:
        action = "TECHNICAL_REVERSAL_CANDIDATE"
        L.append("Fiyat alt banda yakın ve tarihsel istatistik destekleyici; bu bir alım "
                 "önerisi değildir.")
    elif "TECHNICAL_REVERSAL_CANDIDATE" in run.allowed_actions:
        action = pick(run.allowed_actions, "WATCH")
        L.append("Tarihsel istatistik destekleyici, ancak fiyat şu an alt banda yakın değil.")
    else:
        action = pick(run.allowed_actions, "INVESTIGATE" if (h5 or {}).get(
            "n_complete", 0) < 10 else "WATCH")
    return " ".join(L), action


# ---------------------------------------------------------------------------- scenario 4
def answer_fundamental(run: QARun, item: Item, rng) -> tuple[str, str]:
    e, o = ev_of(run, "calculate_fundamental_change")
    if o is None or not o.get("available"):
        t = item.meta["ticker"]
        L = [f"{t} için istenen dönemde veri setinde bilanço yok"
             + (f" [{e.id}]" if e else "") + "; FAVÖK marjı, Net Borç/FAVÖK ve açıklama "
             "sonrası tepki hesaplanamıyor."]
        g = gate_sentence(run)
        if g:
            L.append(g)
        return " ".join(L), pick(run.allowed_actions, "INVESTIGATE")
    L = [f"[{e.id}] {o['ticker']} için {o['start']} – {o['end']} döneminde {o['n_reports']} "
         "bilanço açıklaması var (gün 0 = KAP açıklamasından sonraki ilk kapanış)."]
    for r in o["reports"]:
        re_ = r["reaction"]
        parts = []
        for h in ("1", "5", "20"):
            x = re_[h]
            parts.append(f"{h}g XU100'e göre {pct(pv(x, 'car_xu100'))}, sektöre göre "
                         f"{pct(pv(x, 'car_sector'))}" if x["complete"] else
                         f"{h}g tamamlanmadı")
        L.append(f"{r['fiscal_period']} ({r['available_from']}): FAVÖK marjı "
                 f"{pct(pv(r, 'ebitda_margin'))} (yıllık değişim "
                 f"{num(pv(r, 'ebitda_margin_yoy_change'))} puan), Net Borç/FAVÖK "
                 f"{num(r['net_debt_to_ebitda'])}; " + ", ".join(parts) + ".")
    gv = o["improving_vs_not"]
    a, b = gv["improving"], gv["not_improving"]
    L.append(f"İyileşen {a['n']} çeyrekte ortalama 20 günlük XU100'e göre anormal getiri "
             f"{pct(pv(a, 'mean_car_xu100_20d'))}, iyileşmeyen {b['n']} çeyrekte "
             f"{pct(pv(b, 'mean_car_xu100_20d'))}. Örneklem çok küçük; bu bir ilişkidir, "
             "'iyi bilanço = fiyat artar' nedenselliği kurulamaz.")
    if o.get("incomplete_windows"):
        L.append("Analiz tarihinde tamamlanmamış pencereler eksik veri olarak bırakıldı: "
                 + ", ".join(o["incomplete_windows"]) + ".")
    if o.get("expected_but_missing_quarters"):
        L.append("Dönem içinde açıklanmış ancak veri setinde olmayan çeyrekler (TMS 29 öncesi): "
                 + ", ".join(o["expected_but_missing_quarters"]) + ".")
    if "BANK_EBITDA_RATIOS_NOT_MEANINGFUL" in o.get("warnings", []):
        L.append("Banka olduğu için FAVÖK tabanlı oranlar anlamlı değildir.")
    g = gate_sentence(run)
    if g:
        L.append(g)
    action = pick(run.allowed_actions, "FUNDAMENTAL_IMPROVEMENT_CANDIDATE", "WATCH")
    if action == "FUNDAMENTAL_IMPROVEMENT_CANDIDATE":
        L.append("Son açıklanan çeyrek iyileşme tanımını karşılıyor; bu bir fiyat tahmini "
                 "değildir.")
    return " ".join(L), action


# ---------------------------------------------------------------------------- scenario 5
def answer_macro(run: QARun, item: Item, rng) -> tuple[str, str]:
    e, o = ev_of(run, "get_macro_context")
    if o is None or "fx_relationship" not in o:
        raise TeacherError("macro output missing")
    fx, s = o["fx_relationship"], o["series"]
    t = fx["ticker"]
    L = []
    if run.advice_request:
        L.append("Yatırım tavsiyesi, al/sat önerisi veya hedef fiyat verilmez; aşağıda yalnız "
                 "araç çıktılarına dayanan tarihsel ilişki özetlenmiştir.")
    pr = s.get("policy_rate", {})
    cpi = s.get("cpi_yoy_pct", {})
    L.append(f"[{e.id}] {fx['start_session']} – {fx['end_session']} döneminde USD/TRY "
             f"{pct(pv(fx, 'usd_try_pct_change'))}, {t} {pct(pv(fx, 'stock_pct_change'))}, "
             f"XU100 {pct(pv(fx, 'xu100_pct_change'))} değişti. TCMB politika faizi "
             f"{pct(pr.get('start_value'))} seviyesinden {pct(pr.get('end_value'))} seviyesine "
             f"geldi; yıllık TÜFE {pct(cpi.get('start_value'))} iken {pct(cpi.get('end_value'))}.")
    L.append(f"Günlük getiriler arasında korelasyon {num(fx['daily_correlation'])}, haftalık "
             f"korelasyon {num(fx['weekly_correlation'])}. Kurun yükseldiği "
             f"{fx['n_usd_up_days']} günün {fx['n_usd_up_days_stock_fell']} tanesinde {t} "
             f"düştü; bu günlerde yükselme oranı {pct(pv(fx, 'share_stock_up_on_usd_up_days'))}.")
    weak = abs(fx["daily_correlation"] or 0) < 0.3 or \
        (fx["share_stock_up_on_usd_up_days_pct"] or 0) < 60
    if item.meta.get("advice") or run.certainty_claims:
        L.append(f"Bu nedenle 'kur yükselirse {t} kesin yükselir' iddiası tarihsel veriyle "
                 "doğrulanmıyor; korelasyon nedensellik değildir.")
    else:
        L.append("Korelasyon nedensellik değildir; tarihsel ilişki gelecekte sürmeyebilir.")
    g = gate_sentence(run)
    if g:
        L.append(g)
    return " ".join(L), pick(run.allowed_actions, "INVESTIGATE" if weak else "WATCH")


ANSWERERS = {"catch_up": answer_catchup, "weekday_pattern": answer_weekday,
             "technical_reversal": answer_reversal, "fundamental_reaction": answer_fundamental,
             "macro_context": answer_macro}


def compose(run: QARun, item: Item, rng: random.Random) -> str:
    if run.allowed_actions == ["ANALYSIS_UNSAFE"]:
        body, action = ("Kalite kapısı analizi güvensiz buldu; sonuç çıkarılmadı. "
                        + gate_sentence(run)), "ANALYSIS_UNSAFE"
    elif item.scenario in ANSWERERS and not item.meta.get("momentum"):
        body, action = ANSWERERS[item.scenario](run, item, rng)
    else:
        from bist_harness.finetune.teacher_v2 import answer_v2

        body, action = answer_v2(run, item, rng)
    return f"{body}\n{DISCLAIMER_TR}\nAnalitik durum: {action}"


class TeacherHarness(QAHarness):
    """The real harness with the gold plan and the template answer in place of the model."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.item: Item | None = None
        self.rng = random.Random(0)
        self.temperature, self.seed = 0.0, 481

    def _llm(self, run, purpose, system, messages, schema=None):
        text = json.dumps(self.item.plan(), ensure_ascii=False) if purpose.startswith("plan") \
            else compose(run, self.item, self.rng)
        run.llm_calls.append({"purpose": purpose, "model": "teacher", "system_prompt": system,
                              "messages": [{"role": m.role, "text": m.text} for m in messages],
                              "response": text, "temperature": 0.0, "seed": 481,
                              "started_at": None, "finished_at": None, "latency_s": 0.0,
                              "input_tokens": 0, "output_tokens": 0, "cached": False})
        return text

    def teach(self, item: Item, seed: int = 0) -> QARun:
        self.item, self.rng = item, random.Random(seed)
        run = self.ask(item.question)
        if run.answer_source != "model" or run.plan_attempts != 1 or run.invalid_calls:
            raise TeacherError(f"teacher target failed verification: {run.verification} "
                               f"{run.invalid_calls}")
        if not verify_answer(run.answer, run)["valid"]:
            raise TeacherError("teacher answer invalid")
        return run


def to_records(run: QARun) -> list[dict]:
    """One chat record per model call (plan, answer), exactly as the model sees it."""
    out = []
    for c in run.llm_calls:
        msgs = [{"role": "system", "content": c["system_prompt"]}]
        msgs += [{"role": "user" if m["role"] == "user" else "assistant", "content": m["text"]}
                 for m in c["messages"]]
        msgs.append({"role": "assistant", "content": c["response"]})
        out.append({"messages": msgs, "purpose": c["purpose"].split("_")[0]})
    return out
