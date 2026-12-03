"""Teacher answers for the qa-v2 question types.

Deterministic Turkish templates over the compact tool outputs (exactly what the model sees).
Each answer takes the parts of the question in order, lists dated events, splits periods,
writes directions in Turkish, states limits (few events, incomplete windows, single-trade
dependence) and never adds a number that is not in the evidence: it must pass the verifier.
"""

from __future__ import annotations

from bist_harness.finetune.questions import Item
from bist_harness.finetune.teacher import TeacherError, ev_of, gate_sentence, num, pct, pick, pv
from bist_harness.qa.harness import QARun

DIR_TR = {"up": "yukarı", "down": "aşağı"}
RULE_TR = {
    "low_below_bb_lower": "alt Bollinger bandına dokunuş", "close_below_bb_lower":
    "alt bandın altında kapanış", "close_above_bb_upper": "üst bandın üzerinde kapanış",
    "high_above_bb_upper": "üst banda dokunuş", "close_cross_above_bb_mid":
    "orta bandın yukarı kesilmesi", "close_below_bb_mid": "orta bandın altında kapanış",
    "sma_50_cross_above_sma_200": "50 günlük ortalamanın 200 günlüğü yukarı kesmesi",
    "sma_50_cross_below_sma_200": "50 günlük ortalamanın 200 günlüğü aşağı kesmesi",
    "close_cross_above_sma_200": "fiyatın 200 günlük ortalamanın üzerine çıkması",
    "macd_cross_above_macd_signal": "MACD'nin sinyal çizgisini yukarı kesmesi",
    "macd_cross_below_macd_signal": "MACD'nin sinyal çizgisini aşağı kesmesi",
    "supertrend_flip_up": "Supertrend'in yukarı dönmesi",
}


def rule_tr(r: str) -> str:
    if r in RULE_TR:
        return RULE_TR[r]
    parts = r.split("_")
    if parts[0] == "rsi":
        op = "_".join(parts[1:-1])
        word = {"above": "üzerinde", "below": "altında", "ge": "eşit veya üzerinde",
                "le": "eşit veya altında", "cross_above": "yukarı kesiyor",
                "cross_below": "aşağı kesiyor"}[op]
        return f"RSI(14) {parts[-1]} {word}"
    if parts[0] == "volume":
        return f"hacim 20 günlük ortalamanın {parts[-1]} katı üzerinde"
    return r


def rules_txt(rules) -> str:
    return " ve ".join(rule_tr(r) for r in rules)


def _hz_keys(summary: dict) -> list[str]:
    return [k for k in summary if k.endswith("d") and k[:-1].isdigit()]


def _state(run: QARun, few: bool) -> str:
    return pick(run.allowed_actions, "INVESTIGATE" if few else "WATCH")


# ------------------------------------------------------------------------- period statistics
def answer_stats(run: QARun, item: Item, rng) -> tuple[str, str]:
    e, o = ev_of(run, "get_stock_history", lambda x: x.get("mode") == "period_stats")
    if o is None:
        raise TeacherError("period stats missing")
    i = f"[{e.id}]"
    t, kind = o["ticker"], item.meta["kind"]
    b = o.get("benchmark") or {}
    L = []
    if kind == "rank":
        rows = o["ranking"]
        L.append(f"{i} {o['start_date']} – {o['end_date']} toplam getiri sıralaması: " + "; ".join(
            f"{r['rank']}. {r['ticker']} {pct(pv(r, 'total_return'))} (maksimum düşüş "
            f"{pct(pv(r, 'max_drawdown'))})" for r in rows) + ".")
        if b:
            L.append(f"Aynı dönemde XU100 {pct(pv(b, 'total_return'))} getiri sağladı.")
        worst = min(rows, key=lambda r: pv(r, "max_drawdown") or 0)
        L.append(f"En derin düşüşü {worst['ticker']} yaşadı ({pct(pv(worst, 'max_drawdown'))}).")
        return " ".join(L), _state(run, False)
    L.append(f"{i} {t} için {o['start_date']} – {o['end_date']} döneminde ({o['sessions']} seans) "
             f"toplam getiri {pct(pv(o, 'total_return'))}, maksimum düşüş "
             f"{pct(pv(o, 'max_drawdown'))} ({o['drawdown_peak_date']} zirvesinden "
             f"{o['drawdown_trough_date']} dibine).")
    if kind in ("single",):
        L.append(f"En yüksek kapanış {o['high_date']} ({num(o['high_close'])}), en düşük kapanış "
                 f"{o['low_date']} ({num(o['low_close'])}).")
    rl = o["rally_from_low"]
    if kind in ("rally", "move"):
        if rl["duration_sessions"]:
            L.append(f"Dönemin dibi {rl['low_date']}; buradan {rl['peak_date']} zirvesine "
                     f"yükseliş {pct(pv(rl, 'return'))}, süre {rl['duration_sessions']} işlem "
                     "günü.")
        else:
            L.append(f"Dönemin dibi son gün ({rl['low_date']}); dipten sonra yükseliş yok.")
        h = o["at_high"]
        L.append(f"Zirve gününde ({h['date']}) RSI {num(h['rsi'])}, Bollinger %B "
                 f"{num(h['bb_pct_b'])} (" + ("üst bandın üzerinde" if h["above_bb_upper"]
                                              else "bant içinde") + f"), hacim 20 günlük "
                 f"ortalamanın {num(h['volume_ratio'])} katı.")
        L.append(f"Dönemde en yüksek RSI {num(o['rsi_max'])} ({o['rsi_max_date']}).")
    if b:
        L.append(f"XU100 aynı dönemde {pct(pv(b, 'total_return'))}; {t} endeksten "
                 f"{pct(pv(b, 'excess_return'))} fark (anormal getiri) ayrıştı.")
    if kind == "move" and o.get("ranking"):
        peer = next(r for r in o["ranking"] if r["ticker"] != t)
        ex = pv(o, "excess_vs_peer_median")
        L.append(f"Sektör eşi {peer['ticker']} aynı dönemde {pct(pv(peer, 'total_return'))}; "
                 f"{t} eşe göre {pct(ex)} fark gösterdi.")
        same_way = (pv(peer, "total_return") or 0) * (pv(o, "total_return") or 0) > 0
        L.append("Eş hisse de aynı yönde hareket ettiği için hareketin önemli bir kısmı sektörel "
                 "görünüyor; eşten ayrışan kısım şirkete özgü olabilir." if same_way else
                 "Eş hisse aynı yönde hareket etmediği için hareket büyük ölçüde şirkete özgü "
                 "görünüyor.")
        L.append("Tek dönemlik karşılaştırma nedensellik göstermez.")
    if kind == "rally":
        es, so = ev_of(run, "detect_reversal_events", lambda x: x.get("mode") == "condition_scan")
        if so is not None:
            n = so["summary"]["n_events"]
            thr = so["rules"][0].split("_")[-1]
            if n:
                dates = ", ".join(ev["date"] for ev in so.get("event_list", [])
                                  if isinstance(ev, dict))
                L.append(f"[{es.id}] Bu dönemde RSI(14) {thr} üzerine {n} olayda çıktı: {dates}.")
            else:
                L.append(f"[{es.id}] Bu dönemde RSI(14) {thr} üzerine çıkmadı.")
    return " ".join(L), _state(run, False)


# ------------------------------------------------------------------------------ condition scan
def _event_line(ev: dict, hk: str) -> str:
    span = ev["date"] if ev["n_days"] == 1 else f"{ev['date']}–{ev['end_date']}"
    flags = []
    if ev.get("close_above_bb_upper"):
        flags.append("üst bandın üzerinde kapanış")
    if ev.get("close_below_bb_lower"):
        flags.append("alt bandın altında kapanış")
    f = ev.get(f"fwd_{hk}", {})
    out = (f"{span} (RSI {num(ev['rsi'])}, %B {num(ev['bb_pct_b'])}"
           + (", " + ", ".join(flags) if flags else "") + ")")
    if f.get("complete"):
        out += f": {hk[:-1]} gün sonra {pct(f.get('ret_pct'))}"
    else:
        out += f": {hk[:-1]} günlük pencere tamamlanmadı"
    return out


def _summary_line(hk: str, s: dict, direction: str) -> str:
    if not s.get("n_complete"):
        return f"{hk[:-1]} gün: tamamlanmış olay yok"
    word = "yükseliş" if direction == "up" else "düşüş"
    return (f"{hk[:-1]} gün: {s['n_complete']} olayın {s['n_success']} tanesinde {word}, "
            f"{s['n_failure']} tanesinde ters yön; başarı oranı {pct(pv(s, 'success_rate'))}, "
            f"ortalama {pct(pv(s, 'mean_return'))}, medyan {pct(pv(s, 'median_return'))}")


def answer_scan(run: QARun, item: Item, rng) -> tuple[str, str]:
    e, o = ev_of(run, "detect_reversal_events", lambda x: x.get("mode") == "condition_scan")
    if o is None:
        raise TeacherError("condition scan missing")
    i, d = f"[{e.id}]", o["direction"]
    sm = o["summary"]
    hks = _hz_keys(sm)
    last = hks[-1] if hks else None
    L = [f"{i} {o['ticker']} için {o['start']} – {o['end']} döneminde {rules_txt(o['rules'])} "
         f"koşulunu sağlayan {sm['n_events']} olay bulundu (ardışık günler tek olay sayıldı)."]
    if not sm["n_events"]:
        L.append("Bu koşul dönemde hiç gerçekleşmediği için sonraki getiri ölçülemez.")
        return " ".join(L), pick(run.allowed_actions, "INVESTIGATE")
    evs = [ev for ev in o.get("event_list", []) if isinstance(ev, dict)]
    if evs and last:
        L.append("Olaylar: " + "; ".join(_event_line(ev, last) for ev in evs) + ".")
        if len(evs) < sm["n_events"]:
            L.append(f"Listede ilk {len(evs)} olay gösterildi.")
    L.append("; ".join(_summary_line(h, sm[h], d) for h in hks) + ".")
    for seg in o.get("segments", []):
        if not seg["n_events"]:
            L.append(f"{seg['name']} ({seg['start']} – {seg['end']}): olay yok.")
            continue
        s = seg.get(last, {})
        if s.get("n_complete"):
            ok = (pv(s, "mean_return") or 0) > 0 if d == "up" else (pv(s, "mean_return") or 0) < 0
            verdict = "başarılı" if ok and s["n_success"] >= s["n_failure"] else "başarısız"
            L.append(f"{seg['name']} ({seg['start']} – {seg['end']}): {seg['n_events']} olay; "
                     + _summary_line(last, s, d) + f"; bu dönemde sinyal {verdict}.")
        else:
            L.append(f"{seg['name']}: {seg['n_events']} olay, pencere tamamlanmadı.")
    inc = sm.get(last, {}).get("n_incomplete", 0) if last else 0
    if inc:
        L.append(f"{inc} olayın ileri getiri penceresi analiz tarihinde tamamlanmadı.")
    few = sm["n_events"] < 10
    if few:
        L.append("Olay sayısı az; oranlar güvenilir değil ve tek tek olaylara bağlı.")
    return " ".join(L), _state(run, few)


# ------------------------------------------------------------------------------ rule backtest
def answer_rule(run: QARun, item: Item, rng) -> tuple[str, str]:
    e, o = ev_of(run, "run_backtest", lambda x: x.get("strategy") == "rule")
    if o is None:
        raise TeacherError("rule backtest missing")
    i = f"[{e.id}]"
    exit_txt = (f"{o['hold_days']} işlem günü sonra çıkış" if o.get("hold_days")
                else "çıkış: " + rules_txt(o["exit_rules"]))
    if o.get("hold_days") and o.get("exit_rules"):
        exit_txt += " veya " + rules_txt(o["exit_rules"])
    L = [f"{i} {o['ticker']} kuralı: giriş {rules_txt(o['entry_rules'])}; {exit_txt}. Sinyal "
         f"kapanışta, işlem ertesi açılışta; her yönde {pct(pv(o, 'cost_per_side'))} maliyet."]
    res = {}
    for p in o["periods"]:
        res[p["name"]] = p
        p = {**p, "name": p["name"][:1].upper() + p["name"][1:]}
        if not p["n_trades"]:
            L.append(f"{p['name']} ({p['start']} – {p['end']}): hiç işlem yok; al-tut "
                     f"{pct(pv(p, 'buy_and_hold_return'))}.")
            continue
        sh = p.get("sharpe_daily_annualized")
        L.append(f"{p['name']} ({p['start']} – {p['end']}): {p['n_trades']} işlem, kazanma oranı "
                 f"{pct(pv(p, 'win_rate'))}, maliyet sonrası toplam getiri "
                 f"{pct(pv(p, 'total_return_net'))}, Sharpe {num(sh)}, maksimum düşüş "
                 f"{pct(pv(p, 'max_drawdown'))}; al-tut {pct(pv(p, 'buy_and_hold_return'))} "
                 f"(al-tut maksimum düşüşü {pct(pv(p, 'buy_and_hold_max_drawdown'))}).")
        bt = p.get("best_trade")
        share = pv(p, "best_trade_share_of_log_return")
        if bt and share is not None:
            L.append(f"En iyi işlem {bt['entry_date']} – {bt['exit_date']} "
                     f"({pct(pv(bt, 'net_return'))}); toplam log getirideki payı {pct(share)}, "
                     f"bu işlem olmadan toplam getiri "
                     f"{pct(pv(p, 'total_return_without_best_trade'))}.")
    periods = list(res.values())
    oos = periods[-1]
    ins = periods[0]
    reasons = []
    if oos["n_trades"] < 10 or ins["n_trades"] < 10:
        reasons.append("işlem sayısı az")
    if (pv(oos, "total_return_net") or 0) <= 0:
        reasons.append("örneklem dışında getiri pozitif değil")
    elif (pv(oos, "total_return_net") or 0) < (pv(oos, "buy_and_hold_return") or 0):
        reasons.append("örneklem dışında al-tutun gerisinde")
    share = pv(oos, "best_trade_share_of_log_return")
    if share is not None and share > 50:
        reasons.append("örneklem dışı getirinin çoğu tek işlemden geliyor")
    if reasons:
        L.append("Kural doğrulanmış sayılamaz: " + ", ".join(reasons) + ".")
    else:
        L.append("Kural iki dönemde de pozitif ve al-tutun üzerinde; yine de tek hisse ve tek "
                 "dönem testidir, çoklu test riski vardır.")
    return " ".join(L), pick(run.allowed_actions, "INVESTIGATE" if reasons else "WATCH")


# ------------------------------------------------------------------------------ squeeze
def answer_squeeze(run: QARun, item: Item, rng) -> tuple[str, str]:
    e, o = ev_of(run, "detect_reversal_events", lambda x: x.get("mode") == "bb_squeeze")
    if o is None:
        raise TeacherError("squeeze missing")
    i = f"[{e.id}]"
    sq = [s for s in o["squeezes"] if isinstance(s, dict)]
    L = [f"{i} {o['ticker']} için {o['start']} – {o['end']} döneminde bant genişliği (üst − alt) "
         f"/ orta, dönemin {num(o['percentile'])}. yüzdelik eşiğinin ({num(o['bandwidth_threshold'])}) "
         f"altına {len(sq)} kez indi (daralma)."]
    hk = None
    for k, s in enumerate(sq, 1):
        br = s.get("breakout")
        span = s["start"] if s["sessions"] == 1 else f"{s['start']}–{s['end']}"
        if not br:
            L.append(f"{k}) {span}: sonrasında bant dışına kapanışla kırılım olmadı.")
            continue
        hk = hk or next((key[4:] for key in br if key.startswith("fwd_")), None)
        keys = [key for key in br if key.startswith("fwd_")]
        last = keys[-1] if keys else None
        txt = (f"{k}) {span}: kırılım {br['date']} {DIR_TR[br['direction']]} yönde"
               + (", sahte kırılım (kısa sürede orta bandın öbür yanına döndü)"
                  if br["false_breakout"] else ""))
        if last and br[last].get("complete"):
            ft = br.get(f"follow_through_ret_{last[4:]}_pct")
            txt += (f"; {last[4:-1]} gün sonra fiyat {pct(br[last].get('ret_pct'))}, kırılım "
                    f"yönünde {pct(ft)}"
                    + (" (kırılım tuttu)" if (ft or 0) > 0 else " (kırılım tutmadı)"))
        elif last:
            txt += f"; {last[4:-1]} günlük pencere tamamlanmadı"
        L.append(txt + ".")
    first = next((s["breakout"] for s in sq if s.get("breakout")), None)
    if first:
        L.append(f"İlk kırılım ({first['date']}) "
                 + ("sahte kırılımdı." if first["false_breakout"] else "sahte kırılım değildi."))
    L.append("Daralma sonrası kırılım yönü önceden bilinemez; az sayıda olay genelleme için "
             "yetersizdir.")
    return " ".join(L), _state(run, len(sq) < 10)


# ------------------------------------------------------------------------------ divergence
def answer_divergence(run: QARun, item: Item, rng) -> tuple[str, str]:
    e, o = ev_of(run, "detect_reversal_events",
                 lambda x: str(x.get("mode", "")).startswith("rsi_"))
    if o is None:
        raise TeacherError("divergence missing")
    i, bear = f"[{e.id}]", o["kind"] == "bearish"
    pivot = next(c["arguments"].get("pivot") for c in run.tool_calls
                 if c["name"] == "detect_reversal_events" and c["arguments"].get("pivot"))
    word, pk = ("tepe", "daha yüksek veya eşit tepe, RSI daha düşük tepe") if bear else \
        ("dip", "daha düşük veya eşit dip, RSI daha yüksek dip")
    L = [f"{i} Tanım: kapanış, önceki ve sonraki {pivot} işlem gününün en "
         f"{'yükseği' if bear else 'düşüğü'} ise pivot {word}; ardışık iki pivot {word}de fiyat "
         f"{pk} yaptıysa uyumsuzluk adayı. Pivot {pivot} gün sonra kesinleştiği için getiri "
         "onay gününden ölçülür.",
         f"{o['ticker']} için {o['start']} – {o['end']} döneminde {o['n_candidates']} "
         f"{'negatif' if bear else 'pozitif'} uyumsuzluk adayı bulundu."]
    for c in [c for c in o["candidates"] if isinstance(c, dict)]:
        keys = [k for k in c if k.startswith("fwd_")]
        last = keys[-1] if keys else None
        txt = (f"{c['pivot1_date']} (kapanış {num(c['pivot1_close'])}, RSI {num(c['pivot1_rsi'])})"
               f" → {c['pivot2_date']} (kapanış {num(c['pivot2_close'])}, RSI "
               f"{num(c['pivot2_rsi'])}), onay {c['confirm_date']}")
        if last and c[last].get("complete"):
            txt += f": {last[4:-1]} gün sonra {pct(c[last].get('ret_pct'))}"
        L.append(txt + ".")
    y, m = item.meta["month"]
    tag = f"{y:04d}-{m:02d}"
    pivots = [p for p in o.get("pivots", []) if isinstance(p, dict)]
    in_cand = [c for c in o["candidates"] if isinstance(c, dict)
               and c["pivot2_date"].startswith(tag)]
    in_piv = [k for k, p in enumerate(pivots) if p["date"].startswith(tag)]
    if in_cand:
        L.append(f"Sorulan ayda ({tag}) {in_cand[0]['pivot2_date']} pivotu bir uyumsuzluk "
                 "adayıdır.")
    elif in_piv:
        k = in_piv[-1]
        p = pivots[k]
        if k > 0:
            q = pivots[k - 1]
            L.append(f"Sorulan aydaki pivot {word} {p['date']} (kapanış {num(p['close'])}, RSI "
                     f"{num(p['rsi'])}); bir önceki pivot {q['date']} (kapanış {num(q['close'])}"
                     f", RSI {num(q['rsi'])}). Koşul sağlanmadığı için uyumsuzluk değil.")
        else:
            L.append(f"Sorulan aydaki pivot {word} {p['date']} dönemin ilk pivotu; "
                     "karşılaştırılacak önceki pivot olmadığı için uyumsuzluk denetlenemez.")
    else:
        L.append(f"Sorulan ayda ({tag}) pivot {word} yok; o ay için uyumsuzluk kanıtı yok.")
    L.append("Uyumsuzluk yönü garanti etmez; aday sayısı az olduğundan oranlar güvenilir değil.")
    return " ".join(L), _state(run, True)


# ------------------------------------------------------------------- earnings with momentum
def answer_earnings(run: QARun, item: Item, rng) -> tuple[str, str]:
    e, o = ev_of(run, "calculate_fundamental_change")
    fp = item.meta["quarter"]
    rep = next((r for r in (o or {}).get("reports", []) if r["fiscal_period"] == fp), None)
    if rep is None:
        ref = f" [{e.id}]" if e else ""
        return (f"{item.meta['ticker']} için {fp} bilançosu veri setinde yok{ref}; tepki ve "
                "momentum ayrıştırması için kanıt yok.", pick(run.allowed_actions, "INVESTIGATE"))
    i = f"[{e.id}]"
    r = rep.get("reaction", {})
    L = [f"{i} {item.meta['ticker']} {fp} bilançosu {rep['kap_disclosure_ts']} tarihinde KAP'ta "
         f"açıklandı; gün 0 = {rep['available_from']}."]
    parts = []
    for h in ("1", "5", "20"):
        x = r.get(h, {})
        if x.get("complete"):
            parts.append(f"{h} gün: getiri {pct(x.get('ret_pct'))}, XU100'e göre anormal "
                         f"{pct(x.get('car_xu100_pct'))}")
        else:
            parts.append(f"{h} gün: pencere tamamlanmadı")
    L.append("; ".join(parts) + ".")
    pre = rep.get("pre_disclosure")
    if pre:
        L.append(f"Açıklama öncesi 20 işlem gününde getiri {pct(pre.get('ret_20d_pct'))}, "
                 f"XU100'e göre {pct(pre.get('car_xu100_20d_pct'))}; açıklamadan bir gün önce "
                 f"({pre['day_minus_1']}) RSI {num(pre['rsi_day_minus_1'])}, önceki 20 günde en "
                 f"yüksek RSI {num(pre['rsi_max_20d'])}.")
        sp = pre.get("split", {}).get("20") or pre.get("split", {}).get("5")
        if sp:
            h = "20" if "20" in pre.get("split", {}) else "5"
            L.append(f"Basit ayrıştırma ({h} gün): açıklama öncesindeki eğilim sürseydi beklenen "
                     f"anormal getiri {pct(sp.get('pre_drift_car_pct'))}, kalan "
                     f"{pct(sp.get('car_minus_drift_pct'))} bilanço dönemine kalan kısım. Bu "
                     "yöntem nedensellik kanıtı değildir.")
    else:
        L.append("Açıklama öncesi momentum verisi yok; ayrıştırma yapılamadı.")
    return " ".join(L), pick(run.allowed_actions, "WATCH")


ANSWERERS_V2 = {"period_stats": answer_stats, "condition_scan": answer_scan,
                "rule_backtest": answer_rule, "squeeze": answer_squeeze,
                "divergence": answer_divergence}


def answer_v2(run: QARun, item: Item, rng) -> tuple[str, str]:
    if item.meta.get("momentum"):
        body, action = answer_earnings(run, item, rng)
    else:
        body, action = ANSWERERS_V2[item.scenario](run, item, rng)
    g = gate_sentence(run)
    return (body + (" " + g if g else "")), action
