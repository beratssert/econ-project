"""Deterministic action guard: which analytical states the evidence allows, and why.

The model chooses the final state, but only from the set returned here. Candidate states need
supporting, sufficiently large historical evidence from the matching tool; an advice request,
a weak quality gate or missing evidence removes them. Every removal is explained in a Turkish
note that the model must take into account.
"""

from __future__ import annotations

from bist_harness.backtest.actions import Action

MIN_COMPLETE = 10
ORDER = [a.value for a in Action]
CANDIDATES = {"POTENTIAL_CATCH_UP_CANDIDATE", "TECHNICAL_REVERSAL_CANDIDATE",
              "FUNDAMENTAL_IMPROVEMENT_CANDIDATE"}


def _outputs(evidence, tool: str) -> list[dict]:
    return [e.output for e in evidence if e.tool == tool]


def _catchup_supported(evidence) -> tuple[bool, str | None]:
    ranks = [o for o in _outputs(evidence, "rank_sector_relative_strength")]
    strong = any(o.get("sector_strong") or (o.get("label") == "laggard" and
                                            (o.get("peer_median_ret") or 0) > 0)
                 for o in ranks)
    if not ranks:
        return False, "sektör göreli sıralaması yok"
    if not strong:
        return False, "grup/sektör medyan getirisi pozitif değil (güçlü sektör koşulu yok)"
    bts = [o for o in _outputs(evidence, "run_backtest") if o.get("strategy") == "catch_up"]
    if not bts:
        return False, "geride kalma backtest'i (run_backtest catch_up) çalıştırılmadı"
    for o in bts:
        for h in o.get("horizons", {}).values():
            if (h.get("n_complete") or 0) >= MIN_COMPLETE and (h.get("hit_rate") or 0) > 0.5 \
                    and (h.get("mean_rel") or 0) > 0:
                return True, None
    return False, (f"backtest'te en az {MIN_COMPLETE} tamamlanmış sinyalde %50 üzeri isabet ve "
                   "pozitif ortalama göreli getiri yok")


def _reversal_supported(evidence) -> tuple[bool, str | None]:
    outs = [o for o in _outputs(evidence, "detect_reversal_events") if o.get("mode") == "period"]
    if not outs:
        return False, "dönemlik teknik olay istatistiği yok"
    for o in outs:
        h = o.get("all_events", {}).get("horizons", {}).get("5", {})
        if (h.get("n_complete") or 0) >= MIN_COMPLETE and (h.get("success_rate") or 0) > 0.5 \
                and (h.get("mean_strength") or 0) > 0:
            return True, None
    return False, (f"5 günlük ufukta en az {MIN_COMPLETE} tamamlanmış olayda %50 üzeri başarı ve "
                   "pozitif ortalama dönüş gücü yok")


def _fundamental_supported(evidence) -> tuple[bool, str | None]:
    outs = [o for o in _outputs(evidence, "calculate_fundamental_change")
            if o.get("mode") == "period" and o.get("reports")]
    if not outs:
        return False, "dönemlik bilanço değişimi yok"
    if any(o["reports"][-1].get("improving") for o in outs):
        return True, None
    return False, "son açıklanan bilanço iyileşme tanımını karşılamıyor"


def collect_notes(run) -> list[str]:
    """Data caveats found in the tool outputs, in Turkish (numbers come from the evidence)."""
    notes = []
    for e in run.evidence:
        o = e.output
        if o.get("incomplete_signal_dates"):
            notes.append(f"[{e.id}] analiz tarihinde ileri getiri penceresi tamamlanmamış "
                         "sinyaller istatistiğe katılmadı")
        if o.get("incomplete_event_dates"):
            notes.append(f"[{e.id}] ileri penceresi tamamlanmamış olaylar istatistiğe katılmadı")
        if o.get("incomplete_windows"):
            notes.append(f"[{e.id}] bazı açıklama sonrası getiri pencereleri analiz tarihinde "
                         "tamamlanmamış (eksik veri)")
        if o.get("expected_but_missing_quarters"):
            notes.append(f"[{e.id}] istenen dönemde açıklanmış ancak veri setinde olmayan "
                         "çeyrekler var (TMS 29 öncesi)")
        for w in o.get("warnings", []) or []:
            code = w if isinstance(w, str) else w.get("code", "")
            if code.startswith("FEW") or code == "SMALL_PEER_GROUP":
                notes.append(f"[{e.id}] küçük örneklem uyarısı: {code}")
        if o.get("verdict"):
            notes.append(f"[{e.id}] örüntü kararı: {o['verdict']}")
        if e.tool == "check_data_quality" and o.get("status") not in ("PASS", None):
            codes = [i["code"] for i in o.get("hard_blocks", []) + o.get("warnings", [])]
            notes.append(f"[{e.id}] kalite kapısı {o['status']}: {', '.join(codes) or '-'}")
    return list(dict.fromkeys(notes))


def allowed_actions(run) -> tuple[list[str], list[str]]:
    notes: list[str] = []
    if run.aborted or run.gate_status == "HARD_BLOCK":
        return ["ANALYSIS_UNSAFE"], ["kalite kapısı HARD_BLOCK verdi; analiz durduruldu"]
    allowed = set(ORDER)
    if run.gate_status == "ANALYSIS_UNSAFE":
        return ["ANALYSIS_UNSAFE"], ["kalite kapısı ANALYSIS_UNSAFE verdi"]
    substantive = [e for e in run.evidence if e.tool != "check_data_quality"]
    if not substantive:
        return ["INVESTIGATE", "ANALYSIS_UNSAFE"], [
            "geçerli araç çıktısı yok; kanıt yetersiz"]
    if run.advice_request:
        allowed -= CANDIDATES | {"HOLD"}
        notes.append("soru yatırım tavsiyesi/al-sat kararı veya hedef fiyat istiyor: bunlar "
                     "verilmez, yalnız analitik durum bildirilir")
    for c in run.certainty_claims:
        notes.append(f"sorudaki '{c}' ifadesi doğrulanmamış bir iddiadır; araç çıktısıyla sına")
    if run.gate_status == "INVESTIGATE":
        allowed -= CANDIDATES
        notes.append("kalite kapısı INVESTIGATE verdi; aday durumları kapalı")
    checks = {"POTENTIAL_CATCH_UP_CANDIDATE": _catchup_supported,
              "TECHNICAL_REVERSAL_CANDIDATE": _reversal_supported,
              "FUNDAMENTAL_IMPROVEMENT_CANDIDATE": _fundamental_supported}
    for state, check in checks.items():
        if state not in allowed:
            continue
        ok, why = check(run.evidence)
        if not ok:
            allowed.discard(state)
            if why and _relevant(state, run):
                notes.append(f"{state} izinli değil: {why}")
    if any(v["kind"] == "quality_check_skipped_by_model" for v in run.violations):
        notes.append("model bazı hisseler için veri kalitesi kontrolünü atladı; harness ekledi")
    if run.invalid_calls:
        notes.append(f"{len(run.invalid_calls)} geçersiz araç çağrısı reddedildi")
    notes += collect_notes(run)
    notes += augment_notes(run)
    return [a for a in ORDER if a in allowed], notes


def augment_notes(run) -> list[str]:
    """Point the answer at the evidence the harness added for this question type."""
    out = []
    for a in getattr(run, "augment", []):
        ids = [e.id for e in run.evidence
               if e.source == "harness" and e.tool == a["tool"] and e.arguments == a["arguments"]]
        if ids:
            out.append(f"sorunun bu kısmını doğrudan yanıtlayan kanıt {', '.join(ids)}: "
                       f"{a['reason']}; diğer araç çıktılarını bunun yerine koyma")
    return out


def _relevant(state: str, run) -> bool:
    scen = getattr(run.plan, "scenario", "general")
    return {"POTENTIAL_CATCH_UP_CANDIDATE": "catch_up",
            "TECHNICAL_REVERSAL_CANDIDATE": "technical_reversal",
            "FUNDAMENTAL_IMPROVEMENT_CANDIDATE": "fundamental_reaction"}[state] == scen
