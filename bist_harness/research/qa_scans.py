"""Question-answering scans over one ticker's daily prices and indicators.

Pure functions (no I/O) behind the tool modes that the instructor-style questions need:

- `period_stats`: total return, maximum drawdown with its peak and trough, the window's low and
  the rally from it, indicator values at the high, and the excess return over a benchmark.
- `condition_scan`: days on which a set of rules all hold (RSI thresholds, Bollinger position,
  volume ratio), merged into events, with forward returns per horizon and per segment.
- `rule_backtest`: a long-only rule (entry rules, exit rules or a fixed holding period, entry and
  exit at the next open, per-side costs) evaluated per period (in-sample / out-of-sample) and
  compared with buy-and-hold.
- `squeeze_study`: the narrowest Bollinger bandwidth periods and the breakout after each.
- `rsi_divergence_scan`: pivot-based bearish (or bullish) RSI divergence candidates.

All definitions are explicit in the outputs so an answer can state them. Indicators come from
the project's indicator table (RSI(14) Wilder, Bollinger 20/2, bandwidth = (upper - lower) / mid).
Forward windows that end after the last available session are reported as incomplete.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

LINES = ("bb_upper", "bb_lower", "bb_mid", "sma_20", "sma_50", "sma_200", "ema_50", "kama",
         "macd_signal")
RULE_RE = re.compile(
    r"^(?P<ind>rsi|volume_ratio|pct_b|macd)_(?P<op>above|below|ge|le|cross_above|cross_below)_"
    r"(?P<val>-?\d+(?:\.\d+)?)$"
    r"|^(?P<price>close|low|high|macd|sma_20|sma_50|ema_50)_"
    r"(?P<pop>above|below|cross_above|cross_below)_(?P<band>" + "|".join(LINES) + r")$"
    r"|^(?P<st>supertrend)_(?P<stv>up|down|flip_up|flip_down)$")
RULE_HELP = ("rules: rsi_{above|below|ge|le|cross_above|cross_below}_<x>, "
             "volume_ratio_{above|below|ge|le}_<x>, pct_b_{above|below}_<x>, macd_{..}_<x>, "
             "{close|low|high|macd|sma_20|sma_50|ema_50}_{above|below|cross_above|cross_below}_"
             "{bb_upper|bb_lower|bb_mid|sma_20|sma_50|sma_200|ema_50|kama|macd_signal}, "
             "supertrend_{up|down|flip_up|flip_down}; e.g. rsi_below_30, low_below_bb_lower "
             "(touch), close_cross_above_bb_mid, sma_50_cross_above_sma_200 (golden cross), "
             "macd_cross_above_macd_signal")
MAX_LIST = 40


def frame(prices: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    """Prices joined with the indicators the scans use; volume_ratio = volume / 20d mean.

    The indicators are computed on the adjusted close, so open/high/low/close are put on the
    same adjusted basis (factor adj_close / close) before they are compared with the bands;
    `raw_close` keeps the traded price level for reporting."""
    df = prices[["open", "high", "low", "close", "adj_close", "volume"]].copy()
    factor = df["adj_close"] / df["close"]
    df["raw_close"] = df["close"]
    for c in ("open", "high", "low", "close"):
        df[c] = df[c] * factor
    for c in ("rsi", "bb_mid", "bb_upper", "bb_lower", "bb_bandwidth", "bb_pct_b", "sma_20",
              "sma_50", "sma_200", "ema_50", "kama", "macd", "macd_signal", "st_state"):
        if c in ind:
            df[c] = ind[c].reindex(df.index)
    df["volume_ratio"] = df["volume"] / df["volume"].rolling(20, min_periods=20).mean()
    return df


def _iso(ts) -> str | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).date().isoformat()


def _f(x, nd: int = 6):
    return None if x is None or pd.isna(x) else round(float(x), nd)


def _window(df: pd.DataFrame, start, end) -> pd.DataFrame:
    w = df.loc[pd.Timestamp(start):pd.Timestamp(end)]
    if len(w) < 2:
        raise ValueError("fewer than two sessions in the window")
    return w


# ---------------------------------------------------------------------------- period statistics
def period_stats(df: pd.DataFrame, start, end, benchmark: pd.Series | None = None,
                 benchmark_name: str = "XU100") -> dict:
    """Total return, drawdown, high/low and the rally from the low inside [start, end]."""
    w = _window(df, start, end)
    adj = w["adj_close"]
    total = adj.iloc[-1] / adj.iloc[0] - 1
    running_max = adj.cummax()
    dd = adj / running_max - 1
    trough = dd.idxmin()
    peak = adj.loc[:trough].idxmax()
    hi, lo = adj.idxmax(), adj.idxmin()
    after_lo = adj.loc[lo:]
    rally_top = after_lo.idxmax()
    sess = w.index
    row_hi = w.loc[hi]
    out = {
        "start_date": _iso(sess[0]), "end_date": _iso(sess[-1]), "sessions": len(w),
        "start_close": _f(w["raw_close"].iloc[0], 4),
        "end_close": _f(w["raw_close"].iloc[-1], 4),
        "total_return": _f(total),
        "max_drawdown": _f(dd.min()), "drawdown_peak_date": _iso(peak),
        "drawdown_trough_date": _iso(trough),
        "high_date": _iso(hi), "high_close": _f(w["raw_close"].loc[hi], 4),
        "low_date": _iso(lo), "low_close": _f(w["raw_close"].loc[lo], 4),
        "rally_from_low": {"low_date": _iso(lo), "peak_date": _iso(rally_top),
                           "return": _f(adj.loc[rally_top] / adj.loc[lo] - 1),
                           "duration_sessions": int(sess.get_loc(rally_top) - sess.get_loc(lo))},
        "at_high": {"date": _iso(hi), "rsi": _f(row_hi["rsi"], 2),
                    "bb_pct_b": _f(row_hi["bb_pct_b"], 4),
                    "above_bb_upper": bool(row_hi["close"] > row_hi["bb_upper"]),
                    "volume_ratio": _f(row_hi["volume_ratio"], 3)},
        "rsi_max": _f(w["rsi"].max(), 2), "rsi_max_date": _iso(w["rsi"].idxmax()),
        "rsi_min": _f(w["rsi"].min(), 2), "rsi_min_date": _iso(w["rsi"].idxmin()),
        "volume_ratio_max": _f(w["volume_ratio"].max(), 3),
        "volume_ratio_max_date": _iso(w["volume_ratio"].idxmax()),
        "definitions": {"total_return": "adjusted close, first to last session",
                        "max_drawdown": "largest fall from a running high (adjusted close)",
                        "volume_ratio": "volume / 20-session average volume"},
    }
    if benchmark is not None:
        b = benchmark.loc[sess[0]:sess[-1]].dropna()
        if len(b) > 1:
            b_ret = b.iloc[-1] / b.iloc[0] - 1
            out["benchmark"] = {"name": benchmark_name, "total_return": _f(b_ret),
                                "excess_return": _f(total - b_ret)}
    return out


# -------------------------------------------------------------------------------- rule parsing
def rule_mask(df: pd.DataFrame, rule: str) -> pd.Series:
    m = RULE_RE.match(rule)
    if not m:
        raise ValueError(f"unknown rule {rule!r}; {RULE_HELP}")
    if m.group("st"):
        if "st_state" not in df:
            raise ValueError("Supertrend state is not available")
        up = df["st_state"] == "bullish"
        prev = up.shift(1, fill_value=False)
        res = {"up": up, "down": ~up, "flip_up": up & ~prev,
               "flip_down": ~up & prev}[m.group("stv")]
        return res.fillna(False).astype(bool)
    if m.group("ind"):
        col = {"rsi": "rsi", "volume_ratio": "volume_ratio", "pct_b": "bb_pct_b",
               "macd": "macd"}[m.group("ind")]
        s, op, v = df[col], m.group("op"), float(m.group("val"))
        prev = s.shift(1)
        res = {"above": s > v, "below": s < v, "ge": s >= v, "le": s <= v,
               "cross_above": (s > v) & (prev <= v), "cross_below": (s < v) & (prev >= v)}[op]
    else:
        s, b, op = df[m.group("price")], df[m.group("band")], m.group("pop")
        ps, pb = s.shift(1), b.shift(1)
        res = {"above": s > b, "below": s < b, "cross_above": (s > b) & (ps <= pb),
               "cross_below": (s < b) & (ps >= pb)}[op]
    return res.fillna(False).astype(bool)


def rules_mask(df: pd.DataFrame, rules: list[str]) -> pd.Series:
    if not rules:
        raise ValueError(f"at least one rule is needed; {RULE_HELP}")
    mask = pd.Series(True, index=df.index)
    for r in rules:
        mask &= rule_mask(df, r)
    return mask


def _forward(df: pd.DataFrame, pos: int, h: int) -> dict:
    """Close-to-close return h sessions after position pos, with the path's best and worst."""
    if pos + h >= len(df):
        return {"ret": None, "max_up_ret": None, "max_down_ret": None, "complete": False}
    c0 = df["adj_close"].iloc[pos]
    path = df["adj_close"].iloc[pos + 1:pos + h + 1] / c0 - 1
    return {"ret": _f(path.iloc[-1]), "max_up_ret": _f(path.max()), "max_down_ret": _f(path.min()),
            "complete": True}


def _summary(events: list[dict], horizons: list[int], direction: str) -> dict:
    out = {"n_events": len(events)}
    for h in horizons:
        rets = [e[f"fwd_{h}d"]["ret"] for e in events if e[f"fwd_{h}d"]["complete"]]
        sign = 1 if direction == "up" else -1
        n_ok = sum(1 for r in rets if sign * r > 0)
        out[f"{h}d"] = {"n_complete": len(rets), "n_incomplete": len(events) - len(rets),
                        "n_success": n_ok, "n_failure": len(rets) - n_ok,
                        "success_rate": _f(n_ok / len(rets), 4) if rets else None,
                        "mean_return": _f(np.mean(rets)) if rets else None,
                        "median_return": _f(np.median(rets)) if rets else None}
    return out


# ----------------------------------------------------------------------------- condition scan
def condition_scan(df: pd.DataFrame, rules: list[str], start, end,
                   horizons: list[int] | tuple[int, ...] = (5, 10, 20),
                   segments: list[dict] | None = None, direction: str = "up",
                   merge_gap: int = 1) -> dict:
    """Days where all rules hold inside [start, end], merged into events (qualifying days at
    most `merge_gap` sessions apart belong to one event). Forward returns run from the close of
    the event's first day, using sessions after `end` when available."""
    horizons = sorted({int(h) for h in horizons})
    if any(h < 1 or h > 60 for h in horizons):
        raise ValueError("horizons must be between 1 and 60 sessions")
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    mask = rules_mask(df, rules)
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    hits = [i for i in np.flatnonzero(mask.to_numpy()) if lo <= df.index[i] <= hi]
    groups: list[list[int]] = []
    for i in hits:
        if groups and i - groups[-1][-1] <= merge_gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    events = []
    for g in groups:
        first, last = g[0], g[-1]
        row = df.iloc[first]
        ev = {"date": _iso(df.index[first]), "end_date": _iso(df.index[last]),
              "n_days": len(g), "close": _f(row["raw_close"], 4), "rsi": _f(row["rsi"], 2),
              "rsi_extreme": _f(df["rsi"].iloc[g].min() if direction == "up"
                                else df["rsi"].iloc[g].max(), 2),
              "bb_pct_b": _f(row["bb_pct_b"], 4), "volume_ratio": _f(row["volume_ratio"], 3),
              "close_above_bb_upper": bool(row["close"] > row["bb_upper"]),
              "close_below_bb_lower": bool(row["close"] < row["bb_lower"])}
        for h in horizons:
            ev[f"fwd_{h}d"] = _forward(df, first, h)
        events.append(ev)
    out = {"rules": list(rules), "start": _iso(lo), "end": _iso(hi), "horizons": horizons,
           "direction": direction, "qualifying_days": len(hits),
           "summary": _summary(events, horizons, direction),
           "event_list": events[:MAX_LIST], "events_truncated": len(events) > MAX_LIST,
           "definitions": {"event": f"consecutive qualifying days (gap <= {merge_gap}) are one "
                                    "event dated at its first day",
                           "forward_return": "adjusted close h sessions after the event day / "
                                             "event-day close - 1",
                           "success": f"forward return {'>' if direction == 'up' else '<'} 0",
                           "rules": RULE_HELP}}
    if segments:
        out["segments"] = []
        for s in segments:
            a, b = pd.Timestamp(s["start"]), pd.Timestamp(s["end"])
            sel = [e for e in events if a <= pd.Timestamp(e["date"]) <= b]
            out["segments"].append({"name": s.get("name") or f"{_iso(a)}..{_iso(b)}",
                                    "start": _iso(a), "end": _iso(b),
                                    **_summary(sel, horizons, direction)})
    if len(events) < 10:
        out["warning"] = "FEW_EVENTS: fewer than 10 events, rates are not reliable"
    return out


# ------------------------------------------------------------------------------ rule backtest
def rule_backtest(df: pd.DataFrame, entry_rules: list[str], periods: list[dict],
                  exit_rules: list[str] | None = None, hold_days: int | None = None,
                  cost_per_side: float = 0.0025) -> dict:
    """Long-only, one position at a time. Signal at the close of day t -> trade at the open of
    t+1. Exit: `hold_days` sessions after entry (at that day's open) and/or the first close at
    which all `exit_rules` hold (trade at the next open). Each period is run separately with
    the same rules (no re-fitting), so in-sample and out-of-sample are directly comparable."""
    if not exit_rules and not hold_days:
        raise ValueError("give exit_rules and/or hold_days")
    if hold_days is not None and not 1 <= int(hold_days) <= 120:
        raise ValueError("hold_days must be between 1 and 120")
    if not periods:
        raise ValueError("give at least one period {name, start, end}")
    entry = rules_mask(df, entry_rules).to_numpy()
    exit_sig = rules_mask(df, exit_rules).to_numpy() if exit_rules else np.zeros(len(df), bool)
    aopen, adj = df["open"].to_numpy(), df["adj_close"].to_numpy()  # adjusted (see frame)
    idx = df.index
    results = []
    for p in periods:
        a, b = pd.Timestamp(p["start"]), pd.Timestamp(p["end"])
        pos_in = np.flatnonzero((idx >= a) & (idx <= b))
        if len(pos_in) < 2:
            raise ValueError(f"period {p} has fewer than two sessions")
        p0, p1 = int(pos_in[0]), int(pos_in[-1])
        trades, i = [], p0
        daily = pd.Series(0.0, index=idx[p0:p1 + 1])
        while i < p1:
            if not entry[i]:
                i += 1
                continue
            e = i + 1  # enter at the next open
            x = None
            for j in range(e, p1 + 1):
                if hold_days and j - e >= int(hold_days):
                    x, how = j, "hold_days"
                    break
                if exit_rules and exit_sig[j] and j + 1 <= p1:
                    x, how = j + 1, "exit_rule"
                    break
            if x is None:
                x, how = p1, "period_end"
                px = adj[p1]
            else:
                px = aopen[x]
            gross = px / aopen[e] - 1
            net = (1 - cost_per_side) * (px / aopen[e]) * (1 - cost_per_side) - 1
            trades.append({"signal_date": _iso(idx[i]), "entry_date": _iso(idx[e]),
                           "exit_date": _iso(idx[x]), "exit": how,
                           "sessions": int(x - e), "gross_return": _f(gross),
                           "net_return": _f(net)})
            # daily mark-to-market for Sharpe / drawdown
            prev = aopen[e] * (1 - cost_per_side)
            for k in range(e, x + 1):
                px_k = (px * (1 - cost_per_side)) if k == x else adj[k]
                if idx[k] in daily.index:
                    daily[idx[k]] += px_k / prev - 1
                prev = px_k
            i = x if how != "period_end" else p1
        equity = (1 + daily).cumprod()
        net_rets = [t["net_return"] for t in trades]
        total = float(np.prod([1 + r for r in net_rets]) - 1) if trades else 0.0
        sd = daily.std(ddof=1)
        bh = adj[p1] / adj[p0] - 1
        bh_curve = pd.Series(adj[p0:p1 + 1])
        res = {"name": p.get("name") or f"{_iso(a)}..{_iso(b)}", "start": _iso(idx[p0]),
               "end": _iso(idx[p1]), "n_trades": len(trades),
               "win_rate": _f(np.mean([r > 0 for r in net_rets]), 4) if trades else None,
               "total_return_net": _f(total),
               "avg_trade_net": _f(np.mean(net_rets)) if trades else None,
               "sharpe_daily_annualized": _f(daily.mean() / sd * np.sqrt(252), 3)
               if sd and sd > 0 else None,
               "max_drawdown": _f((equity / equity.cummax() - 1).min()),
               "exposure_share": _f((daily != 0).mean(), 4),
               "buy_and_hold_return": _f(bh),
               "buy_and_hold_max_drawdown": _f((bh_curve / bh_curve.cummax() - 1).min()),
               "trades": trades[:MAX_LIST]}
        if trades:
            logs = np.log1p(net_rets)
            best = int(np.argmax(net_rets))
            res["best_trade"] = trades[best]
            # the share is only meaningful when the period made money overall
            res["best_trade_share_of_log_return"] = _f(logs[best] / logs.sum(), 4) \
                if logs.sum() > 0 else None
            res["total_return_without_best_trade"] = _f(
                float(np.prod([1 + r for k, r in enumerate(net_rets) if k != best]) - 1))
        if len(trades) < 10:
            res["warning"] = "FEW_TRADES: fewer than 10 trades"
        results.append(res)
    return {"entry_rules": list(entry_rules), "exit_rules": list(exit_rules or []),
            "hold_days": hold_days, "cost_per_side": cost_per_side, "periods": results,
            "definitions": {"timing": "signal at the close, trade at the next open",
                            "costs": "commission + slippage charged on each side",
                            "sharpe": "mean / std of daily strategy returns x sqrt(252), rf=0",
                            "rules": RULE_HELP}}


# ------------------------------------------------------------------------------ squeeze study
def squeeze_study(df: pd.DataFrame, start, end, pct: float = 10.0, confirm: int = 20,
                  false_window: int = 5, horizons: tuple[int, ...] = (5, 10, 20)) -> dict:
    """Squeeze days: bandwidth at or below the window's `pct` percentile; consecutive days form
    a squeeze. Breakout: first close outside the bands within `confirm` sessions after the
    squeeze ends. False breakout: within `false_window` sessions the close crosses back over the
    middle band against the breakout direction."""
    w = _window(df, start, end)
    thr = float(np.nanpercentile(w["bb_bandwidth"], pct))
    sq = (w["bb_bandwidth"] <= thr).to_numpy()
    pos0 = df.index.get_loc(w.index[0])
    groups, cur = [], []
    for k, flag in enumerate(sq):
        if flag:
            cur.append(pos0 + k)
        elif cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    out_sq = []
    for g in groups:
        a, b = g[0], g[-1]
        rec = {"start": _iso(df.index[a]), "end": _iso(df.index[b]), "sessions": len(g),
               "min_bandwidth": _f(df["bb_bandwidth"].iloc[a:b + 1].min(), 5),
               "breakout": None}
        for j in range(b + 1, min(b + 1 + confirm, len(df))):
            r = df.iloc[j]
            d = "up" if r["close"] > r["bb_upper"] else "down" if r["close"] < r["bb_lower"] \
                else None
            if d is None:
                continue
            false = False
            for k in range(j + 1, min(j + 1 + false_window, len(df))):
                rk = df.iloc[k]
                if (d == "up" and rk["close"] < rk["bb_mid"]) or \
                        (d == "down" and rk["close"] > rk["bb_mid"]):
                    false = True
                    break
            fwd = {h: _forward(df, j, h) for h in horizons}
            sign = 1 if d == "up" else -1
            rec["breakout"] = {"date": _iso(df.index[j]), "direction": d,
                               "false_breakout": false,
                               **{f"fwd_{h}d": f for h, f in fwd.items()},
                               **{f"follow_through_ret_{h}d": _f(sign * f["ret"])
                                  if f["complete"] else None for h, f in fwd.items()}}
            break
        out_sq.append(rec)
    return {"start": _iso(w.index[0]), "end": _iso(w.index[-1]),
            "bandwidth_threshold": _f(thr, 5), "percentile": pct, "squeezes": out_sq,
            "definitions": {"bandwidth": "(bb_upper - bb_lower) / bb_mid, Bollinger 20/2",
                            "squeeze": f"bandwidth <= {pct}th percentile of the window",
                            "breakout": f"first close outside the bands within {confirm} "
                                        "sessions after the squeeze",
                            "false_breakout": f"close back across the middle band within "
                                              f"{false_window} sessions",
                            "follow_through": "forward return signed in the breakout direction "
                                              "(> 0: the breakout held)"}}


# ----------------------------------------------------------------------------- RSI divergence
def _pivots(s: pd.Series, k: int, high: bool) -> list[int]:
    v = s.to_numpy()
    out = []
    for i in range(k, len(v) - k):
        win = v[i - k:i + k + 1]
        if np.isnan(v[i]) or np.isnan(win).any():
            continue
        if (high and v[i] == win.max() and (win < v[i]).sum() >= 2 * k - 1) or \
                (not high and v[i] == win.min() and (win > v[i]).sum() >= 2 * k - 1):
            out.append(i)
    return out


def rsi_divergence_scan(df: pd.DataFrame, start, end, kind: str = "bearish", pivot: int = 5,
                        min_gap: int = 5, max_gap: int = 60, price_tol: float = 0.0,
                        min_rsi_drop: float = 0.0,
                        horizons: tuple[int, ...] = (5, 10, 20)) -> dict:
    """Bearish: two consecutive pivot highs of the close (window +-`pivot`), the later one at
    least as high as the earlier (within `price_tol`), with a lower RSI (by more than
    `min_rsi_drop`). Bullish: the mirror on pivot lows. A pivot is only known `pivot` sessions
    later, so forward returns start at the confirmation day."""
    if kind not in ("bearish", "bullish"):
        raise ValueError("kind must be 'bearish' or 'bullish'")
    w = _window(df, start, end)
    pos0 = df.index.get_loc(w.index[0])
    piv = [pos0 + p for p in _pivots(w["close"], pivot, kind == "bearish")]
    cands = []
    for p1, p2 in zip(piv, piv[1:], strict=False):
        gap = p2 - p1
        if not min_gap <= gap <= max_gap:
            continue
        c1, c2 = df["close"].iloc[p1], df["close"].iloc[p2]
        r1, r2 = df["rsi"].iloc[p1], df["rsi"].iloc[p2]
        if kind == "bearish":
            ok = c2 >= c1 * (1 - price_tol) and r2 < r1 - min_rsi_drop
        else:
            ok = c2 <= c1 * (1 + price_tol) and r2 > r1 + min_rsi_drop
        if not ok:
            continue
        conf = min(p2 + pivot, len(df) - 1)
        cands.append({"pivot1_date": _iso(df.index[p1]),
                      "pivot1_close": _f(df["raw_close"].iloc[p1], 4),
                      "pivot1_rsi": _f(r1, 2), "pivot2_date": _iso(df.index[p2]),
                      "pivot2_close": _f(df["raw_close"].iloc[p2], 4),
                      "pivot2_rsi": _f(r2, 2),
                      "confirm_date": _iso(df.index[conf]),
                      **{f"fwd_{h}d": _forward(df, conf, h) for h in horizons}})
    pivots = [{"date": _iso(df.index[p]), "close": _f(df["raw_close"].iloc[p], 4),
               "rsi": _f(df["rsi"].iloc[p], 2)} for p in piv]
    return {"kind": kind, "start": _iso(w.index[0]), "end": _iso(w.index[-1]),
            "n_candidates": len(cands), "candidates": cands[:MAX_LIST],
            "pivots": pivots[-MAX_LIST:],
            "definitions": {"pivot": f"close is the {'max' if kind == 'bearish' else 'min'} of "
                                     f"+-{pivot} sessions",
                            "divergence": ("later pivot high >= earlier (tolerance "
                                           f"{price_tol}) with RSI lower by > {min_rsi_drop}")
                            if kind == "bearish" else
                            ("later pivot low <= earlier (tolerance "
                             f"{price_tol}) with RSI higher by > {min_rsi_drop}"),
                            "pair_gap": f"{min_gap}-{max_gap} sessions between pivots",
                            "forward_return": "from the confirmation day (pivot2 + "
                                              f"{pivot} sessions)"}}
