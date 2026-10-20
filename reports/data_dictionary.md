# Data Dictionary

Team: Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620

Every structured and unstructured feature used by the harness. Generated from the code (`python scripts/build_data_dictionary.py`). All features are point-in-time: a value at date t uses only information available at the close of t.

## Engineered and technical features

| name                                                              | group       | source                     | description                                                                  | unit                   |
|:------------------------------------------------------------------|:------------|:---------------------------|:-----------------------------------------------------------------------------|:-----------------------|
| open/high/low/close                                               | market      | Yahoo Finance              | Raw daily prices (TRY); adjusted via adj_close/close factor                  | TRY                    |
| adj_close                                                         | market      | Yahoo Finance + cleaning   | Adjusted close; suspected unadjusted corporate actions repaired              | TRY                    |
| volume                                                            | market      | Yahoo Finance              | Daily traded shares                                                          | shares                 |
| ret_{1,5,10,20,60}d                                               | returns     | derived                    | Adjusted close-to-close return over the window                               | fraction               |
| vol_{20,60}d_ann                                                  | risk        | derived                    | Annualized std of daily log returns                                          | fraction               |
| volume_z_20d                                                      | activity    | derived                    | Volume z-score vs trailing 20 sessions                                       | z                      |
| ret_1d_z                                                          | returns     | derived                    | Daily return divided by prior 60-day return std                              | z                      |
| down_streak/up_streak                                             | calendar    | derived                    | Consecutive down/up sessions ending today                                    | sessions               |
| peer_median_ret_{w}d                                              | sector      | derived                    | Median return of leave-one-out peers                                         | fraction               |
| lag_score_{w}d                                                    | sector      | derived                    | Stock return minus leave-one-out peer median                                 | fraction               |
| peer_rank_pct_{w}d                                                | sector      | derived                    | Share of peers with lower return                                             | fraction               |
| rel_benchmark_{w}d                                                | sector      | derived                    | Stock return minus XU100 return                                              | fraction               |
| peer_tier/includes_self                                           | sector      | universe.yaml              | Peer fallback tier used; True if benchmark contains the stock                | label                  |
| sma_{20,50,200}/ema_{12,26,50}                                    | trend       | derived                    | Simple/exponential moving averages of adjusted close                         | TRY                    |
| kama, kama_slope_atr, kama_state                                  | trend       | derived                    | Kaufman adaptive MA (10,2,30), slope in ATR units, rising/flattening/falling | TRY / ATR / label      |
| kama_cross_up/down, kama_distance                                 | trend       | derived                    | Close crossing KAMA; close/KAMA - 1                                          | flag / fraction        |
| rsi                                                               | momentum    | derived                    | Wilder RSI(14)                                                               | 0-100                  |
| macd, macd_signal, macd_hist                                      | momentum    | derived                    | MACD(12,26,9)                                                                | TRY                    |
| bb_mid/upper/lower, bb_bandwidth, bb_pct_b                        | volatility  | derived                    | Bollinger(20, 2 std, ddof=0)                                                 | TRY / ratio            |
| atr, atr_pct, vol_regime                                          | volatility  | derived                    | Wilder ATR(14), ATR/close, trailing-percentile regime low/normal/high        | TRY / fraction / label |
| st_line, st_state, st_flip, st_bars_in_state                      | trend_state | derived                    | Supertrend(10, 3)                                                            | TRY / label            |
| tenkan, kijun, senkou_a/b, cloud_position, tk_relation            | cloud       | derived                    | Ichimoku(9,26,52); spans displaced 26 sessions forward; chikou excluded      | TRY / label            |
| support, resistance (+strength, touches, distance)                | structure   | derived                    | Nearest zone from pivots confirmed 5 sessions later, ATR clustering          | TRY / score            |
| volume_regime                                                     | activity    | derived                    | low/normal/high by 20-day volume z-score (-1, +1)                            | label                  |
| weekday, is_half_day, is_short_week, post_holiday, sequence_break | calendar    | exchange_calendars XIST    | Session labels for calendar research                                         | label                  |
| revenue/ebitda/net_income_growth_ytd                              | fundamental | Fintables/KAP (manual)     | YTD vs prior-year YTD comparative from the same report                       | fraction               |
| ebitda_margin, net_margin (+_change)                              | fundamental | derived                    | Margins and change vs comparative                                            | fraction               |
| roe, roa                                                          | fundamental | derived                    | Annualized YTD net income / equity or assets                                 | fraction               |
| net_debt_to_ebitda, debt_to_equity                                | fundamental | derived                    | Leverage (non-banks only)                                                    | ratio                  |
| current_ratio, quick_ratio                                        | fundamental | derived                    | Liquidity (non-banks only)                                                   | ratio                  |
| pe, pb, ev_ebitda                                                 | fundamental | derived                    | Valuation at the close of the first session after disclosure                 | ratio                  |
| ocf_conversion                                                    | fundamental | derived                    | Operating cash flow / net income (YTD)                                       | ratio                  |
| available_from                                                    | fundamental | KAP timestamp              | First session close after disclosure (point-in-time key)                     | date                   |
| usd_try, eur_try (+_chg_20d)                                      | macro       | TCMB EVDS / Yahoo          | FX level and 20-session change                                               | TRY / fraction         |
| policy_rate (+_chg_3m)                                            | macro       | TCMB                       | One-week repo rate by effective date                                         | percent                |
| fed_upper, fed_lower                                              | macro       | FRED                       | Fed funds target range                                                       | percent                |
| cpi_yoy, cpi_mom, real_policy_rate                                | macro       | TUIK via EVDS              | CPI changes available from release day (3rd of next month)                   | percent                |
| news: categories, tickers, macro_topics                           | news        | KAP / legal feeds          | Rule-based tags; original headline, URL and timestamp kept                   | tags                   |
| speech: topics, claims, stance, uncertainty, claim status         | speech      | Instructor-approved videos | LLM-extracted, numeric claims verified against tools                         | tags                   |

## Manual fundamentals CSV (Fintables/KAP)

| column                       | meaning                                                  |
|:-----------------------------|:---------------------------------------------------------|
| ticker                       | BIST ticker                                              |
| fiscal_period                | YYYYQn cumulative period                                 |
| period_end                   | period end date                                          |
| disclosure_ts                | KAP disclosure timestamp                                 |
| is_bank                      | bank (BDDK format) flag                                  |
| revenue_ytd                  | YTD value from the current report                        |
| revenue_ytd_prev             | prior-year YTD comparative from the same report          |
| ebitda_ytd                   | YTD value from the current report                        |
| ebitda_ytd_prev              | prior-year YTD comparative from the same report          |
| net_income_ytd               | YTD value from the current report                        |
| net_income_ytd_prev          | prior-year YTD comparative from the same report          |
| operating_cf_ytd             | YTD value from the current report                        |
| operating_cf_ytd_prev        | prior-year YTD comparative from the same report          |
| net_interest_income_ytd      | YTD value from the current report                        |
| net_interest_income_ytd_prev | prior-year YTD comparative from the same report          |
| total_assets                 | balance-sheet value at period end (TRY mn; shares in mn) |
| total_equity                 | balance-sheet value at period end (TRY mn; shares in mn) |
| total_debt                   | balance-sheet value at period end (TRY mn; shares in mn) |
| cash                         | balance-sheet value at period end (TRY mn; shares in mn) |
| current_assets               | balance-sheet value at period end (TRY mn; shares in mn) |
| current_liabilities          | balance-sheet value at period end (TRY mn; shares in mn) |
| inventories                  | balance-sheet value at period end (TRY mn; shares in mn) |
| shares_outstanding           | balance-sheet value at period end (TRY mn; shares in mn) |
| loans                        | balance-sheet value at period end (TRY mn; shares in mn) |
| deposits                     | balance-sheet value at period end (TRY mn; shares in mn) |
| source_url                   | KAP link                                                 |
| entered_by                   | team member initials                                     |
| notes                        | free text                                                |

## Macro series

| series      | source   | code                                   | frequency   | release_rule   | description                                                                        |
|:------------|:---------|:---------------------------------------|:------------|:---------------|:-----------------------------------------------------------------------------------|
| usd_try     | evds     | TP.DK.USD.A.YTL                        | daily       | same_session   | USD/TRY indicative buying rate (TCMB, published ~15:30)                            |
| eur_try     | evds     | TP.DK.EUR.A.YTL                        | daily       | same_session   | EUR/TRY indicative buying rate (TCMB, published ~15:30)                            |
| policy_rate | csv      | data/manual/macro/tcmb_policy_rate.csv | event       | same_session   | TCMB one-week repo rate, effective dates (decision announced the day before)       |
| fed_upper   | fred     | DFEDTARU                               | daily       | same_session   | Federal funds target range upper limit (FRED DFEDTARU)                             |
| fed_lower   | fred     | DFEDTARL                               | daily       | same_session   | Federal funds target range lower limit (FRED DFEDTARL)                             |
| cpi_index   | evds     | TP.TUKFIY2025.GENEL                    | monthly     | monthly_day3   | TUIK consumer price index, 2025=100 chained series (TP.FG.J0 was archived in 2026) |

## Technical event records

Each record: ticker, date, event_type, direction, bar, market state at the event (close, rsi, rsi_state, st_state, kama_state, kama_slope_atr, cloud_position, volume_regime, vol_regime, bb_pct_b, atr_pct, dist_bb_mid), outcomes fwd_ret_{1,3,5,10}d and success_{h}d (NaN beyond the data), strength/MFE/MAE and market-adjusted abn_strength_{h}d.

| event_type                    | direction   |
|:------------------------------|:------------|
| bb_lower_touch                | bullish     |
| bb_middle_test_from_above     | bullish     |
| bb_middle_test_from_below     | bearish     |
| bb_upper_touch                | bearish     |
| ichimoku_breakout_down        | bearish     |
| ichimoku_breakout_up          | bullish     |
| ichimoku_reentry              | neutral     |
| ichimoku_rejection_from_above | bullish     |
| ichimoku_rejection_from_below | bearish     |
| kama_cross_down               | bearish     |
| kama_cross_up                 | bullish     |
| kama_flattening_after_fall    | bullish     |
| kama_slope_to_falling         | bearish     |
| kama_slope_to_rising          | bullish     |
| resistance_touch              | bearish     |
| rsi_local_peak                | bearish     |
| rsi_local_trough              | bullish     |
| st_flip_bearish               | bearish     |
| st_flip_bullish               | bullish     |
| support_touch                 | bullish     |

## News metadata

Required: event_id, published_ts, source, headline, url; derived: tickers, sectors, categories, macro_topics, available_from.

## Speech features

Transcript segment fields: video_id, url, speaker, channel, published_ts, start_s, end_s, text, transcript_source, approved, quality. Claim fields: text, kind, subject, metric, value, unit; claim status: verified | contradicted | unverifiable | opinion.

## Decision log record (section 28)

analysis_id, created_at, harness_version, question, ticker, sector, as_of, market_data_period, data_versions, publication_timestamps, tool_calls, workflow_trace, layer_states, news_speech_sources, evidence_bundle, strategy_variant, backtest_result, gate_status, gate_details, agent_conclusion, explanation, explanation_valid, llm_model, llm_thinking_level, human_decision, human_reason, human_modified_conclusion, reviewer, reviewed_at, disclaimer
