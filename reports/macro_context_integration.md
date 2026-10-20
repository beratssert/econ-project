# Macro and contextual evidence integration

Team: Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620

Educational research output; not investment advice.

## Point-in-time macro layer

Each observation is usable only from `available_from`, the first session at whose close it was public: FX the same day (TCMB indicative rates ~15:30), the policy rate from its effective date (decision announced the day before), the Fed target range from its effective date, and TUIK CPI for month M from the 3rd of month M+1. CPI uses the chained 2025=100 series TP.TUKFIY2025.GENEL because the 2003=100 series was archived in January 2026.

| series      | source   | release_rule   |   observations |   median_lag_days |   max_lag_days |
|:------------|:---------|:---------------|---------------:|------------------:|---------------:|
| usd_try     | evds     | same_session   |           1705 |               0   |              7 |
| eur_try     | evds     | same_session   |           1705 |               0   |              7 |
| policy_rate | csv      | same_session   |             57 |               0   |           3514 |
| fed_upper   | fred     | same_session   |           6514 |             777.5 |           4034 |
| fed_lower   | fred     | same_session   |           6514 |             777.5 |           4034 |
| cpi_index   | evds     | monthly_day3   |             81 |              33   |             35 |

## Monthly timeline (values known at each month end)

| date       |   usd_try |   eur_try |   policy_rate |   fed_upper |   cpi_yoy_latest_public |   real_policy_rate |
|:-----------|----------:|----------:|--------------:|------------:|------------------------:|-------------------:|
| 2020-01-31 |     5.972 |     6.578 |         11.25 |        1.75 |                 nan     |            nan     |
| 2020-02-29 |     6.159 |     6.734 |         10.75 |        1.75 |                 nan     |            nan     |
| 2020-03-31 |     6.516 |     7.215 |          9.75 |        0.25 |                 nan     |            nan     |
| 2020-04-30 |     6.979 |     7.576 |          8.75 |        0.25 |                 nan     |            nan     |
| 2020-05-31 |     6.789 |     7.474 |          8.25 |        0.25 |                 nan     |            nan     |
| 2020-06-30 |     6.842 |     7.708 |          8.25 |        0.25 |                 nan     |            nan     |
| 2020-07-31 |     6.937 |     8.148 |          8.25 |        0.25 |                 nan     |            nan     |
| 2020-08-31 |     7.305 |     8.69  |          8.25 |        0.25 |                 nan     |            nan     |
| 2020-09-30 |     7.808 |     9.128 |         10.25 |        0.25 |                 nan     |            nan     |
| 2020-10-31 |     8.121 |     9.597 |         10.25 |        0.25 |                 nan     |            nan     |
| 2020-11-30 |     7.798 |     9.299 |         15    |        0.25 |                 nan     |            nan     |
| 2020-12-31 |     7.34  |     9.008 |         17    |        0.25 |                 nan     |            nan     |
| 2021-01-31 |     7.372 |     8.922 |         17    |        0.25 |                 nan     |            nan     |
| 2021-02-28 |     7.192 |     8.781 |         17    |        0.25 |                  14.968 |              2.032 |
| 2021-03-31 |     8.326 |     9.774 |         19    |        0.25 |                  15.636 |              3.364 |
| 2021-04-30 |     8.175 |     9.909 |         19    |        0.25 |                  16.254 |              2.746 |
| 2021-05-31 |     8.55  |    10.415 |         19    |        0.25 |                  17.087 |              1.913 |
| 2021-06-30 |     8.705 |    10.364 |         19    |        0.25 |                  16.586 |              2.414 |
| 2021-07-31 |     8.498 |    10.086 |         19    |        0.25 |                  17.567 |              1.433 |
| 2021-08-31 |     8.375 |     9.849 |         19    |        0.25 |                  18.954 |              0.046 |
| 2021-09-30 |     8.843 |    10.314 |         18    |        0.25 |                  19.259 |             -1.259 |
| 2021-10-31 |     9.481 |    10.998 |         16    |        0.25 |                  19.613 |             -3.613 |
| 2021-11-30 |    12.66  |    14.279 |         15    |        0.25 |                  19.922 |             -4.922 |
| 2021-12-31 |    12.978 |    14.682 |         14    |        0.25 |                  21.328 |             -7.328 |
| 2022-01-31 |    13.607 |    15.154 |         14    |        0.25 |                  36.066 |            -22.066 |
| 2022-02-28 |    14.04  |    15.71  |         14    |        0.25 |                  48.667 |            -34.667 |
| 2022-03-31 |    14.646 |    16.309 |         14    |        0.5  |                  54.456 |            -40.456 |
| 2022-04-30 |    14.78  |    15.545 |         14    |        0.5  |                  61.094 |            -47.094 |
| 2022-05-31 |    16.356 |    17.602 |         14    |        1    |                  69.976 |            -55.976 |
| 2022-06-30 |    16.669 |    17.522 |         14    |        1.75 |                  73.503 |            -59.503 |
| 2022-07-31 |    17.904 |    18.218 |         14    |        2.5  |                  78.605 |            -64.605 |
| 2022-08-31 |    18.165 |    18.093 |         13    |        2.5  |                  79.612 |            -66.612 |
| 2022-09-30 |    18.504 |    17.923 |         12    |        3.25 |                  80.181 |            -68.181 |
| 2022-10-31 |    18.588 |    18.684 |         10.5  |        3.25 |                  83.436 |            -72.936 |
| 2022-11-30 |    18.614 |    19.312 |          9    |        4    |                  85.458 |            -76.458 |
| 2022-12-31 |    18.697 |    19.882 |          9    |        4.5  |                  84.421 |            -75.421 |
| 2023-01-31 |    18.788 |    20.452 |          9    |        4.5  |                  64.272 |            -55.272 |
| 2023-02-28 |    18.863 |    19.906 |          8.5  |        4.75 |                  57.673 |            -49.173 |
| 2023-03-31 |    19.146 |    20.802 |          8.5  |        5    |                  55.193 |            -46.693 |
| 2023-04-30 |    19.41  |    21.44  |          8.5  |        5    |                  50.528 |            -42.028 |
| 2023-05-31 |    20.31  |    21.761 |          8.5  |        5.25 |                  43.702 |            -35.202 |
| 2023-06-30 |    25.823 |    28.154 |         15    |        5.25 |                  39.597 |            -24.597 |
| 2023-07-31 |    26.939 |    29.57  |         17.5  |        5.5  |                  38.216 |            -20.716 |
| 2023-08-31 |    26.576 |    28.731 |         25    |        5.5  |                  47.822 |            -22.822 |
| 2023-09-30 |    27.375 |    28.808 |         30    |        5.5  |                  58.916 |            -28.916 |
| 2023-10-31 |    28.204 |    29.814 |         35    |        5.5  |                  61.508 |            -26.508 |
| 2023-11-30 |    28.86  |    31.704 |         40    |        5.5  |                  61.38  |            -21.38  |
| 2023-12-31 |    29.397 |    32.694 |         42.5  |        5.5  |                  61.958 |            -19.458 |
| 2024-01-31 |    30.305 |    32.814 |         45    |        5.5  |                  64.767 |            -19.767 |
| 2024-02-29 |    31.12  |    33.654 |         45    |        5.5  |                  64.851 |            -19.851 |
| 2024-03-31 |    32.26  |    34.819 |         50    |        5.5  |                  67.051 |            -17.051 |
| 2024-04-30 |    32.339 |    34.649 |         50    |        5.5  |                  68.488 |            -18.488 |
| 2024-05-31 |    32.249 |    34.865 |         50    |        5.5  |                  69.809 |            -19.809 |
| 2024-06-30 |    32.842 |    35.121 |         50    |        5.5  |                  75.428 |            -25.428 |
| 2024-07-31 |    33.03  |    35.761 |         50    |        5.5  |                  71.597 |            -21.597 |
| 2024-08-31 |    33.963 |    37.826 |         50    |        5.5  |                  61.777 |            -11.777 |
| 2024-09-30 |    34.09  |    38.018 |         50    |        5    |                  51.982 |             -1.982 |
| 2024-10-31 |    34.21  |    37.047 |         50    |        5    |                  49.398 |              0.602 |
| 2024-11-30 |    34.57  |    36.451 |         50    |        4.75 |                  48.571 |              1.429 |
| 2024-12-31 |    35.223 |    36.743 |         47.5  |        4.5  |                  47.101 |              0.399 |
| 2025-01-31 |    35.721 |    37.184 |         45    |        4.5  |                  44.376 |              0.624 |
| 2025-02-28 |    36.365 |    38.104 |         45    |        4.5  |                  42.115 |              2.885 |
| 2025-03-31 |    37.932 |    40.874 |         42.5  |        4.5  |                  39.048 |              3.452 |
| 2025-04-30 |    38.367 |    43.686 |         46    |        4.5  |                  38.104 |              7.896 |
| 2025-05-31 |    39.021 |    44     |         46    |        4.5  |                  37.851 |              8.149 |
| 2025-06-30 |    39.742 |    46.553 |         46    |        4.5  |                  35.407 |             10.593 |
| 2025-07-31 |    40.499 |    46.768 |         43    |        4.5  |                  35.054 |              7.946 |
| 2025-08-31 |    40.974 |    47.744 |         43    |        4.5  |                  33.519 |              9.481 |
| 2025-09-30 |    41.498 |    48.648 |         40.5  |        4.25 |                  32.957 |              7.543 |
| 2025-10-31 |    41.9   |    48.658 |         39.5  |        4    |                  33.291 |              6.209 |
| 2025-11-30 |    42.362 |    49.088 |         39.5  |        4    |                  32.876 |              6.624 |
| 2025-12-31 |    42.862 |    50.453 |         38    |        3.75 |                  31.073 |              6.927 |
| 2026-01-31 |    43.344 |    51.849 |         37    |        3.75 |                  30.902 |              6.098 |
| 2026-02-28 |    43.803 |    51.712 |         37    |        3.75 |                  30.65  |              6.35  |
| 2026-03-31 |    44.384 |    51.024 |         37    |        3.75 |                  31.538 |              5.462 |
| 2026-04-30 |    44.985 |    52.643 |         37    |        3.75 |                  30.866 |              6.134 |
| 2026-05-31 |    45.631 |    53.122 |         37    |        3.75 |                  32.374 |              4.626 |
| 2026-06-30 |    46.555 |    53.095 |         37    |        3.75 |                  32.619 |              4.381 |
| 2026-07-31 |    47.327 |    54.227 |         37    |        3.75 |                  32.104 |              4.896 |
| 2026-08-31 |    48.073 |    55.984 |         37    |        3.75 |                  31.757 |              5.243 |
| 2026-09-30 |    48.913 |    55.51  |         37    |        4    |                  31.502 |              5.498 |
| 2026-10-31 |    49.332 |    55.311 |         37    |        4    |                  29.732 |              7.268 |

## FX stress regime (USD/TRY 20-session change > 5%)

This flag is the macro hard-risk rule used by strategy variant D and by the evidence builder (`macro_hard_risk`).

|   date |   fx_stress_sessions |
|-------:|---------------------:|
|   2020 |                   66 |
|   2021 |                   91 |
|   2022 |                   59 |
|   2023 |                   38 |

Episodes:

| start      | end        |   sessions |   max_usd_try_chg_20d |
|:-----------|:-----------|-----------:|----------------------:|
| 2020-03-17 | 2020-03-25 |          7 |                 0.073 |
| 2020-04-01 | 2020-05-08 |         23 |                 0.106 |
| 2020-08-10 | 2020-09-03 |         19 |                 0.078 |
| 2020-09-29 | 2020-10-01 |          3 |                 0.063 |
| 2020-10-09 | 2020-10-19 |          7 |                 0.063 |
| 2020-10-26 | 2020-10-26 |          1 |                 0.051 |
| 2020-11-02 | 2020-11-09 |          6 |                 0.094 |
| 2021-03-08 | 2021-04-19 |         30 |                 0.139 |
| 2021-09-27 | 2021-12-22 |         61 |                 0.564 |
| 2022-01-20 | 2022-01-27 |          6 |                 0.175 |
| 2022-03-08 | 2022-03-30 |         16 |                 0.105 |
| 2022-05-16 | 2022-06-27 |         30 |                 0.125 |
| 2022-07-29 | 2022-08-08 |          7 |                 0.077 |
| 2023-06-01 | 2023-06-27 |         19 |                 0.288 |
| 2023-07-03 | 2023-07-27 |         19 |                 0.271 |

No stress session occurs in the 2025-01-01 → freeze test window (largest 20-session USD/TRY change 4.9%), which is why variants C and D are identical in `reports/backtest_results.md`.

## News layer (KAP disclosure metadata)

6278 KAP disclosures for the 30 universe stocks between 2025-01-02 and 2026-10-16 (warrant/certificate/fund notices removed as noise).

Events per ticker:

| ticker   |   events |
|:---------|---------:|
| ISMEN    |      904 |
| EKGYO    |      719 |
| AKBNK    |      483 |
| ENJSA    |      320 |
| TRALT    |      205 |
| ARCLK    |      198 |
| CCOLA    |      189 |
| MAVI     |      188 |
| SASA     |      187 |
| TTKOM    |      185 |
| TCELL    |      183 |
| BIMAS    |      178 |
| GUBRF    |      174 |
| TURSG    |      161 |
| THYAO    |      151 |
| FROTO    |      148 |
| ASELS    |      147 |
| TUPRS    |      146 |
| AKSEN    |      144 |
| PGSUS    |      142 |
| MGROS    |      142 |
| KCHOL    |      136 |
| MPARK    |      127 |
| TOASO    |      120 |
| OYAKC    |      105 |
| EREGL    |      102 |
| KRDMD    |      102 |
| ECILC    |      101 |
| PETKM    |       97 |
| ENKAI    |       81 |

Rule-based categories (one event can have several or none):

| category         |   events |
|:-----------------|---------:|
| rates            |      829 |
| earnings         |      545 |
| corporate_action |      450 |
| management       |      409 |
| regulation       |      318 |
| contract         |      298 |
| fx               |       16 |
| commodity        |       15 |

Tickers with fewer than 3 events trigger the SPARSE_NEWS soft warning: none.

Keyword tagging is deliberately simple and transparent, which has visible limits: most 'rates' events are coupon/interest notices of bank and brokerage debt issues rather than monetary-policy news, and many disclosures (general meetings, valuation reports) carry no category. Categories are context labels, never inputs to a decision rule.

News is context, never a numerical input: the evidence builder only adds a count of timestamped events, original headlines and links are kept, and a news item becomes usable at the close of the first session after its publication time.

## Speech layer

The transcript pipeline (`bist_harness/data/speech.py`) extracts topics, claims, stance and uncertainty with the LLM and verifies every numeric claim against deterministic tools (verified / contradicted / unverifiable / opinion). The instructor-approved video list was not available when the dataset was frozen, so the layer is demonstrated only on a synthetic fixture and no expert commentary enters any committed evidence. This is a stated limitation (the Q&A allows a small-scale speech component).

CPI YoY history used: 2021-01 to 2026-09.