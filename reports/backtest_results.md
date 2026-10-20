# Backtesting results and benchmark comparisons

Team: Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620

Educational backtests only; historical evidence is not a guarantee of future returns and not investment advice.

## Rules

Signal at the close of t, execution at the next open; long/flat; commission 0.15% + slippage 0.10% per side (0.5% round trip); exit at the first of 5-session holding period, strategy exit signal (bearish Supertrend flip or close above the upper Bollinger band) or stop at entry - 2xATR(14); equal weight, at most 5 positions; limit-up buys skipped, limit-down sells deferred. Sharpe uses the TCMB policy rate as risk-free rate. Benchmarks: XU100 and an equal-weight buy-and-hold of the same tickers.

Variants: A technical; B = technical outside sector leaders + sector catch-up candidates; C = B with non-negative point-in-time fundamental change score; D = C without macro hard-risk (USD/TRY 20-day change > 5%); E = D + verified news/speech context (forward preview only).

## A-D on the common window (14 priority tickers, 2025-01-02 to freeze)

Descriptive comparison: the number of trades is small, so no statistical superiority claim is made.

| variant   | label                            | status                                  |   n_tickers |   n_signals |   cumulative_return |   annualized_return |   annualized_vol |   sharpe |   max_drawdown |   n_trades |   win_rate |   avg_trade_net |   few_trades_flag |   xu100_return |   excess_vs_xu100 |   buy_and_hold_return |   excess_vs_buy_and_hold |
|:----------|:---------------------------------|:----------------------------------------|------------:|------------:|--------------------:|--------------------:|-----------------:|---------:|---------------:|-----------:|-----------:|----------------:|------------------:|---------------:|------------------:|----------------------:|-------------------------:|
| A         | Technical Only                   | descriptive_backtest                    |          14 |         126 |              0.0967 |              0.0532 |           0.0887 |  -3.2018 |        -0.0805 |        109 |     0.5872 |          0.0046 |                 0 |         0.1767 |           -0.08   |                 0.454 |                  -0.3573 |
| B         | Technical + Sector Relative      | descriptive_backtest                    |          14 |         490 |              0.0375 |              0.0209 |           0.1184 |  -2.6355 |        -0.1209 |        188 |     0.5213 |          0.0012 |                 0 |         0.1767 |           -0.1393 |                 0.454 |                  -0.4165 |
| C         | Technical + Sector + Fundamental | descriptive_backtest                    |          14 |         187 |              0.0684 |              0.0379 |           0.0653 |  -4.5922 |        -0.0594 |         78 |     0.5641 |          0.0045 |                 0 |         0.1767 |           -0.1083 |                 0.454 |                  -0.3855 |
| D         | Full Structured                  | descriptive_backtest                    |          14 |         187 |              0.0684 |              0.0379 |           0.0653 |  -4.5922 |        -0.0594 |         78 |     0.5641 |          0.0045 |                 0 |         0.1767 |           -0.1083 |                 0.454 |                  -0.3855 |
| E         | Full Contextual                  | forward_preview_only (not backtestable) |         nan |         nan |            nan      |            nan      |         nan      | nan      |       nan      |        nan |   nan      |        nan      |               nan |       nan      |          nan      |               nan     |                 nan      |

## A and B on the long window (30-stock universe, 2020-01-02 to freeze)

| variant   | label                       | status               |   n_tickers |   n_signals |   cumulative_return |   annualized_return |   annualized_vol |   sharpe |   max_drawdown |   n_trades |   win_rate |   avg_trade_net | few_trades_flag   |   xu100_return |   excess_vs_xu100 |   buy_and_hold_return |   excess_vs_buy_and_hold |
|:----------|:----------------------------|:---------------------|------------:|------------:|--------------------:|--------------------:|-----------------:|---------:|---------------:|-----------:|-----------:|----------------:|:------------------|---------------:|------------------:|----------------------:|-------------------------:|
| A         | Technical Only              | descriptive_backtest |          30 |         869 |              0.2293 |              0.0311 |           0.1423 |  -1.3182 |        -0.2427 |        741 |     0.5614 |          0.0019 | False             |         9.1109 |           -8.8816 |               19.5021 |                 -19.2728 |
| B         | Technical + Sector Relative | descriptive_backtest |          30 |        4993 |              3.8196 |              0.2625 |           0.2201 |   0.13   |        -0.2615 |       1453 |     0.5533 |          0.0061 | False             |         9.1109 |           -5.2913 |               19.5021 |                 -15.6825 |

## By research period (train 2020-23, validation 2024, test 2025-)

| period     | variant   |   n_signals |   cumulative_return |   annualized_return |   annualized_vol |   sharpe |   max_drawdown |   n_trades |   win_rate |   avg_trade_net | few_trades_flag   |   xu100_return |   excess_vs_xu100 |   buy_and_hold_return |   excess_vs_buy_and_hold |
|:-----------|:----------|------------:|--------------------:|--------------------:|-----------------:|---------:|---------------:|-----------:|-----------:|----------------:|:------------------|---------------:|------------------:|----------------------:|-------------------------:|
| train      | A         |         450 |              0.2567 |              0.0592 |           0.1495 |  -0.4576 |        -0.2427 |        398 |     0.5628 |          0.0035 | False             |         5.4436 |           -5.1869 |               10.2366 |                  -9.98   |
| train      | B         |        3266 |              3.0529 |              0.4223 |           0.2372 |   1.0262 |        -0.2615 |        902 |     0.5687 |          0.0085 | False             |         5.4436 |           -2.3907 |               10.2366 |                  -7.1838 |
| validation | A         |         146 |             -0.0248 |             -0.025  |           0.1252 |  -3.3045 |        -0.1734 |        120 |     0.575  |         -0.0008 | False             |         0.2894 |           -0.3142 |                0.4446 |                  -0.4694 |
| validation | B         |         719 |              0.1943 |              0.196  |           0.1907 |  -1.045  |        -0.2001 |        208 |     0.5385 |          0.0047 | False             |         0.2894 |           -0.0951 |                0.4446 |                  -0.2503 |
| test       | A         |         273 |             -0.0019 |             -0.001  |           0.1345 |  -2.4656 |        -0.1376 |        219 |     0.5434 |          0.0003 | False             |         0.1767 |           -0.1786 |                0.3562 |                  -0.3581 |
| test       | B         |        1008 |             -0.006  |             -0.0034 |           0.1937 |  -1.6752 |        -0.1658 |        337 |     0.5193 |          0.0005 | False             |         0.1767 |           -0.1827 |                0.3562 |                  -0.3622 |

## Walk-forward test segments (6 months each; rules are fixed, not fitted)

| segment   | variant   | start      | end        |   cumulative_return |   sharpe |   max_drawdown |   n_trades |   excess_vs_xu100 |   excess_vs_buy_and_hold |
|:----------|:----------|:-----------|:-----------|--------------------:|---------:|---------------:|-----------:|------------------:|-------------------------:|
| wf01      | A         | 2022-01-02 | 2022-07-01 |             -0.0227 |  -1.2666 |        -0.0936 |         59 |           -0.2911 |                  -0.3466 |
| wf01      | B         | 2022-01-02 | 2022-07-01 |             -0.0323 |  -0.7433 |        -0.177  |        104 |           -0.3007 |                  -0.3562 |
| wf02      | A         | 2022-07-02 | 2023-01-01 |              0.0755 |   0.3996 |        -0.0436 |         43 |           -1.2143 |                  -1.3745 |
| wf02      | B         | 2022-07-02 | 2023-01-01 |              0.7823 |   3.8416 |        -0.109  |        150 |           -0.5074 |                  -0.6676 |
| wf03      | A         | 2023-01-02 | 2023-07-01 |              0.0547 |   0.2407 |        -0.1591 |         64 |            0.0374 |                  -0.0382 |
| wf03      | B         | 2023-01-02 | 2023-07-01 |              0.0523 |   0.217  |        -0.1233 |         92 |            0.035  |                  -0.0407 |
| wf04      | A         | 2023-07-02 | 2024-01-01 |             -0.0393 |  -3.1805 |        -0.1022 |         31 |           -0.2812 |                  -0.3622 |
| wf04      | B         | 2023-07-02 | 2024-01-01 |              0.1563 |   0.2762 |        -0.1664 |        102 |           -0.0856 |                  -0.1667 |
| wf05      | A         | 2024-01-02 | 2024-07-01 |              0.0344 |  -3.4592 |        -0.0416 |         47 |           -0.3222 |                  -0.403  |
| wf05      | B         | 2024-01-02 | 2024-07-01 |              0.2068 |   0.109  |        -0.0776 |        119 |           -0.1498 |                  -0.2305 |
| wf06      | A         | 2024-07-02 | 2025-01-01 |             -0.0751 |  -3.6525 |        -0.1734 |         70 |           -0.0162 |                  -0.0953 |
| wf06      | B         | 2024-07-02 | 2025-01-01 |             -0.0272 |  -2.513  |        -0.1961 |         86 |            0.0318 |                  -0.0474 |
| wf07      | A         | 2025-01-02 | 2025-07-01 |             -0.0534 |  -2.9139 |        -0.1376 |         72 |           -0.0654 |                  -0.0965 |
| wf07      | B         | 2025-01-02 | 2025-07-01 |             -0.0605 |  -2.8089 |        -0.1377 |         65 |           -0.0725 |                  -0.1036 |
| wf08      | A         | 2025-07-02 | 2026-01-01 |              0.0342 |  -2.816  |        -0.0528 |         48 |           -0.0711 |                  -0.1374 |
| wf08      | B         | 2025-07-02 | 2026-01-01 |             -0.0277 |  -2.2343 |        -0.1304 |        112 |           -0.1329 |                  -0.1992 |
| wf09      | A         | 2026-01-02 | 2026-07-01 |             -0.0294 |  -3.5737 |        -0.073  |         51 |           -0.2774 |                  -0.185  |
| wf09      | B         | 2026-01-02 | 2026-07-01 |              0.0698 |  -0.7419 |        -0.1153 |        102 |           -0.1782 |                  -0.0858 |
| wf10      | A         | 2026-07-02 | 2026-10-16 |              0.0357 |  -1.0866 |        -0.0766 |         40 |            0.2248 |                   0.1355 |
| wf10      | B         | 2026-07-02 | 2026-10-16 |             -0.004  |  -1.4033 |        -0.1266 |         48 |            0.1851 |                   0.0957 |

## Sensitivity: execution price and costs (long window)

| scenario                             | variant   |   cumulative_return |   sharpe |   max_drawdown |   n_trades |   excess_vs_xu100 |
|:-------------------------------------|:----------|--------------------:|---------:|---------------:|-----------:|------------------:|
| baseline (t+1 open, 0.5% round trip) | A         |              0.2293 |  -1.3182 |        -0.2427 |        741 |           -8.8816 |
| baseline (t+1 open, 0.5% round trip) | B         |              3.8196 |   0.13   |        -0.2615 |       1453 |           -5.2913 |
| t+1 close execution                  | A         |              0.1387 |  -1.4354 |        -0.2214 |        731 |           -8.9722 |
| t+1 close execution                  | B         |              1.1994 |  -0.4005 |        -0.3337 |       1435 |           -7.9115 |
| costs x0                             | A         |              1.5789 |  -0.5462 |        -0.2295 |        741 |           -7.532  |
| costs x0                             | B         |             19.5524 |   1.1024 |        -0.2438 |       1453 |           10.4415 |
| costs x2                             | A         |             -0.4132 |  -2.0825 |        -0.4539 |        741 |           -9.5241 |
| costs x2                             | B         |              0.1314 |  -0.8437 |        -0.4935 |       1453 |           -8.9795 |

Equity curves and all tables are saved as CSV under `reports/data/`.
## Interpretation

- No variant beats XU100 or the equal-weight buy-and-hold in nominal TRY on any window. The
  strategies hold positions for about five sessions and keep idle cash at a 0% return (a
  deliberately conservative assumption). In a market with 30-75% annual inflation, nominal index
  levels rise strongly, so a mostly-in-cash strategy trails buy-and-hold almost mechanically.
  Sharpe ratios are measured against the TCMB policy rate and are mostly negative for the same
  reason.
- Costs dominate short-horizon rules. On the long window, variant B returns about x20 gross of
  costs, about x4.8 at the baseline 0.5% round trip and about x1.1 at twice the costs: the
  signal's "edge" is of the same order as the trading friction.
- Executing at the next close instead of the next open lowers results, a reminder that timing
  assumptions matter as much as the signal.
- C and D are identical on the common window: the macro hard-risk filter (USD/TRY 20-day change
  above 5%) never fires in 2025-2026. Adding fundamentals (B -> C) reduces trades and drawdown,
  but with 78 trades the difference is descriptive only.
- Variant B's strong train-period result (2020-23) shrinks in validation (2024) and disappears in
  the test window (2025-), the same pattern as the scenario studies: performance found in one
  regime does not carry over automatically.
- Prediction is not a profitable strategy: the scenario studies find average catch-up and
  reversal tendencies, but after costs, cash drag and realistic execution these do not translate
  into benchmark-beating returns.
