# Manual fundamental data (TMS 29 period)

Team: Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620

One CSV per ticker (e.g. `TUPRS.csv`), columns as in `TEMPLATE.csv`.
**Units: all monetary values in TRY millions; `shares_outstanding` in millions of shares.**
Valuation ratios (P/E, P/B, EV/EBITDA) depend on these units being consistent.

| Column | Meaning |
|---|---|
| fiscal_period | `YYYYQn`, cumulative reporting period (Q4 = annual) |
| period_end | Last day of the period |
| disclosure_ts | KAP disclosure time, Istanbul local, `YYYY-MM-DD HH:MM` |
| is_bank | `true` for banks (BDDK format, no EBITDA/current ratio) |
| *_ytd | Year-to-date value from the current report |
| *_ytd_prev | Prior-year YTD comparative column **from the same report** (restated under TMS 29) |
| total_assets … deposits | Balance-sheet values at period end |
| shares_outstanding | Number of shares (millions) |
| source_url | KAP notification link |
| entered_by | Initials of the team member who entered the row |

Rules
- Scope: periods from 2024 Q4 (disclosed in 2025) up to the data freeze date (2026-10-16).
- Always take `_prev` from the same report so both columns share purchasing power.
- If a company restates a report, add a new row with the new `disclosure_ts`; never overwrite.
- EBITDA: use the company's reported figure when given, otherwise operating profit +
  depreciation & amortization (note it in `notes`).
