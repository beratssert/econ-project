# Fundamentals data audit

Team: Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620

98 rows, 14 tickers. Units: TRY millions.

## Consistency checks

_No issues._

## Reporting basis (comparative-column ratio)

| ticker   |   median_ratio |   min_ratio |   max_ratio | detected_basis   | configured_basis       | agrees   |
|:---------|---------------:|------------:|------------:|:-----------------|:-----------------------|:---------|
| AKBNK    |          1     |       1     |       1     | nominal          | nominal_bank_bddk      | True     |
| ARCLK    |          1.309 |       1.309 |       1.321 | tms29            | tms29                  | True     |
| ASELS    |          1.309 |       1.309 |       1.321 | tms29            | tms29                  | True     |
| BIMAS    |          1.309 |       1.309 |       1.321 | tms29            | tms29                  | True     |
| CCOLA    |          1.309 |       1.309 |       1.321 | tms29            | tms29                  | True     |
| EREGL    |          1     |       1     |       1     | nominal          | nominal_usd_functional | True     |
| FROTO    |          1.309 |       1.309 |       1.321 | tms29            | tms29                  | True     |
| MGROS    |          1.309 |       1.309 |       1.321 | tms29            | tms29                  | True     |
| PGSUS    |          1     |       1     |       1     | nominal          | nominal_eur_functional | True     |
| TCELL    |          1.309 |       1.309 |       1.321 | tms29            | tms29                  | True     |
| THYAO    |          1     |       1     |       1     | nominal          | nominal_usd_functional | True     |
| TOASO    |          1.309 |       1.053 |       2.004 | tms29            | tms29                  | True     |
| TTKOM    |          1.309 |       1.309 |       1.321 | tms29            | tms29                  | True     |
| TUPRS    |          1.309 |       1.309 |       1.321 | tms29            | tms29                  | True     |

## Comparative-ratio outliers (>5% from the ticker median)

| ticker   | period   | metric     |   ratio |
|:---------|:---------|:-----------|--------:|
| TOASO    | 2026Q1   | ebitda     |   1.397 |
| TOASO    | 2026Q2   | revenue    |   1.053 |
| TOASO    | 2026Q2   | net_income |   1.93  |
| TOASO    | 2026Q2   | ebitda     |   2.004 |

## Cross-check against KAP PDFs (reported, non-derived fields)

Matched 1055 of 1057 values.

| ticker   |   mean |   size |
|:---------|-------:|-------:|
| AKBNK    |  1     |     56 |
| ARCLK    |  1     |     77 |
| ASELS    |  1     |     77 |
| BIMAS    |  1     |     77 |
| CCOLA    |  0.987 |     77 |
| EREGL    |  1     |     77 |
| FROTO    |  1     |     77 |
| MGROS    |  1     |     77 |
| PGSUS    |  1     |     77 |
| TCELL    |  1     |     77 |
| THYAO    |  1     |     77 |
| TOASO    |  0.987 |     77 |
| TTKOM    |  1     |     77 |
| TUPRS    |  1     |     77 |

Unmatched values:

| ticker   | period   | field                 |      value | found   |
|:---------|:---------|:----------------------|-----------:|:--------|
| CCOLA    | 2024Q4   | revenue_ytd_prev      | 145884     | False   |
| TOASO    | 2025Q2   | operating_cf_ytd_prev |      0.701 | False   |

EBITDA (operating profit + depreciation & amortization) and total_debt (borrowings + lease liabilities) are derived and checked by hand, not by text matching.

## Manual review notes

- TOASO 2025Q2: revenue was entered as 130,813.5 / 105,244.6; the KAP report shows Hasilat 95,098.3 + finance-sector revenue 5,180.2 = 100,278.4 (prior 86,601.9). Corrected in commit 0fcf73a. EBITDA (-665.950 + 3,537.256) and the other fields matched.
- TOASO 2025Q2 operating_cf_ytd_prev = 0.701 is correct (701 thousand TRY in the report); the text matcher ignores three-digit numbers.
- CCOLA 2024Q4 revenue_ytd_prev (145,884): the comparative column uses an unmapped PDF font and cannot be text-matched; the 2025Q4 report's restated 2024 figure (180,216) divided by the 2024 actual (137,683) gives 1.309, the common TMS 29 factor, so the series is consistent.
- TOASO 2026 reports restate the 2025 comparatives beyond the CPI factor (revenue x1.05, EBITDA x1.4-2.0, net income x1.9 vs the 2025 reports), most likely because of the 2025 Stellantis Turkiye business combination. Values match the PDFs; growth for TOASO is therefore taken from same-report comparatives only (as designed) and flagged in Scenario 4.
- EREGL and THYAO (USD functional currency), PGSUS (EUR) and AKBNK (BDDK bank) do not apply TMS 29: their comparatives are nominal, so YTD growth mixes real growth with inflation/FX translation. Scenario 4 reports them separately.