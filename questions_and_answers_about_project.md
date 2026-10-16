Questions and Answers About the Project
1. Will the project be completed individually or in groups?

You may complete the project individually or in groups of two.
 
2. Can I use a data source other than Yahoo Finance?

Yes. Yahoo Finance is not mandatory. If index data or historical data are insufficient, you may use another reliable and legally accessible data source.

The important point is to clearly document the data source, date range, any adjustments applied, and how missing data are handled.

Yahoo Finance / yfinance is provided in the project only as an example data source.    
 
3. Is the news and speech layer mandatory? Can I use KAP disclosures?

The news/context layer is part of the project architecture. You may use KAP disclosures for company-specific events, and this is actually a very appropriate source because KAP provides official disclosure timestamps. It is especially useful for financial results, material company events, and disclosure dates.

The speech-to-text component may be implemented on a smaller scale using selected and instructor-approved examples. The main objective is to use textual sources as timestamped contextual evidence, not to replace numerical financial data with text-based information.    
 
4. Companies, except banks, report their annual financial statements under TMS 29 after 2024. Since direct comparisons with earlier periods and with banks may be misleading, should I use only post-TMS 29 periods for quarterly analysis, or should I include earlier periods after adjusting them for inflation in real terms?

TMS stands for Turkish Accounting Standards.

TMS 29 is the accounting standard that governs financial reporting in hyperinflationary economies.

Directly mixing older nominal financial statements with post-TMS 29 inflation-adjusted statements may be misleading. Therefore, for the main analysis, I recommend using post-TMS 29 periods that are internally consistent.

You may use data from 1 January 2025 to November 2026 for your tests.
 
5. Is there a specific model you recommend for the harness experiments?

No specific LLM is mandatory. My recommendation is to keep the same model fixed across the harness experiments and focus the comparison on the system architecture.

Compare the following stages:

Raw LLM → LLM + Tools → Tools + Stateful Harness → + Evidence/Quality Gate → + Memory + Human Review

The objective is not to answer the question, “Which LLM is better?” Instead, the goal is to examine how much more reliable and reproducible the system becomes as tools, state, evidence, verification, and human review are added.
 
