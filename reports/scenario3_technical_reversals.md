# Scenario 3 — Technical Reversal Patterns

Team: Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620

Educational research output; historical evidence only, not investment advice.

## Method

Events from detect_reversal_events; strength = forward return x direction (bearish events succeed when price falls). Events thinned to non-overlapping windows per ticker and type; day-clustered inference; H3.2/H3.3 compare combined conditions against the remaining events of the same type (permutation test). Regimes: XU100 above/below its 50-day SMA; 20-day XU100 volatility above/below its trailing median.



## Train

### Main

| hypothesis   |   horizon | event_type                                                  |    n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   | small_sample   |
|:-------------|----------:|:------------------------------------------------------------|-----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|:---------------|
| H3.1         |         1 | bb_lower_touch                                              |  903 |           310 |  0.003  |   0.0012 |     0.5138 |       0.4813 |        0.5463 |       -0.0018 |         0.0081 |                0.1269 |    0.2147 | False        | False          |
| H3.1         |         3 | bb_lower_touch                                              |  853 |           294 |  0.0002 |   0.0012 |     0.5064 |       0.4729 |        0.5399 |       -0.0088 |         0.0087 |                0.4935 |    0.7311 | False        | False          |
| H3.1         |         5 | bb_lower_touch                                              |  758 |           278 |  0.0002 |   0.0056 |     0.529  |       0.4934 |        0.5643 |       -0.0138 |         0.0123 |                0.4985 |    0.7311 | False        | False          |
| H3.1         |        10 | bb_lower_touch                                              |  640 |           252 |  0.0185 |   0.0195 |     0.5938 |       0.5553 |        0.6311 |        0.0047 |         0.0309 |                0.002  |    0.0044 | True         | False          |
| H3.4         |         3 | bb_middle_test_from_above                                   | 1999 |           693 |  0.0045 |   0.0038 |     0.5353 |       0.5134 |        0.557  |       -0.0001 |         0.0087 |                0.018  |    0.036  | True         | False          |
| H3.4         |         5 | bb_middle_test_from_above                                   | 1649 |           630 |  0.0081 |   0.0073 |     0.5482 |       0.5241 |        0.5721 |        0.0031 |         0.0134 |                0.002  |    0.0044 | True         | False          |
| H3.5         |         1 | bb_upper_touch                                              | 1841 |           715 | -0.005  |  -0.0021 |     0.4644 |       0.4417 |        0.4873 |       -0.0068 |        -0.0034 |                1      |    1      | False        | False          |
| H3.5         |         3 | bb_upper_touch                                              | 1705 |           698 | -0.0114 |  -0.0064 |     0.4293 |       0.406  |        0.453  |       -0.0146 |        -0.0081 |                1      |    1      | False        | False          |
| H3.5         |         5 | bb_upper_touch                                              | 1491 |           657 | -0.0195 |  -0.0119 |     0.3997 |       0.3752 |        0.4248 |       -0.0238 |        -0.0153 |                1      |    1      | False        | False          |
| H3.5         |        10 | bb_upper_touch                                              | 1137 |           584 | -0.0355 |  -0.0249 |     0.3861 |       0.3582 |        0.4147 |       -0.0432 |        -0.0282 |                1      |    1      | False        | False          |
| H3.6a        |         5 | rsi_local_trough                                            |  417 |           165 |  0.0133 |   0.0092 |     0.5492 |       0.5012 |        0.5963 |       -0.0017 |         0.0278 |                0.037  |    0.0678 | True         | False          |
| H3.6b        |         5 | rsi_local_peak                                              | 1346 |           535 | -0.017  |  -0.0148 |     0.39   |       0.3643 |        0.4164 |       -0.0224 |        -0.0116 |                1      |    1      | False        | False          |
| H3.7         |         5 | st_flip_bullish                                             |  376 |           251 |  0.024  |   0.0146 |     0.6144 |       0.5642 |        0.6622 |        0.0155 |         0.0327 |                0.001  |    0.0027 | True         | False          |
| H3.7         |        10 | st_flip_bullish                                             |  376 |           251 |  0.0339 |   0.0247 |     0.625  |       0.575  |        0.6724 |        0.0207 |         0.0474 |                0.001  |    0.0027 | True         | False          |
| H3.8         |         5 | kama_cross_up                                               | 1590 |           616 |  0.0129 |   0.007  |     0.5509 |       0.5264 |        0.5752 |        0.0082 |         0.0175 |                0.001  |    0.0027 | True         | False          |
| H3.8         |        10 | kama_cross_up                                               | 1275 |           564 |  0.0245 |   0.0125 |     0.5663 |       0.5389 |        0.5932 |        0.0163 |         0.0322 |                0.001  |    0.0027 | True         | False          |
| H3.9         |         5 | ichimoku_breakout_up                                        |  568 |           343 |  0.0161 |   0.0082 |     0.5669 |       0.5258 |        0.6071 |        0.009  |         0.0235 |                0.001  |    0.0027 | True         | False          |
| H3.9         |        10 | ichimoku_breakout_up                                        |  483 |           310 |  0.0297 |   0.019  |     0.5983 |       0.554  |        0.6411 |        0.0179 |         0.042  |                0.001  |    0.0027 | True         | False          |
| H3.10        |         3 | support_touch                                               | 2126 |           794 |  0.0071 |   0.0046 |     0.5428 |       0.5216 |        0.5639 |        0.0041 |         0.0104 |                0.001  |    0.0027 | True         | False          |
| H3.10        |         5 | support_touch                                               | 1676 |           728 |  0.0133 |   0.0086 |     0.5656 |       0.5418 |        0.5892 |        0.0092 |         0.0176 |                0.001  |    0.0027 | True         | False          |
| H3.2         |         5 | bb_lower_touch+rsi_local_trough+volume_high+kama_flattening |    8 |             8 | -0.0272 |  -0.012  |     0.375  |       0.1368 |        0.6943 |       -0.0901 |         0.0265 |                0.8546 |    1      | False        | True           |
| H3.3         |         5 | bb_lower_touch+supertrend_bearish+below_cloud               |  299 |           144 |  0.0035 |   0.0086 |     0.5418 |       0.4852 |        0.5974 |       -0.0082 |         0.0151 |                0.8196 |    1      | False        | False          |

### Band Summary

| event_type                    | direction   |   horizon |   raw_events |   events |   bounces |   failures |   bounce_rate |   mean_strength |   median_strength |   mean_mfe |   mean_mae |
|:------------------------------|:------------|----------:|-------------:|---------:|----------:|-----------:|--------------:|----------------:|------------------:|-----------:|-----------:|
| bb_lower_touch                | bullish     |         1 |          903 |      903 |       464 |        439 |        0.5138 |          0.003  |            0.0012 |     0.0243 |    -0.0223 |
| bb_lower_touch                | bullish     |         3 |          903 |      853 |       432 |        421 |        0.5064 |          0.0002 |            0.0012 |     0.0437 |    -0.0424 |
| bb_lower_touch                | bullish     |         5 |          903 |      758 |       401 |        357 |        0.529  |          0.0002 |            0.0056 |     0.0543 |    -0.0538 |
| bb_lower_touch                | bullish     |        10 |          903 |      640 |       380 |        260 |        0.5938 |          0.0185 |            0.0195 |     0.084  |    -0.0704 |
| bb_middle_test_from_above     | bullish     |         1 |         2891 |     2891 |      1463 |       1428 |        0.5061 |          0.0009 |            0.0008 |     0.0217 |    -0.0181 |
| bb_middle_test_from_above     | bullish     |         3 |         2891 |     1999 |      1070 |        929 |        0.5353 |          0.0045 |            0.0038 |     0.0413 |    -0.0342 |
| bb_middle_test_from_above     | bullish     |         5 |         2891 |     1649 |       904 |        745 |        0.5482 |          0.0081 |            0.0073 |     0.0549 |    -0.0433 |
| bb_middle_test_from_above     | bullish     |        10 |         2891 |     1266 |       728 |        538 |        0.575  |          0.0208 |            0.0161 |     0.0858 |    -0.0622 |
| bb_middle_test_from_below     | bearish     |         1 |         3157 |     3157 |      1489 |       1668 |        0.4717 |         -0.0021 |           -0.0005 |     0.015  |    -0.0221 |
| bb_middle_test_from_below     | bearish     |         3 |         3157 |     2080 |       966 |       1114 |        0.4644 |         -0.0079 |           -0.0033 |     0.0296 |    -0.0424 |
| bb_middle_test_from_below     | bearish     |         5 |         3157 |     1664 |       743 |        921 |        0.4465 |         -0.0124 |           -0.0064 |     0.0381 |    -0.0577 |
| bb_middle_test_from_below     | bearish     |        10 |         3157 |     1237 |       490 |        747 |        0.3961 |         -0.0289 |           -0.0203 |     0.0531 |    -0.0904 |
| bb_upper_touch                | bearish     |         1 |         1841 |     1841 |       855 |        986 |        0.4644 |         -0.005  |           -0.0021 |     0.0159 |    -0.0276 |
| bb_upper_touch                | bearish     |         3 |         1841 |     1705 |       732 |        973 |        0.4293 |         -0.0114 |           -0.0064 |     0.0291 |    -0.0498 |
| bb_upper_touch                | bearish     |         5 |         1841 |     1491 |       596 |        895 |        0.3997 |         -0.0195 |           -0.0119 |     0.0376 |    -0.0668 |
| bb_upper_touch                | bearish     |        10 |         1841 |     1137 |       439 |        698 |        0.3861 |         -0.0355 |           -0.0249 |     0.0518 |    -0.1024 |
| ichimoku_breakout_down        | bearish     |         1 |          541 |      541 |       248 |        293 |        0.4584 |         -0.0038 |           -0.0016 |     0.0169 |    -0.0216 |
| ichimoku_breakout_down        | bearish     |         3 |          541 |      499 |       240 |        259 |        0.481  |         -0.0063 |           -0.0016 |     0.0301 |    -0.0403 |
| ichimoku_breakout_down        | bearish     |         5 |          541 |      443 |       191 |        252 |        0.4312 |         -0.0107 |           -0.0063 |     0.039  |    -0.0525 |
| ichimoku_breakout_down        | bearish     |        10 |          541 |      372 |       156 |        216 |        0.4194 |         -0.0209 |           -0.0151 |     0.0568 |    -0.0808 |
| ichimoku_breakout_up          | bullish     |         1 |          675 |      675 |       318 |        357 |        0.4711 |          0.0011 |           -0.0006 |     0.0236 |    -0.0162 |
| ichimoku_breakout_up          | bullish     |         3 |          675 |      632 |       337 |        295 |        0.5332 |          0.0088 |            0.0037 |     0.043  |    -0.0283 |
| ichimoku_breakout_up          | bullish     |         5 |          675 |      568 |       322 |        246 |        0.5669 |          0.0161 |            0.0082 |     0.0602 |    -0.0347 |
| ichimoku_breakout_up          | bullish     |        10 |          675 |      483 |       289 |        194 |        0.5983 |          0.0297 |            0.019  |     0.0927 |    -0.0491 |
| ichimoku_reentry              | neutral     |         1 |         1056 |     1056 |       561 |        495 |        0.5312 |          0.0027 |            0.0019 |     0.0223 |    -0.0164 |
| ichimoku_reentry              | neutral     |         3 |         1056 |      959 |       520 |        439 |        0.5422 |          0.0079 |            0.0049 |     0.0414 |    -0.0296 |
| ichimoku_reentry              | neutral     |         5 |         1056 |      828 |       468 |        360 |        0.5652 |          0.0151 |            0.0087 |     0.0554 |    -0.0365 |
| ichimoku_reentry              | neutral     |        10 |         1056 |      644 |       385 |        259 |        0.5978 |          0.0264 |            0.0179 |     0.0862 |    -0.0519 |
| ichimoku_rejection_from_above | bullish     |         1 |          524 |      524 |       270 |        254 |        0.5153 |          0.0027 |            0.0013 |     0.0218 |    -0.0161 |
| ichimoku_rejection_from_above | bullish     |         3 |          524 |      396 |       206 |        190 |        0.5202 |          0.0037 |            0.0014 |     0.0415 |    -0.0318 |
| ichimoku_rejection_from_above | bullish     |         5 |          524 |      365 |       195 |        170 |        0.5342 |          0.0099 |            0.0057 |     0.0555 |    -0.0415 |
| ichimoku_rejection_from_above | bullish     |        10 |          524 |      322 |       185 |        137 |        0.5745 |          0.0259 |            0.0145 |     0.0838 |    -0.0554 |
| ichimoku_rejection_from_below | bearish     |         1 |          473 |      473 |       223 |        250 |        0.4715 |         -0.0023 |           -0.0005 |     0.0126 |    -0.0196 |
| ichimoku_rejection_from_below | bearish     |         3 |          473 |      327 |       150 |        177 |        0.4587 |         -0.0069 |           -0.0025 |     0.0254 |    -0.0373 |
| ichimoku_rejection_from_below | bearish     |         5 |          473 |      294 |       126 |        168 |        0.4286 |         -0.015  |           -0.0093 |     0.0338 |    -0.0542 |
| ichimoku_rejection_from_below | bearish     |        10 |          473 |      261 |       106 |        155 |        0.4061 |         -0.0281 |           -0.0192 |     0.0458 |    -0.0822 |
| kama_cross_down               | bearish     |         1 |         1939 |     1939 |       898 |       1041 |        0.4631 |         -0.0009 |           -0.0015 |     0.0202 |    -0.0212 |
| kama_cross_down               | bearish     |         3 |         1939 |     1785 |       835 |        950 |        0.4678 |         -0.0043 |           -0.0027 |     0.036  |    -0.0407 |
| kama_cross_down               | bearish     |         5 |         1939 |     1570 |       731 |        839 |        0.4656 |         -0.0058 |           -0.0032 |     0.047  |    -0.0549 |
| kama_cross_down               | bearish     |        10 |         1939 |     1272 |       551 |        721 |        0.4332 |         -0.019  |           -0.0139 |     0.0636 |    -0.0844 |
| kama_cross_up                 | bullish     |         1 |         1949 |     1949 |       930 |       1019 |        0.4772 |          0.0018 |           -0.0006 |     0.0236 |    -0.0156 |
| kama_cross_up                 | bullish     |         3 |         1949 |     1809 |       944 |        865 |        0.5218 |          0.0069 |            0.0028 |     0.0438 |    -0.029  |
| kama_cross_up                 | bullish     |         5 |         1949 |     1590 |       876 |        714 |        0.5509 |          0.0129 |            0.007  |     0.0593 |    -0.0382 |
| kama_cross_up                 | bullish     |        10 |         1949 |     1275 |       722 |        553 |        0.5663 |          0.0245 |            0.0125 |     0.09   |    -0.0546 |
| kama_flattening_after_fall    | bullish     |         1 |          554 |      554 |       289 |        265 |        0.5217 |          0.005  |            0.0014 |     0.0256 |    -0.0139 |
| kama_flattening_after_fall    | bullish     |         3 |          554 |      545 |       295 |        250 |        0.5413 |          0.011  |            0.0058 |     0.0459 |    -0.0282 |
| kama_flattening_after_fall    | bullish     |         5 |          554 |      538 |       310 |        228 |        0.5762 |          0.0195 |            0.0095 |     0.0623 |    -0.0349 |
| kama_flattening_after_fall    | bullish     |        10 |          554 |      520 |       314 |        206 |        0.6038 |          0.0298 |            0.0216 |     0.0919 |    -0.0504 |
| kama_slope_to_falling         | bearish     |         1 |          561 |      561 |       262 |        299 |        0.467  |         -0.0022 |           -0.0021 |     0.0232 |    -0.0236 |
| kama_slope_to_falling         | bearish     |         3 |          561 |      553 |       249 |        304 |        0.4503 |         -0.0045 |           -0.0059 |     0.0414 |    -0.044  |
| kama_slope_to_falling         | bearish     |         5 |          561 |      544 |       227 |        317 |        0.4173 |         -0.0095 |           -0.0105 |     0.052  |    -0.0593 |
| kama_slope_to_falling         | bearish     |        10 |          561 |      521 |       208 |        313 |        0.3992 |         -0.0314 |           -0.0208 |     0.0682 |    -0.0951 |
| kama_slope_to_rising          | bullish     |         1 |          872 |      872 |       424 |        448 |        0.4862 |          0.003  |            0      |     0.0258 |    -0.016  |
| kama_slope_to_rising          | bullish     |         3 |          872 |      864 |       463 |        401 |        0.5359 |          0.0095 |            0.004  |     0.047  |    -0.0284 |
| kama_slope_to_rising          | bullish     |         5 |          872 |      853 |       506 |        347 |        0.5932 |          0.0178 |            0.0105 |     0.0645 |    -0.0368 |
| kama_slope_to_rising          | bullish     |        10 |          872 |      807 |       492 |        315 |        0.6097 |          0.0316 |            0.0269 |     0.0995 |    -0.0526 |
| resistance_touch              | bearish     |         1 |         2290 |     2290 |      1029 |       1261 |        0.4493 |         -0.0031 |           -0.0019 |     0.0161 |    -0.0221 |
| resistance_touch              | bearish     |         3 |         2290 |     2005 |       864 |       1141 |        0.4309 |         -0.0084 |           -0.0062 |     0.0286 |    -0.0413 |
| resistance_touch              | bearish     |         5 |         2290 |     1608 |       664 |        944 |        0.4129 |         -0.0143 |           -0.0107 |     0.037  |    -0.0562 |
| resistance_touch              | bearish     |        10 |         2290 |     1119 |       435 |        684 |        0.3887 |         -0.0256 |           -0.0181 |     0.0511 |    -0.0838 |
| rsi_local_peak                | bearish     |         1 |         1683 |     1683 |       749 |        934 |        0.445  |         -0.0036 |           -0.0024 |     0.0173 |    -0.0246 |
| rsi_local_peak                | bearish     |         3 |         1683 |     1590 |       655 |        935 |        0.4119 |         -0.0116 |           -0.0079 |     0.0318 |    -0.0478 |
| rsi_local_peak                | bearish     |         5 |         1683 |     1346 |       525 |        821 |        0.39   |         -0.017  |           -0.0148 |     0.0403 |    -0.0659 |
| rsi_local_peak                | bearish     |        10 |         1683 |      947 |       344 |        603 |        0.3633 |         -0.0364 |           -0.0269 |     0.0558 |    -0.1035 |
| rsi_local_trough              | bullish     |         1 |          508 |      508 |       247 |        261 |        0.4862 |         -0.001  |            0      |     0.0214 |    -0.0204 |
| rsi_local_trough              | bullish     |         3 |          508 |      482 |       252 |        230 |        0.5228 |          0.0046 |            0.0027 |     0.0419 |    -0.0382 |
| rsi_local_trough              | bullish     |         5 |          508 |      417 |       229 |        188 |        0.5492 |          0.0133 |            0.0092 |     0.0606 |    -0.0481 |
| rsi_local_trough              | bullish     |        10 |          508 |      335 |       206 |        129 |        0.6149 |          0.0306 |            0.0206 |     0.0928 |    -0.0615 |
| st_flip_bearish               | bearish     |         1 |          399 |      399 |       188 |        211 |        0.4712 |         -0.0015 |           -0.0019 |     0.0274 |    -0.0264 |
| st_flip_bearish               | bearish     |         3 |          399 |      399 |       179 |        220 |        0.4486 |         -0.0105 |           -0.0081 |     0.0446 |    -0.0494 |
| st_flip_bearish               | bearish     |         5 |          399 |      399 |       162 |        237 |        0.406  |         -0.0164 |           -0.0169 |     0.0532 |    -0.0649 |
| st_flip_bearish               | bearish     |        10 |          399 |      398 |       145 |        253 |        0.3643 |         -0.0295 |           -0.0229 |     0.0718 |    -0.0958 |
| st_flip_bullish               | bullish     |         1 |          376 |      376 |       192 |        184 |        0.5106 |          0.0045 |            0.0009 |     0.0282 |    -0.0161 |
| st_flip_bullish               | bullish     |         3 |          376 |      376 |       218 |        158 |        0.5798 |          0.0148 |            0.0088 |     0.052  |    -0.027  |
| st_flip_bullish               | bullish     |         5 |          376 |      376 |       231 |        145 |        0.6144 |          0.024  |            0.0146 |     0.0695 |    -0.0333 |
| st_flip_bullish               | bullish     |        10 |          376 |      376 |       235 |        141 |        0.625  |          0.0339 |            0.0247 |     0.1028 |    -0.048  |
| support_touch                 | bullish     |         1 |         2463 |     2463 |      1204 |       1259 |        0.4888 |          0.0021 |            0      |     0.022  |    -0.0152 |
| support_touch                 | bullish     |         3 |         2463 |     2126 |      1154 |        972 |        0.5428 |          0.0071 |            0.0046 |     0.0413 |    -0.0284 |
| support_touch                 | bullish     |         5 |         2463 |     1676 |       948 |        728 |        0.5656 |          0.0133 |            0.0086 |     0.0551 |    -0.0364 |
| support_touch                 | bullish     |        10 |         2463 |     1156 |       709 |        447 |        0.6133 |          0.0297 |            0.0238 |     0.0871 |    -0.0505 |

### Single Vs Combined

| variant        | conditions                                   |   n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   p_ttest |   p_binom | small_sample   |
|:---------------|:---------------------------------------------|----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|----------:|:---------------|
| single         |                                              | 758 |           278 |  0.0002 |   0.0056 |     0.529  |       0.4934 |        0.5643 |       -0.0137 |         0.0121 |                0.507  |    0.4688 |    0.0591 | False          |
| combined       | rsi_local_trough+volume_high+kama_flattening |   8 |             8 | -0.0272 |  -0.012  |     0.375  |       0.1368 |        0.6943 |       -0.0901 |         0.0265 |                0.8104 |    0.7751 |    0.8555 | True           |
| single_without | rsi_local_trough+volume_high+kama_flattening | 750 |           277 |  0.0005 |   0.0056 |     0.5307 |       0.4949 |        0.5661 |       -0.0137 |         0.012  |                0.489  |    0.4264 |    0.0501 | False          |

### Regime Breakdown

| event_type                    | regime_type   | regime   |   events |   bounce_rate |   mean_strength |
|:------------------------------|:--------------|:---------|---------:|--------------:|----------------:|
| bb_lower_touch                | market_trend  | falling  |      405 |        0.6    |          0.0106 |
| bb_lower_touch                | market_trend  | rising   |      315 |        0.4889 |          0.0005 |
| bb_middle_test_from_above     | market_trend  | falling  |      540 |        0.5667 |          0.0097 |
| bb_middle_test_from_above     | market_trend  | rising   |     1123 |        0.545  |          0.0089 |
| bb_middle_test_from_below     | market_trend  | falling  |      655 |        0.4565 |         -0.0101 |
| bb_middle_test_from_below     | market_trend  | rising   |     1013 |        0.4215 |         -0.0167 |
| bb_upper_touch                | market_trend  | falling  |      276 |        0.4275 |         -0.0156 |
| bb_upper_touch                | market_trend  | rising   |     1201 |        0.383  |         -0.0219 |
| ichimoku_breakout_down        | market_trend  | falling  |      259 |        0.39   |         -0.0178 |
| ichimoku_breakout_down        | market_trend  | rising   |      194 |        0.4948 |          0.0002 |
| ichimoku_breakout_up          | market_trend  | falling  |      211 |        0.5071 |          0.0092 |
| ichimoku_breakout_up          | market_trend  | rising   |      372 |        0.6075 |          0.0203 |
| ichimoku_reentry              | market_trend  | falling  |      343 |        0.586  |          0.0174 |
| ichimoku_reentry              | market_trend  | rising   |      502 |        0.5498 |          0.0131 |
| ichimoku_rejection_from_above | market_trend  | falling  |      120 |        0.5333 |          0.0102 |
| ichimoku_rejection_from_above | market_trend  | rising   |      252 |        0.5397 |          0.0103 |
| ichimoku_rejection_from_below | market_trend  | falling  |      155 |        0.4452 |         -0.0114 |
| ichimoku_rejection_from_below | market_trend  | rising   |      151 |        0.3974 |         -0.0197 |
| kama_cross_down               | market_trend  | falling  |      482 |        0.4419 |         -0.0094 |
| kama_cross_down               | market_trend  | rising   |     1021 |        0.474  |         -0.006  |
| kama_cross_up                 | market_trend  | falling  |      511 |        0.5225 |          0.0093 |
| kama_cross_up                 | market_trend  | rising   |     1014 |        0.5858 |          0.0181 |
| kama_flattening_after_fall    | market_trend  | falling  |      274 |        0.5547 |          0.0166 |
| kama_flattening_after_fall    | market_trend  | rising   |      245 |        0.6245 |          0.0273 |
| kama_slope_to_falling         | market_trend  | falling  |      304 |        0.4079 |         -0.0113 |
| kama_slope_to_falling         | market_trend  | rising   |      209 |        0.3923 |         -0.0157 |
| kama_slope_to_rising          | market_trend  | falling  |      134 |        0.5896 |          0.0125 |
| kama_slope_to_rising          | market_trend  | rising   |      704 |        0.6009 |          0.02   |
| resistance_touch              | market_trend  | falling  |      667 |        0.4258 |         -0.0108 |
| resistance_touch              | market_trend  | rising   |      969 |        0.4045 |         -0.0177 |
| rsi_local_peak                | market_trend  | falling  |      113 |        0.3982 |         -0.0074 |
| rsi_local_peak                | market_trend  | rising   |     1206 |        0.3823 |         -0.019  |
| rsi_local_trough              | market_trend  | falling  |      319 |        0.5486 |          0.0152 |
| rsi_local_trough              | market_trend  | rising   |       81 |        0.6296 |          0.0247 |
| st_flip_bearish               | market_trend  | falling  |      170 |        0.3353 |         -0.0292 |
| st_flip_bearish               | market_trend  | rising   |      195 |        0.4359 |         -0.0115 |
| st_flip_bullish               | market_trend  | falling  |      110 |        0.6    |          0.0212 |
| st_flip_bullish               | market_trend  | rising   |      259 |        0.6293 |          0.0268 |
| support_touch                 | market_trend  | falling  |      638 |        0.5627 |          0.0107 |
| support_touch                 | market_trend  | rising   |     1077 |        0.5812 |          0.0167 |
| bb_lower_touch                | market_vol    | high_vol |      400 |        0.59   |          0.0142 |
| bb_lower_touch                | market_vol    | low_vol  |      280 |        0.4929 |         -0.003  |
| bb_middle_test_from_above     | market_vol    | high_vol |      905 |        0.5249 |          0.0072 |
| bb_middle_test_from_above     | market_vol    | low_vol  |      726 |        0.573  |          0.0107 |
| bb_middle_test_from_below     | market_vol    | high_vol |      950 |        0.4253 |         -0.0168 |
| bb_middle_test_from_below     | market_vol    | low_vol  |      657 |        0.4688 |         -0.0087 |
| bb_upper_touch                | market_vol    | high_vol |      683 |        0.4012 |         -0.0208 |
| bb_upper_touch                | market_vol    | low_vol  |      765 |        0.3908 |         -0.0197 |
| ichimoku_breakout_down        | market_vol    | high_vol |      267 |        0.4045 |         -0.0175 |
| ichimoku_breakout_down        | market_vol    | low_vol  |      182 |        0.4835 |          0.0009 |
| ichimoku_breakout_up          | market_vol    | high_vol |      334 |        0.5509 |          0.0194 |
| ichimoku_breakout_up          | market_vol    | low_vol  |      241 |        0.5934 |          0.0116 |
| ichimoku_reentry              | market_vol    | high_vol |      504 |        0.5813 |          0.0187 |
| ichimoku_reentry              | market_vol    | low_vol  |      338 |        0.5385 |          0.008  |
| ichimoku_rejection_from_above | market_vol    | high_vol |      228 |        0.5482 |          0.011  |
| ichimoku_rejection_from_above | market_vol    | low_vol  |      141 |        0.5106 |          0.0074 |
| ichimoku_rejection_from_below | market_vol    | high_vol |      166 |        0.3855 |         -0.0191 |
| ichimoku_rejection_from_below | market_vol    | low_vol  |      135 |        0.4815 |         -0.009  |
| kama_cross_down               | market_vol    | high_vol |      835 |        0.4994 |         -0.0027 |
| kama_cross_down               | market_vol    | low_vol  |      651 |        0.4301 |         -0.011  |
| kama_cross_up                 | market_vol    | high_vol |      862 |        0.565  |          0.0163 |
| kama_cross_up                 | market_vol    | low_vol  |      603 |        0.5705 |          0.014  |
| kama_flattening_after_fall    | market_vol    | high_vol |      349 |        0.6103 |          0.027  |
| kama_flattening_after_fall    | market_vol    | low_vol  |      141 |        0.5177 |          0.0094 |
| kama_slope_to_falling         | market_vol    | high_vol |      315 |        0.3302 |         -0.0264 |
| kama_slope_to_falling         | market_vol    | low_vol  |      180 |        0.5111 |          0.0068 |
| kama_slope_to_rising          | market_vol    | high_vol |      416 |        0.601  |          0.0187 |
| kama_slope_to_rising          | market_vol    | low_vol  |      401 |        0.591  |          0.0161 |
| resistance_touch              | market_vol    | high_vol |      818 |        0.4169 |         -0.018  |
| resistance_touch              | market_vol    | low_vol  |      786 |        0.4122 |         -0.0113 |
| rsi_local_peak                | market_vol    | high_vol |      614 |        0.3941 |         -0.0149 |
| rsi_local_peak                | market_vol    | low_vol  |      732 |        0.3811 |         -0.0199 |
| rsi_local_trough              | market_vol    | high_vol |      211 |        0.6161 |          0.0246 |
| rsi_local_trough              | market_vol    | low_vol  |      134 |        0.4925 |          0.0036 |
| st_flip_bearish               | market_vol    | high_vol |      234 |        0.3932 |         -0.021  |
| st_flip_bearish               | market_vol    | low_vol  |      130 |        0.3846 |         -0.0165 |
| st_flip_bullish               | market_vol    | high_vol |      227 |        0.6167 |          0.0293 |
| st_flip_bullish               | market_vol    | low_vol  |      122 |        0.6557 |          0.0195 |
| support_touch                 | market_vol    | high_vol |      887 |        0.5784 |          0.0172 |
| support_touch                 | market_vol    | low_vol  |      814 |        0.5627 |          0.0112 |

## Validation

### Main

| hypothesis   |   horizon | event_type                                                  |   n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   | small_sample   |
|:-------------|----------:|:------------------------------------------------------------|----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|:---------------|
| H3.1         |         1 | bb_lower_touch                                              | 233 |            98 | -0.0008 |  -0.0004 |     0.485  |       0.4216 |        0.5489 |       -0.006  |         0.0042 |                0.6384 |    0.8777 | False        | False          |
| H3.1         |         3 | bb_lower_touch                                              | 222 |            94 |  0.0085 |   0.0073 |     0.5721 |       0.5063 |        0.6354 |       -0.0022 |         0.0168 |                0.025  |    0.0916 | True         | False          |
| H3.1         |         5 | bb_lower_touch                                              | 197 |            85 |  0.0041 |   0.0024 |     0.5279 |       0.4583 |        0.5964 |       -0.0086 |         0.016  |                0.2627 |    0.3853 | False        | False          |
| H3.1         |        10 | bb_lower_touch                                              | 169 |            77 |  0.013  |   0.0126 |     0.5621 |       0.4868 |        0.6347 |       -0.0043 |         0.0286 |                0.05   |    0.1099 | False        | False          |
| H3.4         |         3 | bb_middle_test_from_above                                   | 513 |           185 |  0.0046 |   0.0026 |     0.5302 |       0.487  |        0.573  |       -0.0014 |         0.0107 |                0.0659 |    0.1319 | False        | False          |
| H3.4         |         5 | bb_middle_test_from_above                                   | 437 |           176 |  0.007  |   0.0043 |     0.5263 |       0.4795 |        0.5727 |       -0.0008 |         0.0147 |                0.037  |    0.0952 | True         | False          |
| H3.5         |         1 | bb_upper_touch                                              | 460 |           184 | -0.004  |  -0.0023 |     0.4435 |       0.3987 |        0.4892 |       -0.0068 |        -0.0011 |                0.998  |    1      | False        | False          |
| H3.5         |         3 | bb_upper_touch                                              | 437 |           179 | -0.0058 |  -0.0047 |     0.4554 |       0.4093 |        0.5023 |       -0.0106 |        -0.0011 |                0.992  |    1      | False        | False          |
| H3.5         |         5 | bb_upper_touch                                              | 385 |           171 | -0.012  |  -0.0112 |     0.4026 |       0.3548 |        0.4523 |       -0.018  |        -0.0056 |                0.999  |    1      | False        | False          |
| H3.5         |        10 | bb_upper_touch                                              | 290 |           145 | -0.0233 |  -0.0235 |     0.369  |       0.3155 |        0.4259 |       -0.0341 |        -0.0119 |                1      |    1      | False        | False          |
| H3.6a        |         5 | rsi_local_trough                                            | 138 |            54 |  0.011  |   0.0099 |     0.5797 |       0.4963 |        0.6588 |       -0.0018 |         0.0227 |                0.039  |    0.0952 | True         | False          |
| H3.6b        |         5 | rsi_local_peak                                              | 306 |           132 | -0.0116 |  -0.0168 |     0.4085 |       0.3549 |        0.4644 |       -0.0197 |        -0.0037 |                1      |    1      | False        | False          |
| H3.7         |         5 | st_flip_bullish                                             | 107 |            71 |  0.004  |   0.0059 |     0.5421 |       0.4478 |        0.6334 |       -0.0074 |         0.0158 |                0.2448 |    0.3853 | False        | False          |
| H3.7         |        10 | st_flip_bullish                                             | 107 |            71 |  0.0226 |   0.0317 |     0.6449 |       0.5506 |        0.7291 |        0.0055 |         0.0375 |                0.002  |    0.044  | True         | False          |
| H3.8         |         5 | kama_cross_up                                               | 416 |           149 |  0.0085 |   0.0062 |     0.5481 |       0.5    |        0.5952 |        0.0009 |         0.0167 |                0.022  |    0.0916 | True         | False          |
| H3.8         |        10 | kama_cross_up                                               | 331 |           143 |  0.0098 |   0.0117 |     0.568  |       0.5141 |        0.6203 |       -0.001  |         0.0205 |                0.033  |    0.0952 | True         | False          |
| H3.9         |         5 | ichimoku_breakout_up                                        | 156 |            96 |  0.0066 |   0.0028 |     0.5256 |       0.4476 |        0.6024 |       -0.0024 |         0.016  |                0.1089 |    0.1996 | False        | False          |
| H3.9         |        10 | ichimoku_breakout_up                                        | 132 |            85 |  0.0186 |   0.0156 |     0.5909 |       0.5056 |        0.6711 |        0.0028 |         0.0341 |                0.009  |    0.0549 | True         | False          |
| H3.10        |         3 | support_touch                                               | 735 |           227 |  0.0069 |   0.0056 |     0.5524 |       0.5163 |        0.588  |        0.0017 |         0.0118 |                0.005  |    0.0549 | True         | False          |
| H3.10        |         5 | support_touch                                               | 577 |           213 |  0.0081 |   0.0084 |     0.5598 |       0.519  |        0.5998 |        0.0019 |         0.0147 |                0.01   |    0.0549 | True         | False          |
| H3.2         |         5 | bb_lower_touch+rsi_local_trough+volume_high+kama_flattening |   8 |             6 |  0.0181 |   0.0405 |     0.625  |       0.3057 |        0.8632 |       -0.0256 |         0.0638 |                0.2504 |    0.3853 | False        | True           |
| H3.3         |         5 | bb_lower_touch+supertrend_bearish+below_cloud               | 111 |            52 |  0.0149 |   0.0143 |     0.6216 |       0.5288 |        0.7063 |       -0.0032 |         0.0286 |                0.9985 |    1      | False        | False          |

### Band Summary

| event_type                    | direction   |   horizon |   raw_events |   events |   bounces |   failures |   bounce_rate |   mean_strength |   median_strength |   mean_mfe |   mean_mae |
|:------------------------------|:------------|----------:|-------------:|---------:|----------:|-----------:|--------------:|----------------:|------------------:|-----------:|-----------:|
| bb_lower_touch                | bullish     |         1 |          233 |      233 |       113 |        120 |        0.485  |         -0.0008 |           -0.0004 |     0.0215 |    -0.0171 |
| bb_lower_touch                | bullish     |         3 |          233 |      222 |       127 |         95 |        0.5721 |          0.0085 |            0.0073 |     0.0393 |    -0.0287 |
| bb_lower_touch                | bullish     |         5 |          233 |      197 |       104 |         93 |        0.5279 |          0.0041 |            0.0024 |     0.0525 |    -0.0378 |
| bb_lower_touch                | bullish     |        10 |          233 |      169 |        95 |         74 |        0.5621 |          0.013  |            0.0126 |     0.0718 |    -0.0499 |
| bb_middle_test_from_above     | bullish     |         1 |          713 |      713 |       334 |        379 |        0.4684 |         -0.0011 |           -0.0015 |     0.0184 |    -0.0161 |
| bb_middle_test_from_above     | bullish     |         3 |          713 |      513 |       272 |        241 |        0.5302 |          0.0046 |            0.0026 |     0.036  |    -0.0293 |
| bb_middle_test_from_above     | bullish     |         5 |          713 |      437 |       230 |        207 |        0.5263 |          0.007  |            0.0043 |     0.0497 |    -0.0375 |
| bb_middle_test_from_above     | bullish     |        10 |          713 |      337 |       198 |        139 |        0.5875 |          0.019  |            0.0175 |     0.0735 |    -0.0529 |
| bb_middle_test_from_below     | bearish     |         1 |          817 |      817 |       383 |        434 |        0.4688 |         -0.0019 |           -0.0023 |     0.0143 |    -0.0198 |
| bb_middle_test_from_below     | bearish     |         3 |          817 |      537 |       259 |        278 |        0.4823 |         -0.004  |           -0.0017 |     0.0276 |    -0.0375 |
| bb_middle_test_from_below     | bearish     |         5 |          817 |      452 |       221 |        231 |        0.4889 |         -0.004  |           -0.0015 |     0.0367 |    -0.0481 |
| bb_middle_test_from_below     | bearish     |        10 |          817 |      321 |       141 |        180 |        0.4393 |         -0.0107 |           -0.0109 |     0.0532 |    -0.068  |
| bb_upper_touch                | bearish     |         1 |          460 |      460 |       204 |        256 |        0.4435 |         -0.004  |           -0.0023 |     0.0146 |    -0.024  |
| bb_upper_touch                | bearish     |         3 |          460 |      437 |       199 |        238 |        0.4554 |         -0.0058 |           -0.0047 |     0.0264 |    -0.0398 |
| bb_upper_touch                | bearish     |         5 |          460 |      385 |       155 |        230 |        0.4026 |         -0.012  |           -0.0112 |     0.032  |    -0.0514 |
| bb_upper_touch                | bearish     |        10 |          460 |      290 |       107 |        183 |        0.369  |         -0.0233 |           -0.0235 |     0.0464 |    -0.0762 |
| ichimoku_breakout_down        | bearish     |         1 |          157 |      157 |        86 |         71 |        0.5478 |          0.0031 |            0.0036 |     0.0169 |    -0.0182 |
| ichimoku_breakout_down        | bearish     |         3 |          157 |      151 |        64 |         87 |        0.4238 |         -0.0081 |           -0.0049 |     0.03   |    -0.0398 |
| ichimoku_breakout_down        | bearish     |         5 |          157 |      136 |        60 |         76 |        0.4412 |         -0.0076 |           -0.0044 |     0.0392 |    -0.0513 |
| ichimoku_breakout_down        | bearish     |        10 |          157 |      114 |        46 |         68 |        0.4035 |         -0.0143 |           -0.0168 |     0.0512 |    -0.0744 |
| ichimoku_breakout_up          | bullish     |         1 |          180 |      180 |        98 |         82 |        0.5444 |          0.0049 |            0.0038 |     0.0229 |    -0.0126 |
| ichimoku_breakout_up          | bullish     |         3 |          180 |      168 |        92 |         76 |        0.5476 |          0.0041 |            0.0064 |     0.0385 |    -0.0257 |
| ichimoku_breakout_up          | bullish     |         5 |          180 |      156 |        82 |         74 |        0.5256 |          0.0066 |            0.0028 |     0.0486 |    -0.0348 |
| ichimoku_breakout_up          | bullish     |        10 |          180 |      132 |        78 |         54 |        0.5909 |          0.0186 |            0.0156 |     0.0747 |    -0.0492 |
| ichimoku_reentry              | neutral     |         1 |          287 |      287 |       152 |        135 |        0.5296 |          0.0035 |            0.0026 |     0.0228 |    -0.0132 |
| ichimoku_reentry              | neutral     |         3 |          287 |      268 |       152 |        116 |        0.5672 |          0.0078 |            0.0057 |     0.039  |    -0.0251 |
| ichimoku_reentry              | neutral     |         5 |          287 |      231 |       124 |        107 |        0.5368 |          0.0083 |            0.0032 |     0.0523 |    -0.0331 |
| ichimoku_reentry              | neutral     |        10 |          287 |      181 |       104 |         77 |        0.5746 |          0.0184 |            0.0168 |     0.0737 |    -0.048  |
| ichimoku_rejection_from_above | bullish     |         1 |          108 |      108 |        47 |         61 |        0.4352 |         -0.0031 |           -0.0039 |     0.0195 |    -0.0158 |
| ichimoku_rejection_from_above | bullish     |         3 |          108 |       85 |        45 |         40 |        0.5294 |          0.0029 |            0.0035 |     0.0327 |    -0.0283 |
| ichimoku_rejection_from_above | bullish     |         5 |          108 |       79 |        39 |         40 |        0.4937 |          0.0047 |            0      |     0.0446 |    -0.0362 |
| ichimoku_rejection_from_above | bullish     |        10 |          108 |       65 |        38 |         27 |        0.5846 |          0.0193 |            0.0326 |     0.0618 |    -0.0466 |
| ichimoku_rejection_from_below | bearish     |         1 |          140 |      140 |        56 |         84 |        0.4    |         -0.0063 |           -0.0043 |     0.0124 |    -0.0242 |
| ichimoku_rejection_from_below | bearish     |         3 |          140 |       95 |        35 |         60 |        0.3684 |         -0.0159 |           -0.0162 |     0.0225 |    -0.0466 |
| ichimoku_rejection_from_below | bearish     |         5 |          140 |       84 |        31 |         53 |        0.369  |         -0.0175 |           -0.0173 |     0.0312 |    -0.0587 |
| ichimoku_rejection_from_below | bearish     |        10 |          140 |       74 |        28 |         46 |        0.3784 |         -0.0207 |           -0.0301 |     0.0457 |    -0.0818 |
| kama_cross_down               | bearish     |         1 |          478 |      478 |       246 |        232 |        0.5146 |          0.0022 |            0.0016 |     0.0174 |    -0.0177 |
| kama_cross_down               | bearish     |         3 |          478 |      448 |       201 |        247 |        0.4487 |         -0.0063 |           -0.0053 |     0.0293 |    -0.0372 |
| kama_cross_down               | bearish     |         5 |          478 |      409 |       185 |        224 |        0.4523 |         -0.008  |           -0.0064 |     0.0379 |    -0.0517 |
| kama_cross_down               | bearish     |        10 |          478 |      316 |       140 |        176 |        0.443  |         -0.0122 |           -0.0115 |     0.0533 |    -0.0732 |
| kama_cross_up                 | bullish     |         1 |          482 |      482 |       281 |        201 |        0.583  |          0.0052 |            0.0047 |     0.0226 |    -0.0125 |
| kama_cross_up                 | bullish     |         3 |          482 |      460 |       256 |        204 |        0.5565 |          0.0072 |            0.0062 |     0.0414 |    -0.0255 |
| kama_cross_up                 | bullish     |         5 |          482 |      416 |       228 |        188 |        0.5481 |          0.0085 |            0.0062 |     0.0522 |    -0.0341 |
| kama_cross_up                 | bullish     |        10 |          482 |      331 |       188 |        143 |        0.568  |          0.0098 |            0.0117 |     0.0706 |    -0.0504 |
| kama_flattening_after_fall    | bullish     |         1 |          147 |      147 |        66 |         81 |        0.449  |         -0.0001 |           -0.0039 |     0.0191 |    -0.0159 |
| kama_flattening_after_fall    | bullish     |         3 |          147 |      145 |        67 |         78 |        0.4621 |         -0.0006 |           -0.0042 |     0.0325 |    -0.0287 |
| kama_flattening_after_fall    | bullish     |         5 |          147 |      143 |        72 |         71 |        0.5035 |          0.0042 |            0.0022 |     0.0435 |    -0.0367 |
| kama_flattening_after_fall    | bullish     |        10 |          147 |      135 |        71 |         64 |        0.5259 |          0.0037 |            0.0027 |     0.0634 |    -0.0555 |
| kama_slope_to_falling         | bearish     |         1 |          145 |      145 |        79 |         66 |        0.5448 |          0.0013 |            0.0014 |     0.0156 |    -0.0205 |
| kama_slope_to_falling         | bearish     |         3 |          145 |      143 |        68 |         75 |        0.4755 |         -0.0052 |           -0.0077 |     0.0274 |    -0.0366 |
| kama_slope_to_falling         | bearish     |         5 |          145 |      140 |        70 |         70 |        0.5    |         -0.0059 |            0.0004 |     0.0342 |    -0.048  |
| kama_slope_to_falling         | bearish     |        10 |          145 |      138 |        65 |         73 |        0.471  |         -0.0097 |           -0.0062 |     0.0468 |    -0.0641 |
| kama_slope_to_rising          | bullish     |         1 |          200 |      200 |        97 |        103 |        0.485  |          0.0022 |            0      |     0.0226 |    -0.0135 |
| kama_slope_to_rising          | bullish     |         3 |          200 |      199 |       106 |         93 |        0.5327 |          0.0063 |            0.0041 |     0.0374 |    -0.0258 |
| kama_slope_to_rising          | bullish     |         5 |          200 |      196 |       108 |         88 |        0.551  |          0.0091 |            0.0115 |     0.0499 |    -0.0333 |
| kama_slope_to_rising          | bullish     |        10 |          200 |      186 |       117 |         69 |        0.629  |          0.0259 |            0.0253 |     0.076  |    -0.0456 |
| resistance_touch              | bearish     |         1 |          793 |      793 |       382 |        411 |        0.4817 |         -0.0007 |           -0.0004 |     0.0146 |    -0.0196 |
| resistance_touch              | bearish     |         3 |          793 |      703 |       309 |        394 |        0.4395 |         -0.007  |           -0.006  |     0.0271 |    -0.0375 |
| resistance_touch              | bearish     |         5 |          793 |      557 |       249 |        308 |        0.447  |         -0.0104 |           -0.008  |     0.0343 |    -0.0502 |
| resistance_touch              | bearish     |        10 |          793 |      368 |       146 |        222 |        0.3967 |         -0.0189 |           -0.0212 |     0.0473 |    -0.0731 |
| rsi_local_peak                | bearish     |         1 |          384 |      384 |       169 |        215 |        0.4401 |         -0.0024 |           -0.0025 |     0.0152 |    -0.0211 |
| rsi_local_peak                | bearish     |         3 |          384 |      361 |       146 |        215 |        0.4044 |         -0.0091 |           -0.0072 |     0.0254 |    -0.039  |
| rsi_local_peak                | bearish     |         5 |          384 |      306 |       125 |        181 |        0.4085 |         -0.0116 |           -0.0168 |     0.0332 |    -0.0526 |
| rsi_local_peak                | bearish     |        10 |          384 |      220 |        82 |        138 |        0.3727 |         -0.0215 |           -0.0294 |     0.0471 |    -0.0788 |
| rsi_local_trough              | bullish     |         1 |          162 |      162 |        93 |         69 |        0.5741 |          0.0062 |            0.0047 |     0.0217 |    -0.0128 |
| rsi_local_trough              | bullish     |         3 |          162 |      155 |        92 |         63 |        0.5935 |          0.0125 |            0.0105 |     0.044  |    -0.0238 |
| rsi_local_trough              | bullish     |         5 |          162 |      138 |        80 |         58 |        0.5797 |          0.011  |            0.0099 |     0.0511 |    -0.03   |
| rsi_local_trough              | bullish     |        10 |          162 |      111 |        59 |         52 |        0.5315 |          0.0115 |            0.0092 |     0.0698 |    -0.047  |
| st_flip_bearish               | bearish     |         1 |           97 |       97 |        48 |         49 |        0.4948 |          0.0013 |            0      |     0.0158 |    -0.0204 |
| st_flip_bearish               | bearish     |         3 |           97 |       97 |        39 |         58 |        0.4021 |         -0.0091 |           -0.0136 |     0.0281 |    -0.0393 |
| st_flip_bearish               | bearish     |         5 |           97 |       97 |        44 |         53 |        0.4536 |         -0.0048 |           -0.0041 |     0.0336 |    -0.0494 |
| st_flip_bearish               | bearish     |        10 |           97 |       97 |        44 |         53 |        0.4536 |         -0.0064 |           -0.0016 |     0.0474 |    -0.0639 |
| st_flip_bullish               | bullish     |         1 |          107 |      107 |        51 |         56 |        0.4766 |          0.002  |            0      |     0.0226 |    -0.0142 |
| st_flip_bullish               | bullish     |         3 |          107 |      107 |        54 |         53 |        0.5047 |          0.0013 |            0.0017 |     0.0367 |    -0.0288 |
| st_flip_bullish               | bullish     |         5 |          107 |      107 |        58 |         49 |        0.5421 |          0.004  |            0.0059 |     0.0448 |    -0.0363 |
| st_flip_bullish               | bullish     |        10 |          107 |      107 |        69 |         38 |        0.6449 |          0.0226 |            0.0317 |     0.0741 |    -0.0487 |
| support_touch                 | bullish     |         1 |          843 |      843 |       452 |        391 |        0.5362 |          0.0034 |            0.0023 |     0.0215 |    -0.0131 |
| support_touch                 | bullish     |         3 |          843 |      735 |       406 |        329 |        0.5524 |          0.0069 |            0.0056 |     0.0383 |    -0.0248 |
| support_touch                 | bullish     |         5 |          843 |      577 |       323 |        254 |        0.5598 |          0.0081 |            0.0084 |     0.0501 |    -0.0335 |
| support_touch                 | bullish     |        10 |          843 |      387 |       231 |        156 |        0.5969 |          0.018  |            0.0191 |     0.0733 |    -0.0476 |

### Single Vs Combined

| variant        | conditions                                   |   n |   effective_n |   mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   p_ttest |   p_binom | small_sample   |
|:---------------|:---------------------------------------------|----:|--------------:|-------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|----------:|:---------------|
| single         |                                              | 197 |            85 | 0.0041 |   0.0024 |     0.5279 |       0.4583 |        0.5964 |       -0.0089 |         0.0158 |                0.2615 |    0.1742 |    0.2381 | False          |
| combined       | rsi_local_trough+volume_high+kama_flattening |   8 |             6 | 0.0181 |   0.0405 |     0.625  |       0.3057 |        0.8632 |       -0.0256 |         0.0638 |                0.2475 |    0.2092 |    0.3633 | True           |
| single_without | rsi_local_trough+volume_high+kama_flattening | 189 |            84 | 0.0035 |   0.0021 |     0.5238 |       0.4528 |        0.5938 |       -0.0088 |         0.0159 |                0.3014 |    0.2167 |    0.2804 | False          |

### Regime Breakdown

| event_type                    | regime_type   | regime   |   events |   bounce_rate |   mean_strength |
|:------------------------------|:--------------|:---------|---------:|--------------:|----------------:|
| bb_lower_touch                | market_trend  | falling  |      124 |        0.5484 |          0.0038 |
| bb_lower_touch                | market_trend  | rising   |       77 |        0.5065 |          0.0046 |
| bb_middle_test_from_above     | market_trend  | falling  |      170 |        0.4941 |          0.0019 |
| bb_middle_test_from_above     | market_trend  | rising   |      287 |        0.5575 |          0.0125 |
| bb_middle_test_from_below     | market_trend  | falling  |      200 |        0.525  |          0.0012 |
| bb_middle_test_from_below     | market_trend  | rising   |      266 |        0.4549 |         -0.0098 |
| bb_upper_touch                | market_trend  | falling  |       66 |        0.5303 |         -0.0052 |
| bb_upper_touch                | market_trend  | rising   |      323 |        0.3808 |         -0.013  |
| ichimoku_breakout_down        | market_trend  | falling  |       72 |        0.5139 |          0.0022 |
| ichimoku_breakout_down        | market_trend  | rising   |       66 |        0.3485 |         -0.0186 |
| ichimoku_breakout_up          | market_trend  | falling  |       41 |        0.3415 |         -0.0114 |
| ichimoku_breakout_up          | market_trend  | rising   |      116 |        0.5948 |          0.0135 |
| ichimoku_reentry              | market_trend  | falling  |       91 |        0.4725 |         -0.001  |
| ichimoku_reentry              | market_trend  | rising   |      149 |        0.5705 |          0.0164 |
| ichimoku_rejection_from_above | market_trend  | falling  |       32 |        0.4062 |         -0.0034 |
| ichimoku_rejection_from_above | market_trend  | rising   |       47 |        0.5532 |          0.0103 |
| ichimoku_rejection_from_below | market_trend  | falling  |       36 |        0.4167 |         -0.0056 |
| ichimoku_rejection_from_below | market_trend  | rising   |       49 |        0.3265 |         -0.0271 |
| kama_cross_down               | market_trend  | falling  |      151 |        0.4702 |         -0.0006 |
| kama_cross_down               | market_trend  | rising   |      263 |        0.4487 |         -0.0119 |
| kama_cross_up                 | market_trend  | falling  |      144 |        0.4722 |         -0.0019 |
| kama_cross_up                 | market_trend  | rising   |      274 |        0.5949 |          0.015  |
| kama_flattening_after_fall    | market_trend  | falling  |       77 |        0.4416 |         -0.0021 |
| kama_flattening_after_fall    | market_trend  | rising   |       65 |        0.5692 |          0.011  |
| kama_slope_to_falling         | market_trend  | falling  |       72 |        0.4583 |         -0.0104 |
| kama_slope_to_falling         | market_trend  | rising   |       67 |        0.5373 |         -0.0014 |
| kama_slope_to_rising          | market_trend  | falling  |       35 |        0.3714 |         -0.0119 |
| kama_slope_to_rising          | market_trend  | rising   |      161 |        0.5901 |          0.0137 |
| resistance_touch              | market_trend  | falling  |      248 |        0.4919 |         -0.0046 |
| resistance_touch              | market_trend  | rising   |      323 |        0.3963 |         -0.0154 |
| rsi_local_peak                | market_trend  | falling  |       25 |        0.52   |         -0.0002 |
| rsi_local_peak                | market_trend  | rising   |      284 |        0.4085 |         -0.0119 |
| rsi_local_trough              | market_trend  | falling  |      107 |        0.5794 |          0.0123 |
| rsi_local_trough              | market_trend  | rising   |       31 |        0.6129 |          0.0122 |
| st_flip_bearish               | market_trend  | falling  |       38 |        0.4211 |         -0.0013 |
| st_flip_bearish               | market_trend  | rising   |       59 |        0.4746 |         -0.0071 |
| st_flip_bullish               | market_trend  | falling  |       34 |        0.4706 |         -0.0042 |
| st_flip_bullish               | market_trend  | rising   |       73 |        0.5753 |          0.0079 |
| support_touch                 | market_trend  | falling  |      227 |        0.467  |          0.0003 |
| support_touch                 | market_trend  | rising   |      364 |        0.6099 |          0.0127 |
| bb_lower_touch                | market_vol    | high_vol |       71 |        0.5775 |          0.0141 |
| bb_lower_touch                | market_vol    | low_vol  |      128 |        0.5078 |         -0.0011 |
| bb_middle_test_from_above     | market_vol    | high_vol |      117 |        0.6325 |          0.015  |
| bb_middle_test_from_above     | market_vol    | low_vol  |      344 |        0.5116 |          0.0061 |
| bb_middle_test_from_below     | market_vol    | high_vol |      180 |        0.4722 |         -0.0016 |
| bb_middle_test_from_below     | market_vol    | low_vol  |      296 |        0.4932 |         -0.0062 |
| bb_upper_touch                | market_vol    | high_vol |       95 |        0.4526 |         -0.0097 |
| bb_upper_touch                | market_vol    | low_vol  |      299 |        0.4047 |         -0.0111 |
| ichimoku_breakout_down        | market_vol    | high_vol |       45 |        0.4444 |         -0.0143 |
| ichimoku_breakout_down        | market_vol    | low_vol  |       93 |        0.4301 |         -0.0059 |
| ichimoku_breakout_up          | market_vol    | high_vol |       46 |        0.4783 |         -0.0019 |
| ichimoku_breakout_up          | market_vol    | low_vol  |      111 |        0.5495 |          0.0114 |
| ichimoku_reentry              | market_vol    | high_vol |       78 |        0.4744 |          0.0013 |
| ichimoku_reentry              | market_vol    | low_vol  |      158 |        0.557  |          0.0104 |
| ichimoku_rejection_from_above | market_vol    | high_vol |       27 |        0.4815 |          0.0036 |
| ichimoku_rejection_from_above | market_vol    | low_vol  |       55 |        0.5091 |          0.0045 |
| ichimoku_rejection_from_below | market_vol    | high_vol |       34 |        0.5    |         -0.0003 |
| ichimoku_rejection_from_below | market_vol    | low_vol  |       56 |        0.3393 |         -0.0253 |
| kama_cross_down               | market_vol    | high_vol |       99 |        0.3535 |         -0.0138 |
| kama_cross_down               | market_vol    | low_vol  |      314 |        0.4873 |         -0.0055 |
| kama_cross_up                 | market_vol    | high_vol |      155 |        0.5161 |          0.0007 |
| kama_cross_up                 | market_vol    | low_vol  |      261 |        0.567  |          0.0133 |
| kama_flattening_after_fall    | market_vol    | high_vol |       67 |        0.4478 |          0.0027 |
| kama_flattening_after_fall    | market_vol    | low_vol  |       75 |        0.5467 |          0.005  |
| kama_slope_to_falling         | market_vol    | high_vol |       50 |        0.52   |         -0.0081 |
| kama_slope_to_falling         | market_vol    | low_vol  |       89 |        0.4831 |         -0.0049 |
| kama_slope_to_rising          | market_vol    | high_vol |       56 |        0.5357 |          0.0079 |
| kama_slope_to_rising          | market_vol    | low_vol  |      140 |        0.5571 |          0.0096 |
| resistance_touch              | market_vol    | high_vol |      211 |        0.4265 |         -0.0125 |
| resistance_touch              | market_vol    | low_vol  |      375 |        0.448  |         -0.0091 |
| rsi_local_peak                | market_vol    | high_vol |       36 |        0.2778 |         -0.0337 |
| rsi_local_peak                | market_vol    | low_vol  |      271 |        0.4354 |         -0.0081 |
| rsi_local_trough              | market_vol    | high_vol |       85 |        0.5647 |          0.0118 |
| rsi_local_trough              | market_vol    | low_vol  |       57 |        0.614  |          0.0143 |
| st_flip_bearish               | market_vol    | high_vol |       24 |        0.2917 |         -0.0209 |
| st_flip_bearish               | market_vol    | low_vol  |       73 |        0.5068 |          0.0005 |
| st_flip_bullish               | market_vol    | high_vol |       47 |        0.5106 |          0.001  |
| st_flip_bullish               | market_vol    | low_vol  |       60 |        0.5667 |          0.0064 |
| support_touch                 | market_vol    | high_vol |      201 |        0.5522 |          0.0092 |
| support_touch                 | market_vol    | low_vol  |      405 |        0.5654 |          0.0076 |

## Test

### Main

| hypothesis   |   horizon | event_type                                                  |    n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   | small_sample   |
|:-------------|----------:|:------------------------------------------------------------|-----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|:---------------|
| H3.1         |         1 | bb_lower_touch                                              |  518 |           187 |  0.0036 |   0.0019 |     0.5386 |       0.4956 |        0.5811 |       -0.0018 |         0.0086 |                0.1049 |    0.2249 | False        | False          |
| H3.1         |         3 | bb_lower_touch                                              |  491 |           184 |  0.0074 |   0.0058 |     0.5499 |       0.5057 |        0.5933 |        0.0005 |         0.0145 |                0.026  |    0.1143 | False        | False          |
| H3.1         |         5 | bb_lower_touch                                              |  437 |           175 |  0.0141 |   0.0097 |     0.5858 |       0.5391 |        0.6311 |        0.0049 |         0.0236 |                0.002  |    0.011  | True         | False          |
| H3.1         |        10 | bb_lower_touch                                              |  373 |           163 |  0.0188 |   0.0088 |     0.5523 |       0.5015 |        0.602  |        0.0096 |         0.0298 |                0.001  |    0.0073 | True         | False          |
| H3.4         |         3 | bb_middle_test_from_above                                   | 1003 |           333 | -0.0002 |  -0.0061 |     0.4327 |       0.4024 |        0.4636 |       -0.0048 |         0.0042 |                0.5455 |    0.75   | False        | False          |
| H3.4         |         5 | bb_middle_test_from_above                                   |  826 |           314 | -0.0001 |  -0.0042 |     0.4528 |       0.4191 |        0.4869 |       -0.0056 |         0.0052 |                0.5115 |    0.75   | False        | False          |
| H3.5         |         1 | bb_upper_touch                                              |  673 |           279 | -0.0022 |   0      |     0.4874 |       0.4498 |        0.5251 |       -0.0044 |         0.0002 |                0.969  |    0.997  | False        | False          |
| H3.5         |         3 | bb_upper_touch                                              |  632 |           269 | -0.0046 |  -0.0027 |     0.4684 |       0.4298 |        0.5073 |       -0.0088 |        -0.0001 |                0.987  |    0.997  | False        | False          |
| H3.5         |         5 | bb_upper_touch                                              |  556 |           252 | -0.0061 |  -0.0037 |     0.4658 |       0.4247 |        0.5074 |       -0.0124 |         0.0007 |                0.971  |    0.997  | False        | False          |
| H3.5         |        10 | bb_upper_touch                                              |  446 |           218 | -0.0054 |  -0.0014 |     0.491  |       0.4449 |        0.5373 |       -0.0153 |         0.0038 |                0.8651 |    0.997  | False        | False          |
| H3.6a        |         5 | rsi_local_trough                                            |  255 |           118 |  0.0166 |   0.0144 |     0.6431 |       0.5826 |        0.6994 |        0.0094 |         0.0231 |                0.001  |    0.0073 | True         | False          |
| H3.6b        |         5 | rsi_local_peak                                              |  430 |           198 |  0.0049 |   0.0034 |     0.5326 |       0.4853 |        0.5792 |       -0.0036 |         0.0133 |                0.1239 |    0.2249 | False        | False          |
| H3.7         |         5 | st_flip_bullish                                             |  202 |           114 |  0.0056 |   0.0021 |     0.5347 |       0.4659 |        0.6022 |       -0.0043 |         0.0162 |                0.1329 |    0.2249 | False        | False          |
| H3.7         |        10 | st_flip_bullish                                             |  202 |           114 | -0.0051 |  -0.0096 |     0.4554 |       0.3882 |        0.5243 |       -0.0178 |         0.0088 |                0.7632 |    0.9877 | False        | False          |
| H3.8         |         5 | kama_cross_up                                               |  794 |           283 |  0.0098 |   0.0029 |     0.5164 |       0.4816 |        0.551  |        0.0037 |         0.0156 |                0.001  |    0.0073 | True         | False          |
| H3.8         |        10 | kama_cross_up                                               |  622 |           249 |  0.0068 |   0.0018 |     0.5096 |       0.4704 |        0.5488 |       -0.0025 |         0.0154 |                0.0809 |    0.1978 | False        | False          |
| H3.9         |         5 | ichimoku_breakout_up                                        |  322 |           181 |  0.0049 |   0.0011 |     0.5031 |       0.4488 |        0.5574 |       -0.0032 |         0.0131 |                0.1289 |    0.2249 | False        | False          |
| H3.9         |        10 | ichimoku_breakout_up                                        |  270 |           160 |  0.0027 |  -0.0057 |     0.4704 |       0.4117 |        0.5299 |       -0.0091 |         0.0153 |                0.3267 |    0.5133 | False        | False          |
| H3.10        |         3 | support_touch                                               | 1556 |           414 |  0.0031 |   0.0016 |     0.5116 |       0.4867 |        0.5363 |       -0.0007 |         0.0066 |                0.047  |    0.1722 | False        | False          |
| H3.10        |         5 | support_touch                                               | 1176 |           389 |  0.0038 |   0.0009 |     0.506  |       0.4774 |        0.5345 |       -0.001  |         0.0086 |                0.0699 |    0.1965 | False        | False          |
| H3.2         |         5 | bb_lower_touch+rsi_local_trough+volume_high+kama_flattening |   25 |            22 |  0.0305 |   0.0257 |     0.76   |       0.5657 |        0.885  |        0.0037 |         0.0559 |                0.0715 |    0.1965 | False        | True           |
| H3.3         |         5 | bb_lower_touch+supertrend_bearish+below_cloud               |  258 |           124 |  0.0202 |   0.0145 |     0.6589 |       0.5991 |        0.7141 |        0.0103 |         0.029  |                0.997  |    0.997  | False        | False          |

### Band Summary

| event_type                    | direction   |   horizon |   raw_events |   events |   bounces |   failures |   bounce_rate |   mean_strength |   median_strength |   mean_mfe |   mean_mae |
|:------------------------------|:------------|----------:|-------------:|---------:|----------:|-----------:|--------------:|----------------:|------------------:|-----------:|-----------:|
| bb_lower_touch                | bullish     |         1 |          528 |      518 |       279 |        239 |        0.5386 |          0.0036 |            0.0019 |     0.0222 |    -0.0164 |
| bb_lower_touch                | bullish     |         3 |          528 |      491 |       270 |        221 |        0.5499 |          0.0074 |            0.0058 |     0.0372 |    -0.0282 |
| bb_lower_touch                | bullish     |         5 |          528 |      437 |       256 |        181 |        0.5858 |          0.0141 |            0.0097 |     0.0492 |    -0.036  |
| bb_lower_touch                | bullish     |        10 |          528 |      373 |       206 |        167 |        0.5523 |          0.0188 |            0.0088 |     0.0708 |    -0.0476 |
| bb_middle_test_from_above     | bullish     |         1 |         1430 |     1427 |       663 |        764 |        0.4646 |         -0.0008 |           -0.001  |     0.0178 |    -0.0169 |
| bb_middle_test_from_above     | bullish     |         3 |         1430 |     1003 |       434 |        569 |        0.4327 |         -0.0002 |           -0.0061 |     0.0319 |    -0.0313 |
| bb_middle_test_from_above     | bullish     |         5 |         1430 |      826 |       374 |        452 |        0.4528 |         -0.0001 |           -0.0042 |     0.0417 |    -0.042  |
| bb_middle_test_from_above     | bullish     |        10 |         1430 |      616 |       293 |        323 |        0.4756 |          0.0063 |           -0.0051 |     0.0638 |    -0.0569 |
| bb_middle_test_from_below     | bearish     |         1 |         1723 |     1722 |       851 |        871 |        0.4942 |         -0.0013 |            0      |     0.0135 |    -0.0184 |
| bb_middle_test_from_below     | bearish     |         3 |         1723 |     1118 |       556 |        562 |        0.4973 |         -0.0035 |            0      |     0.0265 |    -0.0342 |
| bb_middle_test_from_below     | bearish     |         5 |         1723 |      892 |       436 |        456 |        0.4888 |         -0.007  |           -0.0027 |     0.035  |    -0.0459 |
| bb_middle_test_from_below     | bearish     |        10 |         1723 |      646 |       315 |        331 |        0.4876 |         -0.0082 |           -0.0014 |     0.053  |    -0.0662 |
| bb_upper_touch                | bearish     |         1 |          673 |      673 |       328 |        345 |        0.4874 |         -0.0022 |            0      |     0.0148 |    -0.0201 |
| bb_upper_touch                | bearish     |         3 |          673 |      632 |       296 |        336 |        0.4684 |         -0.0046 |           -0.0027 |     0.0273 |    -0.0365 |
| bb_upper_touch                | bearish     |         5 |          673 |      556 |       259 |        297 |        0.4658 |         -0.0061 |           -0.0037 |     0.0364 |    -0.0486 |
| bb_upper_touch                | bearish     |        10 |          673 |      446 |       219 |        227 |        0.491  |         -0.0054 |           -0.0014 |     0.0562 |    -0.0691 |
| ichimoku_breakout_down        | bearish     |         1 |          415 |      411 |       196 |        215 |        0.4769 |         -0.0008 |           -0.0006 |     0.0178 |    -0.0194 |
| ichimoku_breakout_down        | bearish     |         3 |          415 |      381 |       191 |        190 |        0.5013 |         -0.0015 |            0.0005 |     0.0327 |    -0.0335 |
| ichimoku_breakout_down        | bearish     |         5 |          415 |      328 |       159 |        169 |        0.4848 |         -0.0049 |           -0.0031 |     0.0413 |    -0.0447 |
| ichimoku_breakout_down        | bearish     |        10 |          415 |      282 |       141 |        141 |        0.5    |         -0.0105 |           -0.0003 |     0.053  |    -0.0665 |
| ichimoku_breakout_up          | bullish     |         1 |          391 |      391 |       188 |        203 |        0.4808 |          0.0024 |            0      |     0.0188 |    -0.015  |
| ichimoku_breakout_up          | bullish     |         3 |          391 |      369 |       191 |        178 |        0.5176 |          0.0044 |            0.0029 |     0.036  |    -0.0283 |
| ichimoku_breakout_up          | bullish     |         5 |          391 |      322 |       162 |        160 |        0.5031 |          0.0049 |            0.0011 |     0.0477 |    -0.0382 |
| ichimoku_breakout_up          | bullish     |        10 |          391 |      270 |       127 |        143 |        0.4704 |          0.0027 |           -0.0057 |     0.0695 |    -0.0572 |
| ichimoku_reentry              | neutral     |         1 |          636 |      634 |       333 |        301 |        0.5252 |          0.002  |            0.0012 |     0.0185 |    -0.0145 |
| ichimoku_reentry              | neutral     |         3 |          636 |      581 |       302 |        279 |        0.5198 |          0.0022 |            0.0026 |     0.0342 |    -0.0283 |
| ichimoku_reentry              | neutral     |         5 |          636 |      500 |       252 |        248 |        0.504  |          0.0037 |            0.0007 |     0.0451 |    -0.0383 |
| ichimoku_reentry              | neutral     |        10 |          636 |      378 |       188 |        190 |        0.4974 |          0.0077 |            0      |     0.0677 |    -0.0553 |
| ichimoku_rejection_from_above | bullish     |         1 |          331 |      331 |       154 |        177 |        0.4653 |         -0.0007 |           -0.002  |     0.0185 |    -0.0172 |
| ichimoku_rejection_from_above | bullish     |         3 |          331 |      246 |       115 |        131 |        0.4675 |          0.0019 |           -0.0022 |     0.0341 |    -0.0292 |
| ichimoku_rejection_from_above | bullish     |         5 |          331 |      224 |       107 |        117 |        0.4777 |          0.0016 |           -0.0032 |     0.0443 |    -0.0387 |
| ichimoku_rejection_from_above | bullish     |        10 |          331 |      190 |        89 |        101 |        0.4684 |          0.0038 |           -0.003  |     0.065  |    -0.0579 |
| ichimoku_rejection_from_below | bearish     |         1 |          314 |      314 |       159 |        155 |        0.5064 |         -0.0002 |            0.0005 |     0.0154 |    -0.018  |
| ichimoku_rejection_from_below | bearish     |         3 |          314 |      235 |       111 |        124 |        0.4723 |         -0.0041 |           -0.003  |     0.0284 |    -0.0334 |
| ichimoku_rejection_from_below | bearish     |         5 |          314 |      213 |        97 |        116 |        0.4554 |         -0.0058 |           -0.0048 |     0.0359 |    -0.0443 |
| ichimoku_rejection_from_below | bearish     |        10 |          314 |      182 |        96 |         86 |        0.5275 |         -0.0085 |            0.0052 |     0.0522 |    -0.0657 |
| kama_cross_down               | bearish     |         1 |         1005 |     1002 |       481 |        521 |        0.48   |          0.0005 |           -0.0006 |     0.0168 |    -0.0177 |
| kama_cross_down               | bearish     |         3 |         1005 |      924 |       464 |        460 |        0.5022 |         -0.0002 |            0.0006 |     0.0316 |    -0.0319 |
| kama_cross_down               | bearish     |         5 |         1005 |      808 |       408 |        400 |        0.505  |         -0.0016 |            0.001  |     0.0405 |    -0.0425 |
| kama_cross_down               | bearish     |        10 |         1005 |      639 |       304 |        335 |        0.4757 |         -0.0097 |           -0.0047 |     0.0559 |    -0.0653 |
| kama_cross_up                 | bullish     |         1 |          991 |      991 |       490 |        501 |        0.4945 |          0.0019 |            0      |     0.0192 |    -0.0143 |
| kama_cross_up                 | bullish     |         3 |          991 |      916 |       465 |        451 |        0.5076 |          0.0047 |            0.0009 |     0.0351 |    -0.0258 |
| kama_cross_up                 | bullish     |         5 |          991 |      794 |       410 |        384 |        0.5164 |          0.0098 |            0.0029 |     0.0475 |    -0.0333 |
| kama_cross_up                 | bullish     |        10 |          991 |      622 |       317 |        305 |        0.5096 |          0.0068 |            0.0018 |     0.0684 |    -0.0522 |
| kama_flattening_after_fall    | bullish     |         1 |          333 |      333 |       172 |        161 |        0.5165 |          0.0017 |            0.0011 |     0.0185 |    -0.0134 |
| kama_flattening_after_fall    | bullish     |         3 |          333 |      325 |       161 |        164 |        0.4954 |          0.0037 |            0      |     0.0349 |    -0.0261 |
| kama_flattening_after_fall    | bullish     |         5 |          333 |      319 |       156 |        163 |        0.489  |          0.0034 |           -0.0032 |     0.0437 |    -0.0357 |
| kama_flattening_after_fall    | bullish     |        10 |          333 |      301 |       142 |        159 |        0.4718 |          0.003  |           -0.0053 |     0.0623 |    -0.0544 |
| kama_slope_to_falling         | bearish     |         1 |          337 |      332 |       158 |        174 |        0.4759 |         -0.0036 |           -0.0016 |     0.0152 |    -0.0212 |
| kama_slope_to_falling         | bearish     |         3 |          337 |      328 |       136 |        192 |        0.4146 |         -0.0087 |           -0.0077 |     0.0266 |    -0.0382 |
| kama_slope_to_falling         | bearish     |         5 |          337 |      323 |       124 |        199 |        0.3839 |         -0.016  |           -0.0149 |     0.0349 |    -0.0511 |
| kama_slope_to_falling         | bearish     |        10 |          337 |      306 |       129 |        177 |        0.4216 |         -0.0207 |           -0.0107 |     0.047  |    -0.073  |
| kama_slope_to_rising          | bullish     |         1 |          353 |      353 |       179 |        174 |        0.5071 |          0.0013 |            0.0007 |     0.02   |    -0.0142 |
| kama_slope_to_rising          | bullish     |         3 |          353 |      353 |       177 |        176 |        0.5014 |         -0.0012 |            0.0005 |     0.0334 |    -0.0308 |
| kama_slope_to_rising          | bullish     |         5 |          353 |      349 |       165 |        184 |        0.4728 |         -0.002  |           -0.0049 |     0.0437 |    -0.0409 |
| kama_slope_to_rising          | bullish     |        10 |          353 |      339 |       156 |        183 |        0.4602 |         -0.001  |           -0.0086 |     0.0632 |    -0.0616 |
| resistance_touch              | bearish     |         1 |         1724 |     1715 |       840 |        875 |        0.4898 |         -0.0009 |            0      |     0.0153 |    -0.0182 |
| resistance_touch              | bearish     |         3 |         1724 |     1476 |       725 |        751 |        0.4912 |         -0.0027 |           -0.0005 |     0.0285 |    -0.0331 |
| resistance_touch              | bearish     |         5 |         1724 |     1142 |       557 |        585 |        0.4877 |         -0.0047 |           -0.0018 |     0.038  |    -0.0443 |
| resistance_touch              | bearish     |        10 |         1724 |      743 |       344 |        399 |        0.463  |         -0.0083 |           -0.0049 |     0.0522 |    -0.0647 |
| rsi_local_peak                | bearish     |         1 |          532 |      532 |       240 |        292 |        0.4511 |          0.0011 |           -0.0019 |     0.0178 |    -0.0179 |
| rsi_local_peak                | bearish     |         3 |          532 |      500 |       244 |        256 |        0.488  |          0.0011 |           -0.0014 |     0.0332 |    -0.0331 |
| rsi_local_peak                | bearish     |         5 |          532 |      430 |       229 |        201 |        0.5326 |          0.0049 |            0.0034 |     0.0473 |    -0.0433 |
| rsi_local_peak                | bearish     |        10 |          532 |      330 |       178 |        152 |        0.5394 |          0.0045 |            0.0092 |     0.0676 |    -0.0638 |
| rsi_local_trough              | bullish     |         1 |          309 |      309 |       164 |        145 |        0.5307 |          0.0043 |            0.002  |     0.021  |    -0.0116 |
| rsi_local_trough              | bullish     |         3 |          309 |      292 |       167 |        125 |        0.5719 |          0.0103 |            0.0073 |     0.0379 |    -0.0225 |
| rsi_local_trough              | bullish     |         5 |          309 |      255 |       164 |         91 |        0.6431 |          0.0166 |            0.0144 |     0.0493 |    -0.0284 |
| rsi_local_trough              | bullish     |        10 |          309 |      218 |       123 |         95 |        0.5642 |          0.0174 |            0.0093 |     0.0733 |    -0.0414 |
| st_flip_bearish               | bearish     |         1 |          217 |      217 |        85 |        132 |        0.3917 |         -0.007  |           -0.0049 |     0.0184 |    -0.026  |
| st_flip_bearish               | bearish     |         3 |          217 |      217 |       110 |        107 |        0.5069 |         -0.001  |            0.0007 |     0.0364 |    -0.039  |
| st_flip_bearish               | bearish     |         5 |          217 |      217 |        87 |        130 |        0.4009 |         -0.0134 |           -0.0138 |     0.0446 |    -0.0516 |
| st_flip_bearish               | bearish     |        10 |          217 |      216 |       103 |        113 |        0.4769 |         -0.0099 |           -0.0048 |     0.0598 |    -0.0726 |
| st_flip_bullish               | bullish     |         1 |          202 |      202 |       104 |         98 |        0.5149 |          0.0039 |            0.0014 |     0.0222 |    -0.0144 |
| st_flip_bullish               | bullish     |         3 |          202 |      202 |       106 |         96 |        0.5248 |          0.0042 |            0.0022 |     0.0377 |    -0.027  |
| st_flip_bullish               | bullish     |         5 |          202 |      202 |       108 |         94 |        0.5347 |          0.0056 |            0.0021 |     0.0477 |    -0.0347 |
| st_flip_bullish               | bullish     |        10 |          202 |      202 |        92 |        110 |        0.4554 |         -0.0051 |           -0.0096 |     0.0634 |    -0.0567 |
| support_touch                 | bullish     |         1 |         1812 |     1807 |       905 |        902 |        0.5008 |          0.001  |            0.0005 |     0.0187 |    -0.0152 |
| support_touch                 | bullish     |         3 |         1812 |     1556 |       796 |        760 |        0.5116 |          0.0031 |            0.0016 |     0.0334 |    -0.0279 |
| support_touch                 | bullish     |         5 |         1812 |     1176 |       595 |        581 |        0.506  |          0.0038 |            0.0009 |     0.045  |    -0.0368 |
| support_touch                 | bullish     |        10 |         1812 |      755 |       388 |        367 |        0.5139 |          0.0072 |            0.0045 |     0.0668 |    -0.0524 |

### Single Vs Combined

| variant        | conditions                                   |   n |   effective_n |   mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   p_ttest |   p_binom | small_sample   |
|:---------------|:---------------------------------------------|----:|--------------:|-------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|----------:|:---------------|
| single         |                                              | 437 |           175 | 0.0141 |   0.0097 |     0.5858 |       0.5391 |        0.6311 |        0.005  |         0.023  |                 0.004 |    0      |    0.0002 | False          |
| combined       | rsi_local_trough+volume_high+kama_flattening |  25 |            22 | 0.0305 |   0.0257 |     0.76   |       0.5657 |        0.885  |        0.0037 |         0.0559 |                 0.008 |    0.0091 |    0.0073 | True           |
| single_without | rsi_local_trough+volume_high+kama_flattening | 412 |           169 | 0.0131 |   0.0082 |     0.5752 |       0.527  |        0.6221 |        0.0033 |         0.0225 |                 0.008 |    0      |    0.0013 | False          |

### Regime Breakdown

| event_type                    | regime_type   | regime   |   events |   bounce_rate |   mean_strength |
|:------------------------------|:--------------|:---------|---------:|--------------:|----------------:|
| bb_lower_touch                | market_trend  | falling  |      310 |        0.6806 |          0.0254 |
| bb_lower_touch                | market_trend  | rising   |      151 |        0.4437 |         -0.0033 |
| bb_middle_test_from_above     | market_trend  | falling  |      384 |        0.4974 |          0.0054 |
| bb_middle_test_from_above     | market_trend  | rising   |      495 |        0.4505 |         -0.0015 |
| bb_middle_test_from_below     | market_trend  | falling  |      436 |        0.5069 |         -0.007  |
| bb_middle_test_from_below     | market_trend  | rising   |      546 |        0.4707 |         -0.0079 |
| bb_upper_touch                | market_trend  | falling  |      113 |        0.4867 |         -0.0091 |
| bb_upper_touch                | market_trend  | rising   |      462 |        0.4632 |         -0.0052 |
| ichimoku_breakout_down        | market_trend  | falling  |      194 |        0.4175 |         -0.0144 |
| ichimoku_breakout_down        | market_trend  | rising   |      145 |        0.5862 |          0.0083 |
| ichimoku_breakout_up          | market_trend  | falling  |      103 |        0.4757 |          0.0034 |
| ichimoku_breakout_up          | market_trend  | rising   |      230 |        0.5043 |          0.0049 |
| ichimoku_reentry              | market_trend  | falling  |      220 |        0.5636 |          0.0114 |
| ichimoku_reentry              | market_trend  | rising   |      292 |        0.4829 |          0.0001 |
| ichimoku_rejection_from_above | market_trend  | falling  |      104 |        0.5096 |          0.0012 |
| ichimoku_rejection_from_above | market_trend  | rising   |      132 |        0.4697 |          0.0026 |
| ichimoku_rejection_from_below | market_trend  | falling  |      113 |        0.4425 |         -0.0078 |
| ichimoku_rejection_from_below | market_trend  | rising   |      109 |        0.4587 |         -0.0049 |
| kama_cross_down               | market_trend  | falling  |      393 |        0.4555 |         -0.0074 |
| kama_cross_down               | market_trend  | rising   |      443 |        0.5418 |          0.003  |
| kama_cross_up                 | market_trend  | falling  |      315 |        0.4635 |          0.008  |
| kama_cross_up                 | market_trend  | rising   |      504 |        0.5516 |          0.0109 |
| kama_flattening_after_fall    | market_trend  | falling  |      140 |        0.4929 |          0.0038 |
| kama_flattening_after_fall    | market_trend  | rising   |      180 |        0.4889 |          0.0034 |
| kama_slope_to_falling         | market_trend  | falling  |      213 |        0.3052 |         -0.0241 |
| kama_slope_to_falling         | market_trend  | rising   |      112 |        0.5357 |         -0.0003 |
| kama_slope_to_rising          | market_trend  | falling  |       58 |        0.431  |         -0.001  |
| kama_slope_to_rising          | market_trend  | rising   |      291 |        0.4811 |         -0.0022 |
| resistance_touch              | market_trend  | falling  |      584 |        0.4247 |         -0.0131 |
| resistance_touch              | market_trend  | rising   |      647 |        0.5193 |         -0.0003 |
| rsi_local_peak                | market_trend  | falling  |       78 |        0.5    |         -0.0029 |
| rsi_local_peak                | market_trend  | rising   |      361 |        0.5319 |          0.0064 |
| rsi_local_trough              | market_trend  | falling  |      172 |        0.6512 |          0.0184 |
| rsi_local_trough              | market_trend  | rising   |       96 |        0.5938 |          0.0125 |
| st_flip_bearish               | market_trend  | falling  |      131 |        0.3053 |         -0.0267 |
| st_flip_bearish               | market_trend  | rising   |       86 |        0.5465 |          0.007  |
| st_flip_bullish               | market_trend  | falling  |       42 |        0.4524 |          0.0091 |
| st_flip_bullish               | market_trend  | rising   |      160 |        0.5562 |          0.0047 |
| support_touch                 | market_trend  | falling  |      552 |        0.5399 |          0.008  |
| support_touch                 | market_trend  | rising   |      711 |        0.4782 |          0.0007 |
| bb_lower_touch                | market_vol    | high_vol |      207 |        0.57   |          0.0109 |
| bb_lower_touch                | market_vol    | low_vol  |      244 |        0.6066 |          0.0172 |
| bb_middle_test_from_above     | market_vol    | high_vol |      411 |        0.4307 |         -0.0026 |
| bb_middle_test_from_above     | market_vol    | low_vol  |      456 |        0.4803 |          0.0032 |
| bb_middle_test_from_below     | market_vol    | high_vol |      451 |        0.5344 |         -0.0036 |
| bb_middle_test_from_below     | market_vol    | low_vol  |      488 |        0.4529 |         -0.0102 |
| bb_upper_touch                | market_vol    | high_vol |      231 |        0.4848 |         -0.0063 |
| bb_upper_touch                | market_vol    | low_vol  |      335 |        0.4537 |         -0.0059 |
| ichimoku_breakout_down        | market_vol    | high_vol |      187 |        0.5187 |         -0.0035 |
| ichimoku_breakout_down        | market_vol    | low_vol  |      149 |        0.4497 |         -0.0058 |
| ichimoku_breakout_up          | market_vol    | high_vol |      176 |        0.4545 |          0.0018 |
| ichimoku_breakout_up          | market_vol    | low_vol  |      151 |        0.5497 |          0.008  |
| ichimoku_reentry              | market_vol    | high_vol |      275 |        0.4691 |          0.0011 |
| ichimoku_reentry              | market_vol    | low_vol  |      240 |        0.55   |          0.0064 |
| ichimoku_rejection_from_above | market_vol    | high_vol |      130 |        0.4385 |         -0.0004 |
| ichimoku_rejection_from_above | market_vol    | low_vol  |       99 |        0.5354 |          0.0039 |
| ichimoku_rejection_from_below | market_vol    | high_vol |      111 |        0.4505 |         -0.0095 |
| ichimoku_rejection_from_below | market_vol    | low_vol  |      111 |        0.4775 |         -0.0012 |
| kama_cross_down               | market_vol    | high_vol |      404 |        0.505  |         -0.0004 |
| kama_cross_down               | market_vol    | low_vol  |      425 |        0.4988 |         -0.0042 |
| kama_cross_up                 | market_vol    | high_vol |      398 |        0.4799 |          0.005  |
| kama_cross_up                 | market_vol    | low_vol  |      414 |        0.5556 |          0.0139 |
| kama_flattening_after_fall    | market_vol    | high_vol |      156 |        0.4744 |          0.0027 |
| kama_flattening_after_fall    | market_vol    | low_vol  |      163 |        0.5031 |          0.0042 |
| kama_slope_to_falling         | market_vol    | high_vol |      145 |        0.4621 |         -0.0052 |
| kama_slope_to_falling         | market_vol    | low_vol  |      179 |        0.3296 |         -0.0238 |
| kama_slope_to_rising          | market_vol    | high_vol |      160 |        0.4125 |         -0.0039 |
| kama_slope_to_rising          | market_vol    | low_vol  |      190 |        0.5211 |         -0.0005 |
| resistance_touch              | market_vol    | high_vol |      561 |        0.4866 |         -0.0046 |
| resistance_touch              | market_vol    | low_vol  |      643 |        0.4806 |         -0.0059 |
| rsi_local_peak                | market_vol    | high_vol |      173 |        0.5318 |          0.0001 |
| rsi_local_peak                | market_vol    | low_vol  |      266 |        0.5263 |          0.008  |
| rsi_local_trough              | market_vol    | high_vol |      131 |        0.6107 |          0.0135 |
| rsi_local_trough              | market_vol    | low_vol  |      134 |        0.6866 |          0.0204 |
| st_flip_bearish               | market_vol    | high_vol |      112 |        0.3571 |         -0.0143 |
| st_flip_bearish               | market_vol    | low_vol  |      105 |        0.4476 |         -0.0123 |
| st_flip_bullish               | market_vol    | high_vol |      107 |        0.5327 |          0.0033 |
| st_flip_bullish               | market_vol    | low_vol  |       95 |        0.5368 |          0.0082 |
| support_touch                 | market_vol    | high_vol |      590 |        0.5136 |          0.0037 |
| support_touch                 | market_vol    | low_vol  |      658 |        0.5182 |          0.0044 |

Test window access record:

| family   | purpose                | status   | sha256                                                           | opened_at                 | repeat   |
|:---------|:-----------------------|:---------|:-----------------------------------------------------------------|:--------------------------|:---------|
| F3       | F3 held-out evaluation | locked   | ffcfaf8630bfa6dca4bebe681fe42db85ddc22e579089fadca4dfbd5c3c36203 | 2026-10-16T18:19:16+00:00 | False    |

## Post-hoc robustness check (not pre-registered)

Adjustment: event strength measured against XU100 over the same window (market-adjusted). Reason: nominal TRY drift under high inflation biases raw forward returns. The test window was opened a second time for this check; the access is logged and marked post-hoc, so these test results are exploratory.

### Train (adjusted)

| hypothesis   |   horizon | event_type                                                  |    n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   | small_sample   |
|:-------------|----------:|:------------------------------------------------------------|-----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|:---------------|
| H3.1         |         1 | bb_lower_touch                                              |  898 |           309 | -0.0009 |  -0.0024 |     0.4399 |       0.4077 |        0.4725 |       -0.0024 |         0.0006 |                0.8671 |    1      | False        | False          |
| H3.1         |         3 | bb_lower_touch                                              |  848 |           293 | -0.0015 |  -0.0039 |     0.4434 |       0.4103 |        0.477  |       -0.0045 |         0.0014 |                0.8382 |    1      | False        | False          |
| H3.1         |         5 | bb_lower_touch                                              |  755 |           277 | -0.0036 |  -0.0062 |     0.4318 |       0.3969 |        0.4674 |       -0.0073 |         0.0002 |                0.971  |    1      | False        | False          |
| H3.1         |        10 | bb_lower_touch                                              |  636 |           251 | -0.0004 |  -0.007  |     0.4481 |       0.4099 |        0.487  |       -0.006  |         0.0056 |                0.5514 |    0.9332 | False        | False          |
| H3.4         |         3 | bb_middle_test_from_above                                   | 1994 |           690 |  0.001  |  -0.0026 |     0.4629 |       0.4411 |        0.4848 |       -0.0007 |         0.0027 |                0.1229 |    0.3862 | False        | False          |
| H3.4         |         5 | bb_middle_test_from_above                                   | 1643 |           627 |  0.0022 |  -0.0025 |     0.4784 |       0.4543 |        0.5026 |       -0.0003 |         0.0049 |                0.0619 |    0.3407 | False        | False          |
| H3.5         |         1 | bb_upper_touch                                              | 1839 |           714 | -0.0026 |   0.0022 |     0.5367 |       0.5139 |        0.5594 |       -0.0039 |        -0.0015 |                1      |    1      | False        | False          |
| H3.5         |         3 | bb_upper_touch                                              | 1703 |           697 | -0.0035 |   0.0014 |     0.5173 |       0.4936 |        0.541  |       -0.0058 |        -0.0013 |                0.997  |    1      | False        | False          |
| H3.5         |         5 | bb_upper_touch                                              | 1490 |           656 | -0.0059 |   0.0024 |     0.5161 |       0.4907 |        0.5414 |       -0.0089 |        -0.0029 |                1      |    1      | False        | False          |
| H3.5         |        10 | bb_upper_touch                                              | 1136 |           583 | -0.0106 |  -0.0024 |     0.4868 |       0.4578 |        0.5159 |       -0.016  |        -0.0054 |                1      |    1      | False        | False          |
| H3.6a        |         5 | rsi_local_trough                                            |  417 |           165 |  0.0085 |   0.0004 |     0.5036 |       0.4558 |        0.5513 |        0.002  |         0.0158 |                0.013  |    0.1429 | False        | False          |
| H3.6b        |         5 | rsi_local_peak                                              | 1340 |           534 | -0.0033 |   0.0029 |     0.5276 |       0.5008 |        0.5542 |       -0.0066 |         0.0002 |                0.979  |    1      | False        | False          |
| H3.7         |         5 | st_flip_bullish                                             |  372 |           250 |  0.0045 |  -0.0031 |     0.4731 |       0.4229 |        0.5239 |       -0.0019 |         0.0113 |                0.1059 |    0.3862 | False        | False          |
| H3.7         |        10 | st_flip_bullish                                             |  372 |           250 |  0.0066 |  -0.0052 |     0.4704 |       0.4203 |        0.5212 |       -0.0026 |         0.017  |                0.0889 |    0.3862 | False        | False          |
| H3.8         |         5 | kama_cross_up                                               | 1587 |           615 |  0.0027 |  -0.0034 |     0.4619 |       0.4375 |        0.4865 |       -0      |         0.0052 |                0.024  |    0.1758 | False        | False          |
| H3.8         |        10 | kama_cross_up                                               | 1272 |           563 |  0.0052 |  -0.0046 |     0.4686 |       0.4413 |        0.496  |        0.0006 |         0.0097 |                0.011  |    0.1429 | False        | False          |
| H3.9         |         5 | ichimoku_breakout_up                                        |  568 |           343 |  0.0016 |  -0.0053 |     0.4349 |       0.3947 |        0.4759 |       -0.0036 |         0.0067 |                0.2707 |    0.6557 | False        | False          |
| H3.9         |        10 | ichimoku_breakout_up                                        |  483 |           310 |  0.0036 |  -0.009  |     0.4369 |       0.3933 |        0.4814 |       -0.0045 |         0.0125 |                0.2018 |    0.5549 | False        | False          |
| H3.10        |         3 | support_touch                                               | 2118 |           791 |  0.0003 |  -0.0035 |     0.4533 |       0.4322 |        0.4745 |       -0.0014 |         0.0021 |                0.3576 |    0.6557 | False        | False          |
| H3.10        |         5 | support_touch                                               | 1668 |           725 |  0.0006 |  -0.0047 |     0.4574 |       0.4337 |        0.4814 |       -0.0019 |         0.0028 |                0.3297 |    0.6557 | False        | False          |
| H3.2         |         5 | bb_lower_touch+rsi_local_trough+volume_high+kama_flattening |    8 |             8 | -0.0447 |  -0.0363 |     0.125  |       0.0224 |        0.4709 |       -0.0771 |        -0.0147 |                0.988  |    1      | False        | True           |
| H3.3         |         5 | bb_lower_touch+supertrend_bearish+below_cloud               |  298 |           143 | -0.0045 |  -0.0069 |     0.4228 |       0.3681 |        0.4795 |       -0.0097 |         0.001  |                0.3568 |    0.6557 | False        | False          |

### Validation (adjusted)

| hypothesis   |   horizon | event_type                                                  |   n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   | small_sample   |
|:-------------|----------:|:------------------------------------------------------------|----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|:---------------|
| H3.1         |         1 | bb_lower_touch                                              | 233 |            98 |  0.0005 |  -0.0004 |     0.4893 |       0.4258 |        0.5531 |       -0.0019 |         0.0028 |                0.3407 |    0.7393 | False        | False          |
| H3.1         |         3 | bb_lower_touch                                              | 222 |            94 | -0      |  -0.0041 |     0.473  |       0.4083 |        0.5385 |       -0.0061 |         0.0057 |                0.5105 |    0.8639 | False        | False          |
| H3.1         |         5 | bb_lower_touch                                              | 197 |            85 | -0.0045 |  -0.0006 |     0.4873 |       0.4184 |        0.5567 |       -0.0127 |         0.003  |                0.8691 |    0.9744 | False        | False          |
| H3.1         |        10 | bb_lower_touch                                              | 169 |            77 | -0.001  |  -0.0049 |     0.4615 |       0.3881 |        0.5367 |       -0.0107 |         0.0088 |                0.6084 |    0.8923 | False        | False          |
| H3.4         |         3 | bb_middle_test_from_above                                   | 513 |           185 |  0.0013 |   0.0001 |     0.5049 |       0.4617 |        0.5479 |       -0.0021 |         0.0043 |                0.2108 |    0.5421 | False        | False          |
| H3.4         |         5 | bb_middle_test_from_above                                   | 437 |           176 |  0.0018 |   0.0006 |     0.5057 |       0.459  |        0.5523 |       -0.0021 |         0.0056 |                0.1818 |    0.5421 | False        | False          |
| H3.5         |         1 | bb_upper_touch                                              | 459 |           183 | -0.0015 |   0.0002 |     0.5033 |       0.4577 |        0.5488 |       -0.0036 |         0.0004 |                0.9251 |    0.9744 | False        | False          |
| H3.5         |         3 | bb_upper_touch                                              | 436 |           178 |  0.0007 |   0.0039 |     0.5436 |       0.4966 |        0.5897 |       -0.0031 |         0.0039 |                0.3696 |    0.7393 | False        | False          |
| H3.5         |         5 | bb_upper_touch                                              | 384 |           170 | -0.0025 |  -0.0005 |     0.4974 |       0.4477 |        0.5472 |       -0.007  |         0.0017 |                0.8811 |    0.9744 | False        | False          |
| H3.5         |        10 | bb_upper_touch                                              | 289 |           144 | -0.0091 |  -0.0054 |     0.4637 |       0.407  |        0.5213 |       -0.0162 |        -0.0014 |                0.991  |    0.991  | False        | False          |
| H3.6a        |         5 | rsi_local_trough                                            | 136 |            53 |  0.0003 |  -0.0039 |     0.4485 |       0.3675 |        0.5324 |       -0.0073 |         0.007  |                0.4795 |    0.8639 | False        | False          |
| H3.6b        |         5 | rsi_local_peak                                              | 304 |           131 | -0.0044 |  -0.0034 |     0.4572 |       0.4021 |        0.5134 |       -0.0103 |         0.001  |                0.9301 |    0.9744 | False        | False          |
| H3.7         |         5 | st_flip_bullish                                             | 107 |            71 | -0.0029 |  -0.0083 |     0.4673 |       0.3755 |        0.5613 |       -0.0125 |         0.0063 |                0.7303 |    0.9744 | False        | False          |
| H3.7         |        10 | st_flip_bullish                                             | 107 |            71 |  0.0047 |   0.0007 |     0.5047 |       0.4114 |        0.5976 |       -0.0064 |         0.0155 |                0.2098 |    0.5421 | False        | False          |
| H3.8         |         5 | kama_cross_up                                               | 411 |           148 |  0.0031 |  -0.0016 |     0.4818 |       0.4338 |        0.53   |       -0.0011 |         0.0072 |                0.0739 |    0.5421 | False        | False          |
| H3.8         |        10 | kama_cross_up                                               | 327 |           142 |  0.0038 |   0.0028 |     0.526  |       0.4719 |        0.5795 |       -0.0033 |         0.0105 |                0.1349 |    0.5421 | False        | False          |
| H3.9         |         5 | ichimoku_breakout_up                                        | 156 |            96 | -0.0006 |  -0.0013 |     0.4872 |       0.41   |        0.565  |       -0.0067 |         0.0057 |                0.5644 |    0.887  | False        | False          |
| H3.9         |        10 | ichimoku_breakout_up                                        | 132 |            85 |  0.0035 |   0.001  |     0.5076 |       0.4233 |        0.5914 |       -0.0053 |         0.0126 |                0.2218 |    0.5421 | False        | False          |
| H3.10        |         3 | support_touch                                               | 728 |           226 |  0.0016 |  -0.0006 |     0.4959 |       0.4597 |        0.5321 |       -0.0007 |         0.0041 |                0.0969 |    0.5421 | False        | False          |
| H3.10        |         5 | support_touch                                               | 571 |           212 |  0.0019 |   0.001  |     0.5149 |       0.4739 |        0.5556 |       -0.0014 |         0.0055 |                0.1279 |    0.5421 | False        | False          |
| H3.2         |         5 | bb_lower_touch+rsi_local_trough+volume_high+kama_flattening |   8 |             6 |  0.012  |   0.0102 |     0.625  |       0.3057 |        0.8632 |       -0.0172 |         0.0455 |                0.1404 |    0.5421 | False        | True           |
| H3.3         |         5 | bb_lower_touch+supertrend_bearish+below_cloud               | 111 |            52 | -0.0009 |   0.0005 |     0.5045 |       0.4129 |        0.5958 |       -0.0095 |         0.0068 |                0.8956 |    0.9744 | False        | False          |

### Test (adjusted)

| hypothesis   |   horizon | event_type                                                  |    n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   | small_sample   |
|:-------------|----------:|:------------------------------------------------------------|-----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|:---------------|
| H3.1         |         1 | bb_lower_touch                                              |  518 |           187 |  0.0009 |   0      |     0.5019 |       0.459  |        0.5448 |       -0.0016 |         0.0034 |                0.2318 |    0.5037 | False        | False          |
| H3.1         |         3 | bb_lower_touch                                              |  491 |           184 |  0.0033 |  -0.0001 |     0.499  |       0.4549 |        0.543  |       -0.0008 |         0.0078 |                0.0779 |    0.2857 | False        | False          |
| H3.1         |         5 | bb_lower_touch                                              |  437 |           175 |  0.006  |   0.0007 |     0.5103 |       0.4635 |        0.5569 |        0.0003 |         0.0121 |                0.035  |    0.2681 | False        | False          |
| H3.1         |        10 | bb_lower_touch                                              |  373 |           163 |  0.008  |  -0.002  |     0.4826 |       0.4323 |        0.5332 |       -0.0018 |         0.0167 |                0.047  |    0.2681 | False        | False          |
| H3.4         |         3 | bb_middle_test_from_above                                   | 1001 |           332 |  0.0005 |  -0.002  |     0.4705 |       0.4398 |        0.5015 |       -0.0019 |         0.0027 |                0.3307 |    0.5196 | False        | False          |
| H3.4         |         5 | bb_middle_test_from_above                                   |  825 |           313 | -0.0002 |  -0.004  |     0.4509 |       0.4173 |        0.485  |       -0.0036 |         0.0029 |                0.5465 |    0.6679 | False        | False          |
| H3.5         |         1 | bb_upper_touch                                              |  672 |           278 | -0.0003 |   0.0016 |     0.5417 |       0.5039 |        0.579  |       -0.002  |         0.0014 |                0.6484 |    0.7507 | False        | False          |
| H3.5         |         3 | bb_upper_touch                                              |  631 |           268 | -0.0009 |   0.0031 |     0.5341 |       0.4951 |        0.5727 |       -0.0038 |         0.002  |                0.7343 |    0.8077 | False        | False          |
| H3.5         |         5 | bb_upper_touch                                              |  555 |           251 | -0.0023 |   0.0014 |     0.5081 |       0.4666 |        0.5495 |       -0.0064 |         0.0017 |                0.8561 |    0.8969 | False        | False          |
| H3.5         |        10 | bb_upper_touch                                              |  445 |           217 | -0.006  |   0.001  |     0.5034 |       0.4571 |        0.5496 |       -0.0128 |         0.0006 |                0.957  |    0.957  | False        | False          |
| H3.6a        |         5 | rsi_local_trough                                            |  255 |           118 |  0.0046 |   0.002  |     0.5255 |       0.4643 |        0.5859 |       -0.0009 |         0.0106 |                0.0609 |    0.2681 | False        | False          |
| H3.6b        |         5 | rsi_local_peak                                              |  428 |           197 |  0.0016 |   0.0057 |     0.5397 |       0.4924 |        0.5864 |       -0.0038 |         0.0064 |                0.2747 |    0.5037 | False        | False          |
| H3.7         |         5 | st_flip_bullish                                             |  202 |           114 |  0.0018 |  -0.0044 |     0.4653 |       0.3978 |        0.5341 |       -0.005  |         0.0086 |                0.3057 |    0.5173 | False        | False          |
| H3.7         |        10 | st_flip_bullish                                             |  202 |           114 |  0.0012 |  -0.0096 |     0.4257 |       0.3596 |        0.4947 |       -0.0091 |         0.0129 |                0.3886 |    0.57   | False        | False          |
| H3.8         |         5 | kama_cross_up                                               |  791 |           282 |  0.0028 |  -0.0018 |     0.4829 |       0.4483 |        0.5178 |       -0.0006 |         0.0062 |                0.0559 |    0.2681 | False        | False          |
| H3.8         |        10 | kama_cross_up                                               |  620 |           248 |  0.0033 |  -0.0032 |     0.4742 |       0.4352 |        0.5135 |       -0.0019 |         0.0085 |                0.1139 |    0.3579 | False        | False          |
| H3.9         |         5 | ichimoku_breakout_up                                        |  322 |           181 |  0.0017 |  -0.0038 |     0.4627 |       0.409  |        0.5173 |       -0.0039 |         0.0069 |                0.2697 |    0.5037 | False        | False          |
| H3.9         |        10 | ichimoku_breakout_up                                        |  270 |           160 |  0.0047 |  -0.0024 |     0.4815 |       0.4226 |        0.5409 |       -0.0034 |         0.013  |                0.1329 |    0.3654 | False        | False          |
| H3.10        |         3 | support_touch                                               | 1554 |           413 |  0.0008 |  -0.0017 |     0.482  |       0.4572 |        0.5068 |       -0.0011 |         0.0028 |                0.1988 |    0.486  | False        | False          |
| H3.10        |         5 | support_touch                                               | 1175 |           388 |  0.0001 |  -0.0028 |     0.4706 |       0.4422 |        0.4992 |       -0.0027 |         0.0029 |                0.4695 |    0.6441 | False        | False          |
| H3.2         |         5 | bb_lower_touch+rsi_local_trough+volume_high+kama_flattening |   25 |            22 |  0.0205 |   0.006  |     0.64   |       0.4452 |        0.7975 |       -0.0017 |         0.0422 |                0.047  |    0.2681 | False        | True           |
| H3.3         |         5 | bb_lower_touch+supertrend_bearish+below_cloud               |  258 |           124 |  0.006  |   0.0018 |     0.5155 |       0.4547 |        0.5758 |       -0.0019 |         0.0129 |                0.4978 |    0.6441 | False        | False          |

Test window access record:

| family   | purpose                                                                                   | status   | sha256                                                           | opened_at                 | repeat   |
|:---------|:------------------------------------------------------------------------------------------|:---------|:-----------------------------------------------------------------|:--------------------------|:---------|
| F3       | F3 robustness [repeat: nominal TRY drift under high inflation biases raw forward returns] | post-hoc | ffcfaf8630bfa6dca4bebe681fe42db85ddc22e579089fadca4dfbd5c3c36203 | 2026-10-16T18:22:33+00:00 | True     |
