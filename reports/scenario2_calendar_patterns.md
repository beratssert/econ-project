# Scenario 2 — Weekday and Multi-Day Patterns

Team: Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620

Educational research output; historical evidence only, not investment advice.

## Method

Close-to-close adjusted returns of the 30-stock universe. Weekday tests compare a weekday with the ticker's other days (a strong day mechanically mirrors onto the others). Sequences use trading days and are broken by multi-day closures; only full five-day weeks are used for weekday sequences. Tradable patterns are also shown after a 0.5% round-trip cost. Sensitivity: half days and post-holiday sessions removed.



## Train

### Main

| hypothesis   | alternative   |    n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   |   mean_after_cost | small_sample   |
|:-------------|:--------------|-----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|------------------:|:---------------|
| H2.1         | two-sided     | 6030 |           201 |  0.0034 |   0.0023 |     0.5393 |       0.5267 |        0.5519 |        0.0002 |         0.0064 |                0.032  |    0.0852 | True         |          nan      | False          |
| H2.2         | two-sided     | 5910 |           197 |  0      |  -0.0021 |     0.4525 |       0.4398 |        0.4652 |       -0.0021 |         0.0021 |                0.987  |    0.987  | False        |          nan      | False          |
| H2.3         | greater       |  572 |           133 |  0.0118 |   0.0084 |     0.6031 |       0.5625 |        0.6424 |        0.0029 |         0.0198 |                0.004  |    0.016  | True         |            0.0068 | False          |
| H2.4         | greater       | 1584 |           537 |  0.0062 |   0.0047 |     0.5593 |       0.5348 |        0.5836 |        0.0017 |         0.0102 |                0.004  |    0.016  | True         |            0.0012 | False          |
| H2.5_1d      | greater       |  598 |           179 |  0.0065 |   0.0084 |     0.5669 |       0.5269 |        0.6061 |       -0.0048 |         0.0192 |                0.1319 |    0.2637 | False        |            0.0015 | False          |
| H2.5_3d      | greater       |  596 |           177 |  0.0075 |   0.0142 |     0.594  |       0.5541 |        0.6327 |       -0.012  |         0.0222 |                0.2108 |    0.2811 | False        |            0.0025 | False          |
| H2.6         | two-sided     | 5297 |           181 |  0.0074 |   1      |     0.5037 |       0.4902 |        0.5171 |       -0.0417 |         0.0612 |                0.7912 |    0.9042 | False        |          nan      | False          |
| H2.7         | less          | 2040 |            68 | -0.0028 |  -0.0017 |     0.4725 |       0.451  |        0.4942 |       -0.01   |         0.0036 |                0.1818 |    0.2811 | False        |          nan      | False          |

### Excluding Half Days And Post Holiday

| hypothesis   |    n |    mean |   p_cluster_bootstrap |
|:-------------|-----:|--------:|----------------------:|
| H2.1         | 5700 |  0.0033 |                0.046  |
| H2.2         | 5850 |  0.0002 |                0.8881 |
| H2.3         |  572 |  0.0118 |                0.004  |
| H2.4         | 1584 |  0.0062 |                0.004  |
| H2.5_1d      |  598 |  0.0065 |                0.1319 |
| H2.5_3d      |  596 |  0.0075 |                0.2108 |
| H2.6         | 5297 |  0.0074 |                0.7912 |
| H2.7         | 2040 | -0.0028 |                0.1818 |

## Validation

### Main

| hypothesis   | alternative   |    n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   |   mean_after_cost | small_sample   |
|:-------------|:--------------|-----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|------------------:|:---------------|
| H2.1         | two-sided     | 1479 |            50 | -0.0055 |  -0.0057 |     0.4016 |       0.3769 |        0.4268 |       -0.0101 |        -0.0013 |                0.013  |    0.0346 | True         |          nan      | False          |
| H2.2         | two-sided     | 1500 |            50 |  0.0026 |   0.0015 |     0.5333 |       0.508  |        0.5585 |       -0.0016 |         0.0069 |                0.2078 |    0.3325 | False        |          nan      | False          |
| H2.3         | greater       |  189 |            39 |  0.0186 |   0.0193 |     0.6825 |       0.6131 |        0.7447 |        0.0075 |         0.0289 |                0.001  |    0.004  | True         |            0.0136 | False          |
| H2.4         | greater       |  414 |           135 |  0.0051 |   0.0028 |     0.529  |       0.4809 |        0.5766 |       -0.0009 |         0.0104 |                0.034  |    0.0679 | True         |            0.0001 | False          |
| H2.5_1d      | greater       |   96 |            43 | -0.0064 |  -0.0035 |     0.4583 |       0.3622 |        0.5577 |       -0.0168 |         0.0021 |                0.8991 |    0.9191 | False        |           -0.0114 | False          |
| H2.5_3d      | greater       |   96 |            43 |  0.0065 |   0.0055 |     0.5729 |       0.473  |        0.6672 |       -0.0133 |         0.0213 |                0.2767 |    0.369  | False        |            0.0015 | False          |
| H2.6         | two-sided     | 1294 |            44 |  0.0046 |   1      |     0.5023 |       0.4751 |        0.5295 |       -0.0794 |         0.094  |                0.9191 |    0.9191 | False        |          nan      | False          |
| H2.7         | less          |  600 |            20 | -0.0165 |  -0.0177 |     0.235  |       0.2028 |        0.2705 |       -0.0233 |        -0.0092 |                0.001  |    0.004  | True         |          nan      | False          |

### Excluding Half Days And Post Holiday

| hypothesis   |    n |    mean |   p_cluster_bootstrap |
|:-------------|-----:|--------:|----------------------:|
| H2.1         | 1410 | -0.006  |                0.009  |
| H2.2         | 1500 |  0.003  |                0.1499 |
| H2.3         |  189 |  0.0186 |                0.001  |
| H2.4         |  414 |  0.0051 |                0.034  |
| H2.5_1d      |   96 | -0.0064 |                0.8991 |
| H2.5_3d      |   96 |  0.0065 |                0.2767 |
| H2.6         | 1294 |  0.0046 |                0.9191 |
| H2.7         |  600 | -0.0165 |                0.001  |

## Test

### Main

| hypothesis   | alternative   |    n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   |   mean_after_cost | small_sample   |
|:-------------|:--------------|-----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|------------------:|:---------------|
| H2.1         | two-sided     | 2700 |            90 |  0.0013 |  -0.0004 |     0.4911 |       0.4723 |        0.51   |       -0.002  |         0.0049 |                0.4076 |    0.4658 | False        |          nan      | False          |
| H2.2         | two-sided     | 2700 |            90 | -0.0001 |  -0.0004 |     0.4885 |       0.4697 |        0.5074 |       -0.0034 |         0.0028 |                0.9481 |    0.9481 | False        |          nan      | False          |
| H2.3         | greater       |  284 |            56 |  0.0015 |   0.0006 |     0.5035 |       0.4457 |        0.5612 |       -0.0068 |         0.0093 |                0.3576 |    0.4658 | False        |           -0.0035 | False          |
| H2.4         | greater       |  804 |           249 |  0.0015 |   0.002  |     0.5249 |       0.4903 |        0.5592 |       -0.0025 |         0.0055 |                0.2278 |    0.4658 | False        |           -0.0035 | False          |
| H2.5_1d      | greater       |  250 |           110 |  0.0024 |   0.0008 |     0.504  |       0.4424 |        0.5654 |       -0.0091 |         0.0124 |                0.3327 |    0.4658 | False        |           -0.0026 | False          |
| H2.5_3d      | greater       |  250 |           110 |  0.0024 |   0.0001 |     0.5    |       0.4385 |        0.5615 |       -0.0093 |         0.0128 |                0.3417 |    0.4658 | False        |           -0.0026 | False          |
| H2.6         | two-sided     | 2295 |            78 |  0.1059 |   1      |     0.5529 |       0.5325 |        0.5732 |        0.0283 |         0.1795 |                0.008  |    0.0639 | True         |          nan      | False          |
| H2.7         | less          | 1350 |            45 | -0.0009 |  -0.0027 |     0.4474 |       0.4211 |        0.474  |       -0.0052 |         0.0044 |                0.3806 |    0.4658 | False        |          nan      | False          |

### Excluding Half Days And Post Holiday

| hypothesis   |    n |    mean |   p_cluster_bootstrap |
|:-------------|-----:|--------:|----------------------:|
| H2.1         | 2610 |  0.0013 |                0.4505 |
| H2.2         | 2700 | -0.0002 |                0.8821 |
| H2.3         |  284 |  0.0015 |                0.3576 |
| H2.4         |  804 |  0.0015 |                0.2278 |
| H2.5_1d      |  250 |  0.0024 |                0.3327 |
| H2.5_3d      |  250 |  0.0024 |                0.3417 |
| H2.6         | 2295 |  0.1059 |                0.008  |
| H2.7         | 1350 | -0.0009 |                0.3806 |

Test window access record:

| family   | purpose                | status   | sha256                                                           | opened_at                 | repeat   |
|:---------|:-----------------------|:---------|:-----------------------------------------------------------------|:--------------------------|:---------|
| F2       | F2 held-out evaluation | locked   | ffcfaf8630bfa6dca4bebe681fe42db85ddc22e579089fadca4dfbd5c3c36203 | 2026-10-16T18:19:12+00:00 | False    |

## Out-of-sample stability (train → test)

| hypothesis   |   n_train |   mean_train |   p_cluster_bootstrap_train |   n_test |   mean_test |   p_cluster_bootstrap_test | same_sign   |   effect_retention |
|:-------------|----------:|-------------:|----------------------------:|---------:|------------:|---------------------------:|:------------|-------------------:|
| H2.1         |      6030 |       0.0034 |                      0.032  |     2700 |      0.0013 |                     0.4076 | True        |             0.3797 |
| H2.2         |      5910 |       0      |                      0.987  |     2700 |     -0.0001 |                     0.9481 | False       |            -7.1108 |
| H2.3         |       572 |       0.0118 |                      0.004  |      284 |      0.0015 |                     0.3576 | True        |             0.125  |
| H2.4         |      1584 |       0.0062 |                      0.004  |      804 |      0.0015 |                     0.2278 | True        |             0.2471 |
| H2.5_1d      |       598 |       0.0065 |                      0.1319 |      250 |      0.0024 |                     0.3327 | True        |             0.3766 |
| H2.5_3d      |       596 |       0.0075 |                      0.2108 |      250 |      0.0024 |                     0.3417 | True        |             0.3242 |
| H2.6         |      5297 |       0.0074 |                      0.7912 |     2295 |      0.1059 |                     0.008  | True        |            14.381  |
| H2.7         |      2040 |      -0.0028 |                      0.1818 |     1350 |     -0.0009 |                     0.3806 | True        |             0.3035 |

## Post-hoc robustness check (not pre-registered)

Adjustment: multi-day pattern outcomes minus each ticker's unconditional mean k-day return. Reason: nominal TRY drift under high inflation biases raw forward returns. The test window was opened a second time for this check; the access is logged and marked post-hoc, so these test results are exploratory.

### Train (adjusted)

| hypothesis   | alternative   |    n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   |   mean_after_cost | small_sample   |
|:-------------|:--------------|-----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|------------------:|:---------------|
| H2.1         | two-sided     | 6030 |           201 |  0.0034 |   0.0023 |     0.5393 |       0.5267 |        0.5519 |        0.0002 |         0.0064 |                0.032  |    0.2557 | False        |          nan      | False          |
| H2.2         | two-sided     | 5910 |           197 |  0      |  -0.0021 |     0.4525 |       0.4398 |        0.4652 |       -0.0021 |         0.0021 |                0.987  |    0.987  | False        |          nan      | False          |
| H2.3         | greater       |  572 |           133 |  0.0062 |   0.0034 |     0.528  |       0.487  |        0.5686 |       -0.0026 |         0.0143 |                0.0719 |    0.2877 | False        |            0.0012 | False          |
| H2.4         | greater       | 1584 |           537 |  0.0007 |  -0.0007 |     0.4949 |       0.4704 |        0.5196 |       -0.0037 |         0.0048 |                0.3756 |    0.601  | False        |           -0.0043 | False          |
| H2.5_1d      | greater       |  598 |           179 |  0.0038 |   0.0058 |     0.5518 |       0.5118 |        0.5912 |       -0.0075 |         0.0165 |                0.2647 |    0.5295 | False        |           -0.0012 | False          |
| H2.5_3d      | greater       |  596 |           177 | -0.0006 |   0.007  |     0.5436 |       0.5035 |        0.5832 |       -0.0201 |         0.0141 |                0.5624 |    0.7499 | False        |           -0.0056 | False          |
| H2.6         | two-sided     | 5297 |           181 |  0.0074 |   1      |     0.5037 |       0.4902 |        0.5171 |       -0.0417 |         0.0612 |                0.7912 |    0.9042 | False        |          nan      | False          |
| H2.7         | less          | 2040 |            68 | -0.0028 |  -0.0017 |     0.4725 |       0.451  |        0.4942 |       -0.01   |         0.0036 |                0.1818 |    0.4848 | False        |          nan      | False          |

### Validation (adjusted)

| hypothesis   | alternative   |    n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   |   mean_after_cost | small_sample   |
|:-------------|:--------------|-----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|------------------:|:---------------|
| H2.1         | two-sided     | 1479 |            50 | -0.0055 |  -0.0057 |     0.4016 |       0.3769 |        0.4268 |       -0.0101 |        -0.0013 |                0.013  |    0.0346 | True         |          nan      | False          |
| H2.2         | two-sided     | 1500 |            50 |  0.0026 |   0.0015 |     0.5333 |       0.508  |        0.5585 |       -0.0016 |         0.0069 |                0.2078 |    0.4156 | False        |          nan      | False          |
| H2.3         | greater       |  189 |            39 |  0.0154 |   0.014  |     0.6455 |       0.575  |        0.7102 |        0.0044 |         0.0258 |                0.003  |    0.012  | True         |            0.0104 | False          |
| H2.4         | greater       |  414 |           135 |  0.0016 |  -0.0014 |     0.4879 |       0.4401 |        0.536  |       -0.0042 |         0.0069 |                0.2777 |    0.4444 | False        |           -0.0034 | False          |
| H2.5_1d      | greater       |   96 |            43 | -0.0082 |  -0.0062 |     0.4271 |       0.3328 |        0.527  |       -0.0188 |         0      |                0.9491 |    0.9491 | False        |           -0.0132 | False          |
| H2.5_3d      | greater       |   96 |            43 |  0.0009 |   0.0019 |     0.5208 |       0.422  |        0.618  |       -0.0191 |         0.016  |                0.4905 |    0.654  | False        |           -0.0041 | False          |
| H2.6         | two-sided     | 1294 |            44 |  0.0046 |   1      |     0.5023 |       0.4751 |        0.5295 |       -0.0794 |         0.094  |                0.9191 |    0.9491 | False        |          nan      | False          |
| H2.7         | less          |  600 |            20 | -0.0165 |  -0.0177 |     0.235  |       0.2028 |        0.2705 |       -0.0233 |        -0.0092 |                0.001  |    0.008  | True         |          nan      | False          |

### Test (adjusted)

| hypothesis   | alternative   |    n |   effective_n |    mean |   median |   hit_rate |   hit_ci_low |   hit_ci_high |   mean_ci_low |   mean_ci_high |   p_cluster_bootstrap |   q_value | fdr_reject   |   mean_after_cost | small_sample   |
|:-------------|:--------------|-----:|--------------:|--------:|---------:|-----------:|-------------:|--------------:|--------------:|---------------:|----------------------:|----------:|:-------------|------------------:|:---------------|
| H2.1         | two-sided     | 2700 |            90 |  0.0013 |  -0.0004 |     0.4911 |       0.4723 |        0.51   |       -0.002  |         0.0049 |                0.4076 |    0.5572 | False        |          nan      | False          |
| H2.2         | two-sided     | 2700 |            90 | -0.0001 |  -0.0004 |     0.4885 |       0.4697 |        0.5074 |       -0.0034 |         0.0028 |                0.9481 |    0.9481 | False        |          nan      | False          |
| H2.3         | greater       |  284 |            56 |  0.0002 |  -0.0005 |     0.493  |       0.4353 |        0.5508 |       -0.008  |         0.0079 |                0.4875 |    0.5572 | False        |           -0.0048 | False          |
| H2.4         | greater       |  804 |           249 |  0.0002 |   0.0011 |     0.5112 |       0.4767 |        0.5456 |       -0.0038 |         0.0041 |                0.4815 |    0.5572 | False        |           -0.0048 | False          |
| H2.5_1d      | greater       |  250 |           110 |  0.0018 |  -0      |     0.5    |       0.4385 |        0.5615 |       -0.0097 |         0.0118 |                0.3696 |    0.5572 | False        |           -0.0032 | False          |
| H2.5_3d      | greater       |  250 |           110 |  0.0005 |  -0.0011 |     0.484  |       0.4228 |        0.5457 |       -0.0113 |         0.0109 |                0.4735 |    0.5572 | False        |           -0.0045 | False          |
| H2.6         | two-sided     | 2295 |            78 |  0.1059 |   1      |     0.5529 |       0.5325 |        0.5732 |        0.0283 |         0.1795 |                0.008  |    0.0639 | True         |          nan      | False          |
| H2.7         | less          | 1350 |            45 | -0.0009 |  -0.0027 |     0.4474 |       0.4211 |        0.474  |       -0.0052 |         0.0044 |                0.3806 |    0.5572 | False        |          nan      | False          |

Test window access record:

| family   | purpose                                                                                   | status   | sha256                                                           | opened_at                 | repeat   |
|:---------|:------------------------------------------------------------------------------------------|:---------|:-----------------------------------------------------------------|:--------------------------|:---------|
| F2       | F2 robustness [repeat: nominal TRY drift under high inflation biases raw forward returns] | post-hoc | ffcfaf8630bfa6dca4bebe681fe42db85ddc22e579089fadca4dfbd5c3c36203 | 2026-10-16T18:22:31+00:00 | True     |
