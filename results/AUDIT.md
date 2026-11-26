# Reproducibility audit

**Overall: ALL CHECKS PASS**

- **A1 fluid (dedicated roles): PASS** — 848 rows, max abs diff 1.78e-15
- **A2 pooled ceiling vs LP solver: PASS** — 1272 rows, max abs diff 3.55e-15
- **A3 determinism: PASS** — 132 runs re-executed across 11 experiments; 0 mismatches
- **A4 primary contrast statistics: PASS** — t-interval and bootstrap interval agree on sign/significance in 12/12 cells; Holm adjustment reproduced: True

| WIP | γ | scenario | diff (wk) | t 95% CI | bootstrap 95% CI | t-test p | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| CONWIP-30 | 0.25 | ramp | -0.007 | [-0.022, +0.008] | [-0.022, +0.007] | 0.34 | 0.38 |
| CONWIP-30 | 0.25 | stable | -0.002 | [-0.005, +0.001] | [-0.005, +0.001] | 0.15 | 0.061 |
| CONWIP-30 | 0.25 | step | -0.030 | [-0.047, -0.013] | [-0.046, -0.014] | 0.0011 | 0.003 |
| CONWIP-30 | 0.5 | ramp | -0.016 | [-0.030, -0.002] | [-0.029, -0.003] | 0.022 | 0.015 |
| CONWIP-30 | 0.5 | stable | -0.002 | [-0.005, +0.001] | [-0.005, +0.001] | 0.15 | 0.061 |
| CONWIP-30 | 0.5 | step | -0.049 | [-0.067, -0.031] | [-0.066, -0.032] | 4.5e-06 | 1.4e-05 |
| none | 0.25 | ramp | +0.218 | [+0.178, +0.257] | [+0.182, +0.257] | 3.7e-12 | 1.9e-09 |
| none | 0.25 | stable | +0.011 | [+0.000, +0.023] | [+0.001, +0.022] | 0.043 | 0.07 |
| none | 0.25 | step | +0.557 | [+0.500, +0.614] | [+0.507, +0.612] | 1.4e-18 | 1.9e-09 |
| none | 0.5 | ramp | +0.184 | [+0.147, +0.221] | [+0.149, +0.222] | 5.8e-11 | 3.7e-09 |
| none | 0.5 | stable | +0.011 | [+0.000, +0.023] | [+0.001, +0.022] | 0.043 | 0.07 |
| none | 0.5 | step | +0.319 | [+0.288, +0.350] | [+0.289, +0.348] | 4.8e-19 | 1.9e-09 |

## Inventory

| File | Rows | SHA-256 (first 16) |
|---|---|---|
| E1.csv | 840 | `b16c794c7c214a0e` |
| E1D.csv | 240 | `d5eb7e0443f51aad` |
| E2.csv | 6160 | `e8a756e9f879c7df` |
| E2_best.csv | 110 | `a36b3d8d14cabb6a` |
| E3.csv | 3240 | `e12949911967be71` |
| E4.csv | 2040 | `f9d2178f9dee7654` |
| E5.csv | 1800 | `654a7b6e9f80ba9b` |
| E6.csv | 720 | `35a88a907ffb3b62` |
| E7.csv | 2520 | `712aa0121c9caa38` |
| E8.csv | 7200 | `f70b9fc34dff4487` |
| E8_configs.csv | 240 | `6e74cba851005b61` |
| E8_summary.csv | 240 | `8a478e5386aa8779` |
| POM.csv | 60000 | `77c98e73b6ed6791` |
| POMA.csv | 48000 | `96efa0fc4dce6cb2` |
| POMA_draws.csv | 12000 | `0e1ecc269415cf28` |
| POMA_sensitivity.csv | 36 | `db1fe50e17198718` |
| POMA_summary.csv | 12000 | `cbb70d072c12667e` |
| POM_accepted.csv | 358 | `70cb4fa717deb148` |
| POM_draws.csv | 15000 | `e85be5c29c4013b5` |
| POM_summary.csv | 15000 | `7012c8c3308bbc1e` |
| detector_scenarios.csv | 300 | `6797c9dccf1a8ee3` |
| fluid.csv | 3392 | `27da3f26de8c75a0` |
| migration_detect.csv | 30 | `041414c8412345fb` |
| migration_detect_k1.csv | 30 | `a8e581106d361b80` |
| migration_detect_k3.csv | 30 | `ab326510de4d1e45` |
| migration_detect_k4.csv | 30 | `bb67e53a82726694` |
| migration_trace.csv | 1530 | `2b2d446cbec727ce` |
| table_E3_censoring_check.csv | 12 | `ebdbf6f9f4b48691` |
| table_E3_means.csv | 108 | `334a235a6f408894` |
| table_E3_paired.csv | 24 | `ce8a3365574e832d` |
| table_E4_means.csv | 68 | `9b37080aba94a0b5` |
| table_E6_means.csv | 24 | `1873121d5d2203d9` |
| table_E7_censoring_check.csv | 12 | `88bc35f9947ee306` |
| table_E7_means.csv | 84 | `ba6671f3feb6b3b4` |
| table_E7_paired.csv | 24 | `e828fe5044d8f501` |
| table_E8_prcc.csv | 143 | `a6cc9a4329cd82c6` |
| table_E8_prcc_indicator.csv | 165 | `ff51aa1aa4e9f780` |
| table_equivalence.csv | 96 | `821e08df7ef15615` |

Simulation runs in experiment CSVs: **132760** (plus 120 ramp-trace and 150 detector-scenario runs).
Seed bases: {"E1": 1000, "E2": 2000, "E3": 3000, "E4": 4000, "E5": 5000, "E6": 6000, "E7": 7000, "E8": 8000, "E9": 9000, "POM": 10000, "DET": 11000}
Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1
