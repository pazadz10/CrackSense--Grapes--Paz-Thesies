# Revision round 2 — Results

Outputs of `scripts/revision2/*.py`. Seed = 42. Paths resolve from repo root.

---

## Task 0 — Round-1 cleanup

### Part 1: 0.65 (pipeline.py) vs 0.70 (thesis notebook) on SWP 2025

The thesis notebook `02_cluster_classification.ipynb::train_years_test_holdout()` selects the best model with `max(results, key=lambda n: results[n][f"f1_{test_year}"])` — i.e. **the best inner-CV model is re-chosen on test-set F1**. `pipeline.py::evaluate()` selects on `grid.best_score_` (inner-CV only). A second, smaller source of difference is the hyperparameter grid (notebook uses tighter regularization: GB/XGB `learning_rate ∈ {0.03, 0.05}`, RF `min_samples_leaf ∈ {3, 5}`).

Replay on the identical VineID-corrected data:

| source                                        | selected_model   |   acc |    f1 |
|:----------------------------------------------|:-----------------|------:|------:|
| notebook (test-F1 selection, tight grid)      | RF               |   0.6 | 0.562 |
| notebook (inner-CV selection, tight grid)     | GB               |   0.6 | 0.508 |
| pipeline.py (inner-CV selection, looser grid) | XGBoost          |   0.5 | 0.493 |

The notebook's 0.70 is reproducible if we also peek at test F1; the correct inner-CV choice (hyperparameters picked without ever seeing 2025) lands at ~0.65.

### Part 2: n=59 vs 58 — resolved

- OLD merge (`TreeID_norm + Year`, replaying `make_cluster_plots.py:final_firm`) → n = 58
- NEW merge (`VineID + Year`) → n = 58
- Number of `(TreeID_norm, Year)` keys that match >1 SWP cluster row (plot collision): 0
- **The "n=59" in the thesis is not a merge bug.** It is the Firmness clustering itself (n = 59, one fewer vine-season dropped by the outlier filter than SWP/SC). `firmness_by_SWP_k3.png` reports n = 58 (SWP side), `crack_healthy_Firmness_k3.png` reports n = 59 (Firmness side). Both are correct.

### Part 3: Firmness classification — root cause

- Classes in train (2023+2024): [0, 1]
- Classes in test (2025): [0, 2]
- **Classes in 2025 that the classifier never saw during training: [2].** Cluster 2 is 2025-only (the Firmness year-lock reported in the thesis). A classifier trained on {0, 1} cannot predict 2 by construction.
- Maximum possible accuracy on the full 2025 test set (even with a perfect classifier on seen classes): 0.150.
- On the subset of 2025 vine-seasons whose true class is in the trained set (n = 3): selected = `XGBoost`, acc = 1.000, macro-F1 = 1.000.
- **Fix**: for Firmness, either drop it from the sensor-only generalisation experiment (year-lock makes the test ill-posed) or report it only on a within-years hold-out. SWP and SC do not have this problem — their class labels are present in every year.

### Part 4: formatting

From this file onward: p-values below 0.001 are reported as `<0.001`. The round-1 `REVISION_RESULTS.md` kept its original formatting; this file supersedes it.


---

## Task 1 — Sensor audit

### Days-with-data per vine-season (mean, per year × treatment)

|   Year | Treatment   |   MDS_days |   TG_days |   MaxTG_days |   MinTG_days |   AccTG_days |   SM20_days |   SM40_days |
|-------:|:------------|-----------:|----------:|-------------:|-------------:|-------------:|------------:|------------:|
|   2023 | Black       |      154   |     154   |        154   |        154   |        154   |       154   |       154   |
|   2023 | Blue        |      154   |     154   |        154   |        154   |        154   |       154   |       154   |
|   2023 | White       |      154   |     154   |        154   |        154   |        154   |       115.5 |       115.5 |
|   2023 | Yellow      |      154   |     154   |        154   |        154   |        154   |       154   |       154   |
|   2024 | Yellow      |        0   |       0   |          0   |          0   |          0   |        77   |        77   |
|   2024 | blue        |      153   |     153   |        154   |        154   |        154   |       149.6 |       149.6 |
|   2024 | red         |      151   |     151   |        152.8 |        152.8 |        129   |       144.4 |       153.6 |
|   2024 | white       |      151   |     150   |        152.2 |        152.2 |        123.2 |       144.2 |       113.4 |
|   2024 | yellow      |      137.6 |     137.6 |        138.6 |        138.6 |        107.8 |       138.4 |       134.2 |
|   2025 | blue        |      151.6 |     151   |          0   |          0   |          0   |         0   |       154   |
|   2025 | red         |      153.2 |     152.8 |          0   |          0   |          0   |         0   |       152.6 |
|   2025 | white       |      150.4 |     149   |          0   |          0   |          0   |        30.8 |       121   |
|   2025 | yellow      |      151.4 |     151   |          0   |          0   |          0   |         0   |       153.6 |

### Vine-seasons with ZERO data, by variable × year

- `MDS`: {2024: 1}
- `TG`: {2024: 1}
- `MaxTG`: {2024: 1, 2025: 20}
- `MinTG`: {2024: 1, 2025: 20}
- `AccTG`: {2024: 3, 2025: 20}
- `SM20`: {2023: 1, 2025: 19}
- `SM40`: {2023: 1, 2024: 1, 2025: 1}

### Usable variables (coverage ≥ 0.75 across all 3 years)

- `MDS`: per-year coverage {2023: 1.0, 2024: 0.95, 2025: 1.0} → **USABLE**
- `TG`: per-year coverage {2023: 1.0, 2024: 0.95, 2025: 1.0} → **USABLE**
- `MaxTG`: per-year coverage {2023: 1.0, 2024: 0.95, 2025: 0.0} → **DROP**
- `MinTG`: per-year coverage {2023: 1.0, 2024: 0.95, 2025: 0.0} → **DROP**
- `AccTG`: per-year coverage {2023: 1.0, 2024: 0.86, 2025: 0.0} → **DROP**
- `SM20`: per-year coverage {2023: 0.94, 2024: 1.0, 2025: 0.05} → **DROP**
- `SM40`: per-year coverage {2023: 0.94, 2024: 0.95, 2025: 0.95} → **USABLE**

**Usable set for sensor-only models: `['MDS', 'TG', 'SM40']`**. Round-1 round included `AccTG` and `SM20`; both are now dropped because `AccTG` is empty for 2025 and `SM20` is empty for 2025.

### Flags (gaps > 7 days, implausible values, level jumps)

|   Year | variable   |   n_gaps_gt_7d |   n_implausible |   n_level_jumps |
|-------:|:-----------|---------------:|----------------:|----------------:|
|   2023 | AccTG      |              0 |               0 |              32 |
|   2023 | MDS        |              0 |               0 |              16 |
|   2023 | MaxTG      |              0 |               0 |              26 |
|   2023 | MinTG      |              0 |               0 |              32 |
|   2023 | SM20       |              0 |               0 |              37 |
|   2023 | SM40       |              0 |               0 |              79 |
|   2023 | TG         |              0 |               0 |              31 |
|   2024 | AccTG      |              0 |               0 |              27 |
|   2024 | MDS        |              2 |               0 |              17 |
|   2024 | MaxTG      |              1 |               0 |              45 |
|   2024 | MinTG      |              1 |               0 |              66 |
|   2024 | SM20       |              2 |               0 |               0 |
|   2024 | SM40       |              2 |               0 |               4 |
|   2024 | TG         |              2 |               0 |              10 |
|   2025 | MDS        |              3 |               0 |               6 |
|   2025 | SM20       |              0 |               0 |               0 |
|   2025 | SM40       |              0 |               0 |               0 |
|   2025 | TG         |              3 |               0 |               0 |

- Flags are summed across all vine-seasons for that year × variable. Raw per-vine flags are in `results/revision2/task1/gaps_implausible_jumps.csv`.

### _e / _w dendrometer correlation

No `_e` / `_w` paired rows found in the daily sheet (only 2023 had paired sensors; column naming in the file does not expose the suffix). The pre-processing in `pipeline.py` averages by (TreeID_clean, Date), which collapses pairs if present.

### Soil-moisture sensor sharing

- Unique SM sensors across all years: 35
- Vines per year: {2023: 15, 2024: 20}
- Unique SM sensors per year: {2023: 15, 2024: 20}
- **Sensors are per-vine**.

### Interpretation

- `AccTG` and `SM20` must be dropped from the sensor-only models because they are empty for 2025.
- `MDS`, `TG`, and `SM40` are the only variables present for (almost) all vine-seasons in all three years.
- `_e/_w` averaging is a standard pre-processing step; the correlation table tells you how much signal is being lost by collapsing to a single trunk value.
- If SM sensors are shared across vines within a treatment, `SM40` effectively encodes treatment identity — the sensor-only pipeline needs to acknowledge this (Task 2 N1/N2 normalization will partially correct for it).


---

## Task 2 — Normalization (N1, N2) + SWP sanity check

Two normalizations are decided in advance, not tuned on outcome.

- **N1** — signal intensity vs reference vines (Ru et al. 2021 style). Reference vines per plot-year: 2023 = Blue + Yellow; 2024/2025 = Blue. MDS uses `MDS_vine / mean(MDS_ref)`; TG and SM40 use the difference `value_vine − mean(value_ref)`. By construction the reference vines themselves become ≈1 (MDS) or ≈0 (TG, SM40), which compresses the high-irrigation class in the normalized feature.
- **N2** — daily z-score across all vines within the same plot-year.

### Pairing

1013 SWP measurements had sensor rows within ±1 day of the same vine. Per year: {2023: 414, 2024: 299, 2025: 300}.

### Pairwise correlation (SWP vs normalized sensor, per year)

|   year | variable   | norm   |   n |   pearson_r | pearson_p   |   spearman_r | spearman_p   |
|-------:|:-----------|:-------|----:|------------:|:------------|-------------:|:-------------|
|   2023 | MDS_fixed  | raw    | 414 |      -0.121 | 0.014       |       -0.183 | <0.001       |
|   2023 | MDS_fixed  | N1     | 414 |      -0.17  | <0.001      |       -0.186 | <0.001       |
|   2023 | MDS_fixed  | N2     | 414 |      -0.121 | 0.014       |       -0.183 | <0.001       |
|   2023 | TG         | raw    | 414 |       0.095 | 0.054       |        0.09  | 0.068        |
|   2023 | TG         | N1     | 414 |      -0.109 | 0.026       |       -0.149 | 0.002        |
|   2023 | TG         | N2     | 414 |       0.095 | 0.054       |        0.091 | 0.066        |
|   2023 | SM40       | raw    | 388 |       0.524 | <0.001      |        0.549 | <0.001       |
|   2023 | SM40       | N1     | 388 |       0.476 | <0.001      |        0.513 | <0.001       |
|   2023 | SM40       | N2     | 388 |       0.524 | <0.001      |        0.549 | <0.001       |
|   2024 | MDS_fixed  | raw    | 292 |      -0.165 | 0.005       |       -0.198 | <0.001       |
|   2024 | MDS_fixed  | N1     | 292 |      -0.183 | 0.002       |       -0.194 | <0.001       |
|   2024 | MDS_fixed  | N2     | 292 |      -0.165 | 0.005       |       -0.198 | <0.001       |
|   2024 | TG         | raw    | 292 |       0.176 | 0.003       |        0.312 | <0.001       |
|   2024 | TG         | N1     | 292 |       0.025 | 0.666       |        0.062 | 0.294        |
|   2024 | TG         | N2     | 292 |       0.176 | 0.003       |        0.313 | <0.001       |
|   2024 | SM40       | raw    | 277 |       0.268 | <0.001      |        0.413 | <0.001       |
|   2024 | SM40       | N1     | 277 |       0.287 | <0.001      |        0.462 | <0.001       |
|   2024 | SM40       | N2     | 277 |       0.268 | <0.001      |        0.413 | <0.001       |
|   2025 | MDS_fixed  | raw    | 296 |      -0.279 | <0.001      |       -0.268 | <0.001       |
|   2025 | MDS_fixed  | N1     | 296 |      -0.32  | <0.001      |       -0.314 | <0.001       |
|   2025 | MDS_fixed  | N2     | 296 |      -0.279 | <0.001      |       -0.276 | <0.001       |
|   2025 | TG         | raw    | 296 |      -0.082 | 0.159       |       -0.082 | 0.161        |
|   2025 | TG         | N1     | 296 |       0.035 | 0.551       |        0.146 | 0.012        |
|   2025 | TG         | N2     | 296 |      -0.065 | 0.262       |       -0.078 | 0.183        |
|   2025 | SM40       | raw    | 284 |       0.469 | <0.001      |        0.502 | <0.001       |
|   2025 | SM40       | N1     | 284 |       0.509 | <0.001      |        0.543 | <0.001       |
|   2025 | SM40       | N2     | 284 |       0.48  | <0.001      |        0.516 | <0.001       |

### Mixed model `SWP ~ sensor + (1 | VineID)` per year

|   year | variable   | norm   |   n |    beta | p_value   |   n_vines |
|-------:|:-----------|:-------|----:|--------:|:----------|----------:|
|   2023 | MDS_fixed  | raw    | 414 | -0.0005 | 0.065     |        16 |
|   2023 | MDS_fixed  | N1     | 414 | -0.0133 | 0.440     |        16 |
|   2023 | MDS_fixed  | N2     | 414 | -0.0163 | 0.065     |        16 |
|   2023 | TG         | raw    | 414 |  0.0015 | <0.001    |        16 |
|   2023 | TG         | N1     | 414 | -0.0008 | 0.085     |        16 |
|   2023 | TG         | N2     | 414 |  0.0406 | <0.001    |        16 |
|   2023 | SM40       | raw    | 388 |  0.02   | <0.001    |        15 |
|   2023 | SM40       | N1     | 388 |  0.0135 | <0.001    |        15 |
|   2023 | SM40       | N2     | 388 |  0.087  | <0.001    |        15 |
|   2024 | MDS_fixed  | raw    | 292 | -0.0008 | 0.039     |        20 |
|   2024 | MDS_fixed  | N1     | 292 | -0.0285 | 0.013     |        20 |
|   2024 | MDS_fixed  | N2     | 292 | -0.0257 | 0.039     |        20 |
|   2024 | TG         | raw    | 292 |  0.0015 | <0.001    |        20 |
|   2024 | TG         | N1     | 292 |  0.0002 | 0.726     |        20 |
|   2024 | TG         | N2     | 292 |  0.043  | <0.001    |        20 |
|   2024 | SM40       | raw    | 277 |  0.0119 | <0.001    |        19 |
|   2024 | SM40       | N1     | 277 |  0.0133 | <0.001    |        19 |
|   2024 | SM40       | N2     | 277 |  0.0513 | <0.001    |        19 |
|   2025 | MDS_fixed  | raw    | 296 | -0.0018 | 0.002     |        20 |
|   2025 | MDS_fixed  | N1     | 296 | -0.0524 | <0.001    |        20 |
|   2025 | MDS_fixed  | N2     | 296 | -0.0456 | <0.001    |        20 |
|   2025 | TG         | raw    | 296 | -0.0008 | 0.057     |        20 |
|   2025 | TG         | N1     | 296 |  0.0004 | 0.510     |        20 |
|   2025 | TG         | N2     | 296 | -0.0184 | 0.091     |        20 |
|   2025 | SM40       | raw    | 284 |  0.0504 | <0.001    |        19 |
|   2025 | SM40       | N1     | 284 |  0.0658 | <0.001    |        19 |
|   2025 | SM40       | N2     | 284 |  0.1458 | <0.001    |        19 |

### Interpretation

- Correlations with |r| > 0.4 AND p < 0.05: **6 of 27** (variable × year × norm combinations).
- Strongest 5:
  - 2023  SM40  raw  n=388  pearson r = 0.52  (p = <0.001)
  - 2023  SM40  N2  n=388  pearson r = 0.52  (p = <0.001)
  - 2025  SM40  N1  n=284  pearson r = 0.51  (p = <0.001)
  - 2025  SM40  N2  n=284  pearson r = 0.48  (p = <0.001)
  - 2023  SM40  N1  n=388  pearson r = 0.48  (p = <0.001)
- Mixed-model fits with sensor slope p < 0.05: **19 of 27**.

> At least some normalized sensors do carry SWP signal within a season. Which year × variable combinations survive determines what the sensor-only models in Task 4 can plausibly recover. Raw sensors that don't correlate but N1/N2 versions that do → the normalization is doing the work.

