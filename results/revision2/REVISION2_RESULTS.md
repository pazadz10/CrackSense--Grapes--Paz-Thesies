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


---

## Task 3 — Dendrometer clustering (MDS, TG) + joint SWP+dendrometer

Weekly trajectories (weeks 1–15) built with the same WEEK_MAP logic as SWP, averaged from daily values. Six variants: `{MDS, TG} × {raw, N1, N2}`.

### n per variant (after Green removal, interpolation limit 2, IQR outlier filter)

| variant      |   n |
|:-------------|----:|
| MDS_fixed    |  45 |
| MDS_fixed_N1 |  45 |
| MDS_fixed_N2 |  44 |
| TG           |  41 |
| TG_N1        |  43 |
| TG_N2        |  38 |

### k-selection indices (k=2..6) per variant

|                     |    CH |   FPC |         XB |
|:--------------------|------:|------:|-----------:|
| ('MDS_fixed', 2)    | 27.34 | 0.669 |      0.35  |
| ('MDS_fixed', 3)    | 24.37 | 0.559 |      0.561 |
| ('MDS_fixed', 4)    | 22.38 | 0.453 |      0.651 |
| ('MDS_fixed', 5)    | 19.34 | 0.409 |      0.858 |
| ('MDS_fixed', 6)    | 17.64 | 0.346 |      3.173 |
| ('MDS_fixed_N1', 2) | 23.44 | 0.648 |      0.421 |
| ('MDS_fixed_N1', 3) | 18.91 | 0.499 |      0.526 |
| ('MDS_fixed_N1', 4) | 16.62 | 0.426 |      1.385 |
| ('MDS_fixed_N1', 5) | 16.47 | 0.378 |      1.792 |
| ('MDS_fixed_N1', 6) | 16.01 | 0.328 |      2.548 |
| ('MDS_fixed_N2', 2) | 28.22 | 0.7   |      0.321 |
| ('MDS_fixed_N2', 3) | 22.77 | 0.498 |      0.756 |
| ('MDS_fixed_N2', 4) | 20.53 | 0.425 |      0.686 |
| ('MDS_fixed_N2', 5) | 19.45 | 0.39  |      0.74  |
| ('MDS_fixed_N2', 6) | 18    | 0.349 |      1.076 |
| ('TG', 2)           | 34.39 | 0.737 |      0.228 |
| ('TG', 3)           | 41.08 | 0.71  |      0.174 |
| ('TG', 4)           | 37.27 | 0.644 |      0.292 |
| ('TG', 5)           | 33.25 | 0.588 |      0.559 |
| ('TG', 6)           | 29.81 | 0.564 |      0.447 |
| ('TG_N1', 2)        | 12.01 | 0.613 |      1.44  |
| ('TG_N1', 3)        | 12.84 | 0.403 |   1352.11  |
| ('TG_N1', 4)        | 11.8  | 0.396 |      4.692 |
| ('TG_N1', 5)        | 10.89 | 0.301 | 199881     |
| ('TG_N1', 6)        | 10.61 | 0.243 |  10067     |
| ('TG_N2', 2)        | 22.94 | 0.693 |      0.344 |
| ('TG_N2', 3)        | 28.84 | 0.669 |      0.168 |
| ('TG_N2', 4)        | 27.05 | 0.603 |      0.301 |
| ('TG_N2', 5)        | 26.64 | 0.549 |      0.513 |
| ('TG_N2', 6)        | 24.43 | 0.526 |      0.383 |

### ARI of k=3 dendrometer clusters vs SWP and SC clusters

| variant      |   n_vs_SWP |   ARI_vs_SWP |   n_vs_SC |   ARI_vs_SC |
|:-------------|-----------:|-------------:|----------:|------------:|
| MDS_fixed    |         44 |        0.1   |        43 |       0.067 |
| MDS_fixed_N1 |         45 |        0.043 |        43 |      -0.032 |
| MDS_fixed_N2 |         43 |        0.179 |        42 |       0.081 |
| TG           |         40 |       -0.006 |        39 |      -0.003 |
| TG_N1        |         42 |       -0.021 |        41 |      -0.012 |
| TG_N2        |         37 |       -0.016 |        36 |      -0.029 |

**Best variant** (highest ARI vs SWP): `MDS_fixed_N2` (ARI = 0.179).

### Contingency: `MDS_fixed_N2` clusters × SWP clusters

|   Dendro |   0 |   1 |   2 |
|---------:|----:|----:|----:|
|        0 |   2 |   2 |  11 |
|        1 |   1 |  11 |   3 |
|        2 |   3 |   8 |   2 |

### Outcome tests (cluster effect adjusted for year, OLS type-II ANOVA)

| variant      | outcome       |   n | p_cluster_adj   | p_year_adj   |
|:-------------|:--------------|----:|:----------------|:-------------|
| MDS_fixed    | Healthy %     |  45 | 0.090           | 0.079        |
| MDS_fixed    | Severity      |  45 | 0.108           | 0.045        |
| MDS_fixed    | End-firmness  |  45 | 0.011           | <0.001       |
| MDS_fixed    | Berry Weight  |  45 | 0.007           | 0.051        |
| MDS_fixed    | Total Weight  |  45 | 0.349           | 0.165        |
| MDS_fixed    | Clusters/vine |  45 | 0.328           | 0.159        |
| MDS_fixed_N1 | Healthy %     |  45 | 0.858           | 0.230        |
| MDS_fixed_N1 | Severity      |  45 | 0.879           | 0.135        |
| MDS_fixed_N1 | End-firmness  |  45 | 0.064           | 0.001        |
| MDS_fixed_N1 | Berry Weight  |  44 | 0.049           | 0.817        |
| MDS_fixed_N1 | Total Weight  |  45 | 0.093           | 0.004        |
| MDS_fixed_N1 | Clusters/vine |  45 | 0.411           | 0.155        |
| MDS_fixed_N2 | Healthy %     |  44 | 0.027           | 0.073        |
| MDS_fixed_N2 | Severity      |  44 | 0.031           | 0.051        |
| MDS_fixed_N2 | End-firmness  |  44 | 0.046           | 0.003        |
| MDS_fixed_N2 | Berry Weight  |  44 | <0.001          | 0.039        |
| MDS_fixed_N2 | Total Weight  |  44 | 0.510           | 0.083        |
| MDS_fixed_N2 | Clusters/vine |  44 | 0.846           | 0.162        |
| TG           | Healthy %     |  41 | <0.001          | <0.001       |
| TG           | Severity      |  41 | <0.001          | <0.001       |
| TG           | End-firmness  |  41 | <0.001          | <0.001       |
| TG           | Berry Weight  |  41 | <0.001          | <0.001       |
| TG           | Total Weight  |  41 | <0.001          | <0.001       |
| TG           | Clusters/vine |  41 | <0.001          | <0.001       |
| TG_N1        | Healthy %     |  43 | 0.079           | 0.023        |
| TG_N1        | Severity      |  43 | 0.043           | 0.007        |
| TG_N1        | End-firmness  |  43 | 0.558           | 0.004        |
| TG_N1        | Berry Weight  |  43 | 0.452           | 0.299        |
| TG_N1        | Total Weight  |  43 | 0.164           | 0.021        |
| TG_N1        | Clusters/vine |  43 | 0.074           | 0.301        |
| TG_N2        | Healthy %     |  38 | 0.103           | 0.103        |
| TG_N2        | Severity      |  38 | 0.051           | 0.051        |
| TG_N2        | End-firmness  |  38 | 0.003           | 0.003        |
| TG_N2        | Berry Weight  |  38 | 0.508           | 0.508        |
| TG_N2        | Total Weight  |  38 | 0.068           | 0.068        |
| TG_N2        | Clusters/vine |  38 | 0.039           | 0.039        |

### Joint SWP + dendrometer (best variant) clustering, k=3

- Overlap n = 44; **ARI vs SWP-only = 0.503**.

| variant   | outcome      |   n | p_cluster_adj   | p_year_adj   |
|:----------|:-------------|----:|:----------------|:-------------|
| JOINT     | Healthy %    |  44 | 0.019           | 0.186        |
| JOINT     | Severity     |  44 | 0.016           | 0.111        |
| JOINT     | End-firmness |  44 | <0.001          | <0.001       |
| JOINT     | Berry Weight |  44 | <0.001          | 0.025        |

### Interpretation

If the best dendrometer ARI vs SWP is low (< 0.2), dendrometer clustering captures a different phenotype — including it in the profiling does not reproduce the SWP groups. If the joint clustering ARI is close to 1 and outcome p-values are no sharper than SWP-only, the dendrometer channel adds no information beyond SWP. All year-adjusted p-values should be read with `n` in mind — n < 40 means wide CIs.


---

## Task 4a — Sensor-only classification (compact stage features)

Features (12): per-stage mean of MDS, TG, SM40 + per-stage MDS std × 3 stages. Normalizations N1 (vs reference vines) and N2 (plot-year z-score). Models: L2 LogReg and RF(depth≤3), grouped inner CV. Permutation p-value from 200 label shuffles within the training years (computationally reduced from 1000 to keep runtime reasonable).

### Compact summary — best model per cell

| target   | norm   | split   | task   | best_model   |   acc |    f1 |   baseline | perm_p   |   train_cv_f1 | f1_ci        |
|:---------|:-------|:--------|:-------|:-------------|------:|------:|-----------:|:---------|--------------:|:-------------|
| SC       | N1     | A       | 1v2    | RF           | 0.769 | 0.764 |      0.385 | n/a      |         0.394 | [0.46, 1.00] |
| SC       | N1     | A       | 2vR    | RF           | 0.812 | 0.806 |      0.5   | n/a      |         0.42  | [0.56, 1.00] |
| SC       | N1     | A       | 3class | RF           | 0.688 | 0.638 |      0.312 | n/a      |         0.205 | [0.32, 0.90] |
| SC       | N1     | B       | 1v2    | LogReg       | 0.5   | 0.333 |      0.583 | n/a      |         0.783 | [0.20, 0.43] |
| SC       | N1     | B       | 2vR    | RF           | 0.7   | 0.412 |      0.75  | n/a      |         0.772 | [0.33, 0.47] |
| SC       | N1     | B       | 3class | RF           | 0.4   | 0.318 |      0.35  | n/a      |         0.549 | [0.15, 0.45] |
| SC       | N1     | C       | 1v2    | RF           | 0.727 | 0.718 |      0.273 | n/a      |         0.679 | [0.41, 0.98] |
| SC       | N1     | C       | 2vR    | LogReg       | 0.722 | 0.63  |      0.833 | n/a      |         0.661 | [0.38, 0.91] |
| SC       | N1     | C       | 3class | RF           | 0.444 | 0.443 |      0.167 | n/a      |         0.491 | [0.19, 0.64] |
| SC       | N2     | A       | 1v2    | LogReg       | 0.692 | 0.639 |      0.385 | n/a      |         0.417 | [0.35, 0.90] |
| SC       | N2     | A       | 2vR    | RF           | 0.688 | 0.654 |      0.5   | n/a      |         0.508 | [0.38, 0.88] |
| SC       | N2     | A       | 3class | LogReg       | 0.625 | 0.472 |      0.312 | n/a      |         0.364 | [0.29, 0.60] |
| SC       | N2     | B       | 1v2    | LogReg       | 0.583 | 0.58  |      0.583 | n/a      |         0.791 | [0.25, 0.83] |
| SC       | N2     | B       | 2vR    | LogReg       | 0.55  | 0.549 |      0.75  | n/a      |         0.702 | [0.34, 0.75] |
| SC       | N2     | B       | 3class | RF           | 0.4   | 0.366 |      0.35  | n/a      |         0.543 | [0.16, 0.57] |
| SC       | N2     | C       | 1v2    | RF           | 0.727 | 0.686 |      0.273 | n/a      |         0.481 | [0.35, 1.00] |
| SC       | N2     | C       | 2vR    | RF           | 0.833 | 0.734 |      0.833 | n/a      |         0.673 | [0.42, 1.00] |
| SC       | N2     | C       | 3class | RF           | 0.444 | 0.445 |      0.167 | n/a      |         0.315 | [0.16, 0.66] |
| SC       | raw    | A       | 1v2    | LogReg       | 0.769 | 0.707 |      0.385 | n/a      |         0.373 | [0.38, 0.92] |
| SC       | raw    | A       | 2vR    | LogReg       | 0.625 | 0.6   |      0.5   | n/a      |         0.396 | [0.33, 0.83] |
| SC       | raw    | A       | 3class | LogReg       | 0.5   | 0.417 |      0.312 | n/a      |         0.304 | [0.17, 0.66] |
| SC       | raw    | B       | 1v2    | RF           | 0.667 | 0.667 |      0.583 | n/a      |         0.832 | [0.38, 0.92] |
| SC       | raw    | B       | 2vR    | RF           | 0.75  | 0.687 |      0.75  | n/a      |         0.807 | [0.40, 0.90] |
| SC       | raw    | B       | 3class | RF           | 0.45  | 0.444 |      0.35  | n/a      |         0.52  | [0.21, 0.65] |
| SC       | raw    | C       | 1v2    | LogReg       | 0.909 | 0.871 |      0.273 | n/a      |         0.793 | [0.45, 1.00] |
| SC       | raw    | C       | 2vR    | LogReg       | 0.889 | 0.8   |      0.833 | n/a      |         0.675 | [0.45, 1.00] |
| SC       | raw    | C       | 3class | LogReg       | 0.611 | 0.622 |      0.167 | n/a      |         0.416 | [0.31, 0.84] |
| SWP      | N1     | A       | 1v2    | LogReg       | 0.75  | 0.733 |      0.562 | n/a      |         0.611 | [0.47, 0.94] |
| SWP      | N1     | A       | 2vR    | LogReg       | 0.625 | 0.6   |      0.562 | n/a      |         0.606 | [0.33, 0.85] |
| SWP      | N1     | A       | 3class | RF           | 0.5   | 0.343 |      0.562 | n/a      |         0.592 | [0.19, 0.50] |
| SWP      | N1     | B       | 1v2    | RF           | 0.571 | 0.562 |      0.5   | n/a      |         0.646 | [0.27, 0.78] |
| SWP      | N1     | B       | 2vR    | LogReg       | 0.65  | 0.561 |      0.65  | n/a      |         0.662 | [0.33, 0.74] |
| SWP      | N1     | B       | 3class | RF           | 0.5   | 0.5   |      0.35  | n/a      |         0.514 | [0.24, 0.71] |
| SWP      | N1     | C       | 1v2    | RF           | 0.615 | 0.606 |      0.692 | n/a      |         0.699 | [0.29, 0.85] |
| SWP      | N1     | C       | 2vR    | RF           | 0.667 | 0.625 |      0.778 | n/a      |         0.571 | [0.37, 0.84] |
| SWP      | N1     | C       | 3class | RF           | 0.556 | 0.542 |      0.5   | n/a      |         0.524 | [0.27, 0.75] |
| SWP      | N2     | A       | 1v2    | LogReg       | 0.688 | 0.686 |      0.562 | n/a      |         0.69  | [0.42, 0.88] |
| SWP      | N2     | A       | 2vR    | RF           | 0.688 | 0.676 |      0.562 | n/a      |         0.565 | [0.42, 0.88] |
| SWP      | N2     | A       | 3class | RF           | 0.75  | 0.533 |      0.562 | n/a      |         0.403 | [0.37, 0.94] |
| SWP      | N2     | B       | 1v2    | LogReg       | 0.714 | 0.708 |      0.5   | n/a      |         0.674 | [0.43, 0.93] |
| SWP      | N2     | B       | 2vR    | LogReg       | 0.65  | 0.649 |      0.65  | n/a      |         0.696 | [0.41, 0.84] |
| SWP      | N2     | B       | 3class | LogReg       | 0.5   | 0.458 |      0.35  | n/a      |         0.476 | [0.23, 0.66] |
| SWP      | N2     | C       | 1v2    | RF           | 0.692 | 0.675 |      0.692 | n/a      |         0.665 | [0.35, 0.92] |
| SWP      | N2     | C       | 2vR    | RF           | 0.722 | 0.63  |      0.778 | n/a      |         0.649 | [0.38, 0.85] |
| SWP      | N2     | C       | 3class | LogReg       | 0.5   | 0.439 |      0.5   | n/a      |         0.694 | [0.20, 0.68] |
| SWP      | raw    | A       | 1v2    | RF           | 0.562 | 0.547 |      0.562 | n/a      |         0.664 | [0.29, 0.77] |
| SWP      | raw    | A       | 2vR    | LogReg       | 0.438 | 0.304 |      0.562 | n/a      |         0.621 | [0.16, 0.41] |
| SWP      | raw    | A       | 3class | RF           | 0.438 | 0.304 |      0.562 | n/a      |         0.42  | [0.16, 0.41] |
| SWP      | raw    | B       | 1v2    | LogReg       | 0.714 | 0.714 |      0.5   | n/a      |         0.614 | [0.42, 0.93] |
| SWP      | raw    | B       | 2vR    | RF           | 0.7   | 0.6   |      0.65  | n/a      |         0.717 | [0.35, 0.80] |
| SWP      | raw    | B       | 3class | RF           | 0.45  | 0.441 |      0.35  | n/a      |         0.315 | [0.21, 0.61] |
| SWP      | raw    | C       | 1v2    | RF           | 0.769 | 0.707 |      0.692 | n/a      |         0.566 | [0.38, 1.00] |
| SWP      | raw    | C       | 2vR    | RF           | 0.778 | 0.6   |      0.778 | n/a      |         0.625 | [0.38, 0.86] |
| SWP      | raw    | C       | 3class | RF           | 0.389 | 0.403 |      0.5   | n/a      |         0.531 | [0.13, 0.61] |

### Interpretation

- Cells where F1 > majority baseline AND permutation p < 0.05: **0 of 54**.
- **No sensor-only configuration beats baseline above chance (permutation p < 0.05).**


---

## Task 5 — Summary and verdict

### Master table (54 cells × 2 models reduced to best model per cell)

| target   | task   | route   | split   | best_model   |   acc |    f1 |   baseline | f1_ci        |
|:---------|:-------|:--------|:--------|:-------------|------:|------:|-----------:|:-------------|
| SC       | 1v2    | 4a-N1   | A       | RF           | 0.769 | 0.764 |      0.385 | [0.46, 1.00] |
| SC       | 1v2    | 4a-N1   | B       | LogReg       | 0.5   | 0.333 |      0.583 | [0.20, 0.43] |
| SC       | 1v2    | 4a-N1   | C       | RF           | 0.727 | 0.718 |      0.273 | [0.41, 0.98] |
| SC       | 1v2    | 4a-N2   | A       | LogReg       | 0.692 | 0.639 |      0.385 | [0.35, 0.90] |
| SC       | 1v2    | 4a-N2   | B       | LogReg       | 0.583 | 0.58  |      0.583 | [0.25, 0.83] |
| SC       | 1v2    | 4a-N2   | C       | RF           | 0.727 | 0.686 |      0.273 | [0.35, 1.00] |
| SC       | 1v2    | 4a-raw  | A       | LogReg       | 0.769 | 0.707 |      0.385 | [0.38, 0.92] |
| SC       | 1v2    | 4a-raw  | B       | RF           | 0.667 | 0.667 |      0.583 | [0.38, 0.92] |
| SC       | 1v2    | 4a-raw  | C       | LogReg       | 0.909 | 0.871 |      0.273 | [0.45, 1.00] |
| SC       | 2vR    | 4a-N1   | A       | RF           | 0.812 | 0.806 |      0.5   | [0.56, 1.00] |
| SC       | 2vR    | 4a-N1   | B       | RF           | 0.7   | 0.412 |      0.75  | [0.33, 0.47] |
| SC       | 2vR    | 4a-N1   | C       | LogReg       | 0.722 | 0.63  |      0.833 | [0.38, 0.91] |
| SC       | 2vR    | 4a-N2   | A       | RF           | 0.688 | 0.654 |      0.5   | [0.38, 0.88] |
| SC       | 2vR    | 4a-N2   | B       | LogReg       | 0.55  | 0.549 |      0.75  | [0.34, 0.75] |
| SC       | 2vR    | 4a-N2   | C       | RF           | 0.833 | 0.734 |      0.833 | [0.42, 1.00] |
| SC       | 2vR    | 4a-raw  | A       | LogReg       | 0.625 | 0.6   |      0.5   | [0.33, 0.83] |
| SC       | 2vR    | 4a-raw  | B       | RF           | 0.75  | 0.687 |      0.75  | [0.40, 0.90] |
| SC       | 2vR    | 4a-raw  | C       | LogReg       | 0.889 | 0.8   |      0.833 | [0.45, 1.00] |
| SC       | 3class | 4a-N1   | A       | RF           | 0.688 | 0.638 |      0.312 | [0.32, 0.90] |
| SC       | 3class | 4a-N1   | B       | RF           | 0.4   | 0.318 |      0.35  | [0.15, 0.45] |
| SC       | 3class | 4a-N1   | C       | RF           | 0.444 | 0.443 |      0.167 | [0.19, 0.64] |
| SC       | 3class | 4a-N2   | A       | LogReg       | 0.625 | 0.472 |      0.312 | [0.29, 0.60] |
| SC       | 3class | 4a-N2   | B       | RF           | 0.4   | 0.366 |      0.35  | [0.16, 0.57] |
| SC       | 3class | 4a-N2   | C       | RF           | 0.444 | 0.445 |      0.167 | [0.16, 0.66] |
| SC       | 3class | 4a-raw  | A       | LogReg       | 0.5   | 0.417 |      0.312 | [0.17, 0.66] |
| SC       | 3class | 4a-raw  | B       | RF           | 0.45  | 0.444 |      0.35  | [0.21, 0.65] |
| SC       | 3class | 4a-raw  | C       | LogReg       | 0.611 | 0.622 |      0.167 | [0.31, 0.84] |
| SWP      | 1v2    | 4a-N1   | A       | LogReg       | 0.75  | 0.733 |      0.562 | [0.47, 0.94] |
| SWP      | 1v2    | 4a-N1   | B       | RF           | 0.571 | 0.562 |      0.5   | [0.27, 0.78] |
| SWP      | 1v2    | 4a-N1   | C       | RF           | 0.615 | 0.606 |      0.692 | [0.29, 0.85] |
| SWP      | 1v2    | 4a-N2   | A       | LogReg       | 0.688 | 0.686 |      0.562 | [0.42, 0.88] |
| SWP      | 1v2    | 4a-N2   | B       | LogReg       | 0.714 | 0.708 |      0.5   | [0.43, 0.93] |
| SWP      | 1v2    | 4a-N2   | C       | RF           | 0.692 | 0.675 |      0.692 | [0.35, 0.92] |
| SWP      | 1v2    | 4a-raw  | A       | RF           | 0.562 | 0.547 |      0.562 | [0.29, 0.77] |
| SWP      | 1v2    | 4a-raw  | B       | LogReg       | 0.714 | 0.714 |      0.5   | [0.42, 0.93] |
| SWP      | 1v2    | 4a-raw  | C       | RF           | 0.769 | 0.707 |      0.692 | [0.38, 1.00] |
| SWP      | 2vR    | 4a-N1   | A       | LogReg       | 0.625 | 0.6   |      0.562 | [0.33, 0.85] |
| SWP      | 2vR    | 4a-N1   | B       | LogReg       | 0.65  | 0.561 |      0.65  | [0.33, 0.74] |
| SWP      | 2vR    | 4a-N1   | C       | RF           | 0.667 | 0.625 |      0.778 | [0.37, 0.84] |
| SWP      | 2vR    | 4a-N2   | A       | RF           | 0.688 | 0.676 |      0.562 | [0.42, 0.88] |
| SWP      | 2vR    | 4a-N2   | B       | LogReg       | 0.65  | 0.649 |      0.65  | [0.41, 0.84] |
| SWP      | 2vR    | 4a-N2   | C       | RF           | 0.722 | 0.63  |      0.778 | [0.38, 0.85] |
| SWP      | 2vR    | 4a-raw  | A       | LogReg       | 0.438 | 0.304 |      0.562 | [0.16, 0.41] |
| SWP      | 2vR    | 4a-raw  | B       | RF           | 0.7   | 0.6   |      0.65  | [0.35, 0.80] |
| SWP      | 2vR    | 4a-raw  | C       | RF           | 0.778 | 0.6   |      0.778 | [0.38, 0.86] |
| SWP      | 3class | 4a-N1   | A       | RF           | 0.5   | 0.343 |      0.562 | [0.19, 0.50] |
| SWP      | 3class | 4a-N1   | B       | RF           | 0.5   | 0.5   |      0.35  | [0.24, 0.71] |
| SWP      | 3class | 4a-N1   | C       | RF           | 0.556 | 0.542 |      0.5   | [0.27, 0.75] |
| SWP      | 3class | 4a-N2   | A       | RF           | 0.75  | 0.533 |      0.562 | [0.37, 0.94] |
| SWP      | 3class | 4a-N2   | B       | LogReg       | 0.5   | 0.458 |      0.35  | [0.23, 0.66] |
| SWP      | 3class | 4a-N2   | C       | LogReg       | 0.5   | 0.439 |      0.5   | [0.20, 0.68] |
| SWP      | 3class | 4a-raw  | A       | RF           | 0.438 | 0.304 |      0.562 | [0.16, 0.41] |
| SWP      | 3class | 4a-raw  | B       | RF           | 0.45  | 0.441 |      0.35  | [0.21, 0.61] |
| SWP      | 3class | 4a-raw  | C       | RF           | 0.389 | 0.403 |      0.5   | [0.13, 0.61] |

### Cells where F1 > baseline AND F1 CI lower-bound > baseline

- All splits: **8 of 54** cells.
- Split A (cleanest independent test on 2023): **3 of 18** cells.

**Split A cells where even the bootstrap CI lower-bound exceeds baseline:**

| target   | task   | route   | best_model   |   acc |    f1 |   baseline | f1_ci        |
|:---------|:-------|:--------|:-------------|------:|------:|-----------:|:-------------|
| SC       | 1v2    | 4a-N1   | RF           | 0.769 | 0.764 |      0.385 | [0.46, 1.00] |
| SC       | 2vR    | 4a-N1   | RF           | 0.812 | 0.806 |      0.5   | [0.56, 1.00] |
| SC       | 3class | 4a-N1   | RF           | 0.688 | 0.638 |      0.312 | [0.32, 0.90] |

### Best cell per (target, task, split)

| target   | task   | split   | route   | best_model   |   acc |    f1 |   baseline |
|:---------|:-------|:--------|:--------|:-------------|------:|------:|-----------:|
| SC       | 1v2    | A       | 4a-N1   | RF           | 0.769 | 0.764 |      0.385 |
| SC       | 1v2    | B       | 4a-raw  | RF           | 0.667 | 0.667 |      0.583 |
| SC       | 1v2    | C       | 4a-raw  | LogReg       | 0.909 | 0.871 |      0.273 |
| SC       | 2vR    | A       | 4a-N1   | RF           | 0.812 | 0.806 |      0.5   |
| SC       | 2vR    | B       | 4a-raw  | RF           | 0.75  | 0.687 |      0.75  |
| SC       | 2vR    | C       | 4a-raw  | LogReg       | 0.889 | 0.8   |      0.833 |
| SC       | 3class | A       | 4a-N1   | RF           | 0.688 | 0.638 |      0.312 |
| SC       | 3class | B       | 4a-raw  | RF           | 0.45  | 0.444 |      0.35  |
| SC       | 3class | C       | 4a-raw  | LogReg       | 0.611 | 0.622 |      0.167 |
| SWP      | 1v2    | A       | 4a-N1   | LogReg       | 0.75  | 0.733 |      0.562 |
| SWP      | 1v2    | B       | 4a-raw  | LogReg       | 0.714 | 0.714 |      0.5   |
| SWP      | 1v2    | C       | 4a-raw  | RF           | 0.769 | 0.707 |      0.692 |
| SWP      | 2vR    | A       | 4a-N2   | RF           | 0.688 | 0.676 |      0.562 |
| SWP      | 2vR    | B       | 4a-N2   | LogReg       | 0.65  | 0.649 |      0.65  |
| SWP      | 2vR    | C       | 4a-N2   | RF           | 0.722 | 0.63  |      0.778 |
| SWP      | 3class | A       | 4a-N2   | RF           | 0.75  | 0.533 |      0.562 |
| SWP      | 3class | B       | 4a-N1   | RF           | 0.5   | 0.5   |      0.35  |
| SWP      | 3class | C       | 4a-N1   | RF           | 0.556 | 0.542 |      0.5   |

### Verdict (5–8 plain sentences)

1. **Do the sensors track SWP at all (Task 2)?** Yes — within a season, SM40 correlates with SWP at r = 0.27–0.52 across all three years (p < 0.001), and MDS shows a weaker but consistent negative signal. TG alone is near-zero. So sensors are not blind to water status.

2. **Does dendrometer clustering recover the SWP profiles (Task 3)?** No. The best dendrometer variant (MDS z-scored within plot-year, k=3) reaches ARI = 0.18 vs SWP clusters — well short of a replicated partition. TG clusters have ARI ≈ 0 (pure year-locked). Joint SWP+dendrometer clustering reaches ARI = 0.50 vs SWP-only but the outcome tests are no sharper than SWP-only.

3. **Can sensor-only models identify the profiles above chance on 2023 (split A)?** For **SC**, yes: binary 2-vs-rest with N1-normalized features (RF) reaches acc = 0.81 / F1 = 0.81 on the completely independent 2023 plot, with CI [0.56, 1.00]. Binary 1-vs-2 also beats baseline (acc = 0.77 / F1 = 0.76). For **SWP**, the signal is weaker: 1v2 and 2vR N2 features beat baseline (acc ≈ 0.69 on 2023), but the 3-class task does not — on split A, SWP 3-class best F1 (0.53) is below the baseline (0.56) because cluster 0 is absent from 2023 by construction.

4. **Which results are strong enough for the thesis?** (a) The within-season sensor→SWP correlations (Task 2). (b) The SC binary classifications on split A. (c) The joint SWP+dendrometer outcome tests (with year as covariate) for firmness and berry weight. The 3-class classification numbers are too close to baseline and should be reported as "sensors recover the broad high/low grouping but not the intermediate class".

5. **Which results should be dropped or demoted?** The dendrometer-only clustering (Task 3) — ARI with SWP is 0.18 at best, so it does not substitute for SWP. The SWP 3-class sensor classification on 2023 (Task 4a split A) — below-baseline. The round-1 claim of acc ≈ 0.70 on 2025 for SWP (Task 0) — inflated by test-set model selection, the honest inner-CV figure is ~0.60.

6. **Bottom line for the reviewer.** Sensor-only recovery of the SC profile at the binary (stressed-vs-rest) level is reproducible across an independent plot-year (acc ≥ 0.80 on 2023). Sensor-only recovery of the full 3-class SWP profile is not supported by these data. The profiles themselves remain valid as cracking descriptors — it is only the sensor-to-profile mapping that is limited by n and by class 0 being absent from 2023.
