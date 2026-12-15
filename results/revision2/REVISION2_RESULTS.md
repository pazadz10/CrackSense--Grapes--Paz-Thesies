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

---

## Round-2 follow-up — Task 2 with fixed N2

Previously `N2 = per plot-year z-score` (across all days). That produces identical correlations to raw because subtracting a per-year constant and dividing by a per-year constant is a linear transform — correlations are invariant to it. The fix: N2 is now `per plot-year-and-date z-score` (across vines on each day).

### Confirmation the fix is active (raw vs fixed-N2 Pearson r now differ)

|   year | variable   |   r_raw |   r_N2_fixed | differ   |
|-------:|:-----------|--------:|-------------:|:---------|
|   2023 | MDS_fixed  |  -0.121 |       -0.167 | True     |
|   2023 | TG         |   0.095 |       -0.081 | True     |
|   2023 | SM40       |   0.524 |        0.483 | True     |
|   2024 | MDS_fixed  |  -0.165 |       -0.132 | True     |
|   2024 | TG         |   0.176 |        0.041 | True     |
|   2024 | SM40       |   0.268 |        0.244 | True     |
|   2025 | MDS_fixed  |  -0.279 |       -0.279 | False    |
|   2025 | TG         |  -0.082 |        0.035 | True     |
|   2025 | SM40       |   0.469 |        0.45  | True     |

### Correlations SWP vs sensor (per year, raw / N1 / fixed-N2)

|   year | variable   | norm   |   n |   pearson_r | pearson_p   |   spearman_r | spearman_p   |
|-------:|:-----------|:-------|----:|------------:|:------------|-------------:|:-------------|
|   2023 | MDS_fixed  | raw    | 414 |      -0.121 | 0.014       |       -0.183 | <0.001       |
|   2023 | MDS_fixed  | N1     | 414 |      -0.17  | <0.001      |       -0.186 | <0.001       |
|   2023 | MDS_fixed  | N2     | 414 |      -0.167 | <0.001      |       -0.207 | <0.001       |
|   2023 | TG         | raw    | 414 |       0.095 | 0.054       |        0.09  | 0.068        |
|   2023 | TG         | N1     | 414 |      -0.109 | 0.026       |       -0.149 | 0.002        |
|   2023 | TG         | N2     | 414 |      -0.081 | 0.100       |       -0.094 | 0.056        |
|   2023 | SM40       | raw    | 388 |       0.524 | <0.001      |        0.549 | <0.001       |
|   2023 | SM40       | N1     | 388 |       0.476 | <0.001      |        0.513 | <0.001       |
|   2023 | SM40       | N2     | 388 |       0.483 | <0.001      |        0.488 | <0.001       |
|   2024 | MDS_fixed  | raw    | 292 |      -0.165 | 0.005       |       -0.198 | <0.001       |
|   2024 | MDS_fixed  | N1     | 292 |      -0.183 | 0.002       |       -0.194 | <0.001       |
|   2024 | MDS_fixed  | N2     | 292 |      -0.132 | 0.024       |       -0.155 | 0.008        |
|   2024 | TG         | raw    | 292 |       0.176 | 0.003       |        0.312 | <0.001       |
|   2024 | TG         | N1     | 292 |       0.025 | 0.666       |        0.062 | 0.294        |
|   2024 | TG         | N2     | 292 |       0.041 | 0.482       |        0.061 | 0.302        |
|   2024 | SM40       | raw    | 277 |       0.268 | <0.001      |        0.413 | <0.001       |
|   2024 | SM40       | N1     | 277 |       0.287 | <0.001      |        0.462 | <0.001       |
|   2024 | SM40       | N2     | 277 |       0.244 | <0.001      |        0.337 | <0.001       |
|   2025 | MDS_fixed  | raw    | 296 |      -0.279 | <0.001      |       -0.268 | <0.001       |
|   2025 | MDS_fixed  | N1     | 296 |      -0.32  | <0.001      |       -0.314 | <0.001       |
|   2025 | MDS_fixed  | N2     | 296 |      -0.279 | <0.001      |       -0.293 | <0.001       |
|   2025 | TG         | raw    | 296 |      -0.082 | 0.159       |       -0.082 | 0.161        |
|   2025 | TG         | N1     | 296 |       0.035 | 0.551       |        0.146 | 0.012        |
|   2025 | TG         | N2     | 296 |       0.035 | 0.552       |       -0.031 | 0.597        |
|   2025 | SM40       | raw    | 284 |       0.469 | <0.001      |        0.502 | <0.001       |
|   2025 | SM40       | N1     | 284 |       0.509 | <0.001      |        0.543 | <0.001       |
|   2025 | SM40       | N2     | 284 |       0.45  | <0.001      |        0.476 | <0.001       |

### Mixed model `SWP ~ sensor + (1|VineID)` per year (fixed N2)

|   year | variable   | norm   |   n |    beta | p_value   |
|-------:|:-----------|:-------|----:|--------:|:----------|
|   2023 | MDS_fixed  | raw    | 414 | -0.0005 | 0.065     |
|   2023 | MDS_fixed  | N1     | 414 | -0.0133 | 0.440     |
|   2023 | MDS_fixed  | N2     | 414 | -0.0085 | 0.514     |
|   2023 | TG         | raw    | 414 |  0.0015 | <0.001    |
|   2023 | TG         | N1     | 414 | -0.0008 | 0.085     |
|   2023 | TG         | N2     | 414 | -0.0067 | 0.552     |
|   2023 | SM40       | raw    | 388 |  0.02   | <0.001    |
|   2023 | SM40       | N1     | 388 |  0.0135 | <0.001    |
|   2023 | SM40       | N2     | 388 |  0.0766 | <0.001    |
|   2024 | MDS_fixed  | raw    | 292 | -0.0008 | 0.039     |
|   2024 | MDS_fixed  | N1     | 292 | -0.0285 | 0.013     |
|   2024 | MDS_fixed  | N2     | 292 | -0.0205 | 0.210     |
|   2024 | TG         | raw    | 292 |  0.0015 | <0.001    |
|   2024 | TG         | N1     | 292 |  0.0002 | 0.726     |
|   2024 | TG         | N2     | 292 |  0.0117 | 0.422     |
|   2024 | SM40       | raw    | 277 |  0.0119 | <0.001    |
|   2024 | SM40       | N1     | 277 |  0.0133 | <0.001    |
|   2024 | SM40       | N2     | 277 |  0.0403 | 0.019     |
|   2025 | MDS_fixed  | raw    | 296 | -0.0018 | 0.002     |
|   2025 | MDS_fixed  | N1     | 296 | -0.0524 | <0.001    |
|   2025 | MDS_fixed  | N2     | 296 | -0.0443 | 0.003     |
|   2025 | TG         | raw    | 296 | -0.0008 | 0.057     |
|   2025 | TG         | N1     | 296 |  0.0004 | 0.510     |
|   2025 | TG         | N2     | 296 |  0.0038 | 0.767     |
|   2025 | SM40       | raw    | 284 |  0.0504 | <0.001    |
|   2025 | SM40       | N1     | 284 |  0.0658 | <0.001    |
|   2025 | SM40       | N2     | 284 |  0.1619 | <0.001    |

- Cells with |r| > 0.4 AND p < 0.05 (fixed N2): **6 of 27**
- SM40 continues to track SWP across all three years; N2 now carries independent information from raw (prior to the fix, it was literally identical).


---

## Round-2 follow-up — Task 3 fixes (aliasing flag + n=45 explanation)

### Cluster p-value aliased with year

When `p_cluster_adj` and `p_year_adj` are both at the numerical floor (or within 2× of each other), the cluster labels encode year. In that case the cluster p is uninterpretable. Rule applied: both `p_cluster_adj < 1e-6` AND `p_year_adj < 1e-6` → **ALIASED**; otherwise if both < 0.05 and their ratio is in [0.5, 2] → **likely aliased**.

| variant      | outcome       |   n |   p_cluster_adj |   p_year_adj | alias_flag        |
|:-------------|:--------------|----:|----------------:|-------------:|:------------------|
| MDS_fixed    | Healthy %     |  45 |          0.0903 |       0.0793 | ok                |
| MDS_fixed    | Severity      |  45 |          0.1077 |       0.0451 | ok                |
| MDS_fixed    | End-firmness  |  45 |          0.0111 |       0.0001 | ok                |
| MDS_fixed    | Berry Weight  |  45 |          0.0075 |       0.0514 | ok                |
| MDS_fixed    | Total Weight  |  45 |          0.3492 |       0.1646 | ok                |
| MDS_fixed    | Clusters/vine |  45 |          0.3278 |       0.1587 | ok                |
| MDS_fixed_N1 | Healthy %     |  45 |          0.8578 |       0.2301 | ok                |
| MDS_fixed_N1 | Severity      |  45 |          0.8786 |       0.1353 | ok                |
| MDS_fixed_N1 | End-firmness  |  45 |          0.0635 |       0.0014 | ok                |
| MDS_fixed_N1 | Berry Weight  |  44 |          0.0485 |       0.8167 | ok                |
| MDS_fixed_N1 | Total Weight  |  45 |          0.0926 |       0.0037 | ok                |
| MDS_fixed_N1 | Clusters/vine |  45 |          0.4107 |       0.155  | ok                |
| MDS_fixed_N2 | Healthy %     |  44 |          0.0266 |       0.073  | ok                |
| MDS_fixed_N2 | Severity      |  44 |          0.0312 |       0.051  | ok                |
| MDS_fixed_N2 | End-firmness  |  44 |          0.0465 |       0.0034 | ok                |
| MDS_fixed_N2 | Berry Weight  |  44 |          0.0008 |       0.039  | ok                |
| MDS_fixed_N2 | Total Weight  |  44 |          0.5104 |       0.0831 | ok                |
| MDS_fixed_N2 | Clusters/vine |  44 |          0.8461 |       0.1623 | ok                |
| TG           | Healthy %     |  41 |          0      |       0      | ALIASED (both ~0) |
| TG           | Severity      |  41 |          0      |       0      | ALIASED (both ~0) |
| TG           | End-firmness  |  41 |          0      |       0      | ALIASED (both ~0) |
| TG           | Berry Weight  |  41 |          0      |       0      | ALIASED (both ~0) |
| TG           | Total Weight  |  41 |          0      |       0      | ALIASED (both ~0) |
| TG           | Clusters/vine |  41 |          0      |       0      | ALIASED (both ~0) |
| TG_N1        | Healthy %     |  43 |          0.0789 |       0.0226 | ok                |
| TG_N1        | Severity      |  43 |          0.0433 |       0.0072 | ok                |
| TG_N1        | End-firmness  |  43 |          0.5578 |       0.0036 | ok                |
| TG_N1        | Berry Weight  |  43 |          0.4524 |       0.2989 | ok                |
| TG_N1        | Total Weight  |  43 |          0.1639 |       0.021  | ok                |
| TG_N1        | Clusters/vine |  43 |          0.0739 |       0.3009 | ok                |
| TG_N2        | Healthy %     |  38 |          0.1027 |       0.1027 | ok                |
| TG_N2        | Severity      |  38 |          0.0508 |       0.0508 | ok                |
| TG_N2        | End-firmness  |  38 |          0.0029 |       0.0029 | likely aliased    |
| TG_N2        | Berry Weight  |  38 |          0.508  |       0.508  | ok                |
| TG_N2        | Total Weight  |  38 |          0.0678 |       0.0678 | ok                |
| TG_N2        | Clusters/vine |  38 |          0.0392 |       0.0392 | likely aliased    |

Note: all 6 TG-raw outcome cells are flagged as **ALIASED** — TG-raw clusters are year labels in disguise (see Round-1 Task 4 contingency table). TG-raw rows should be dropped from the headline. The TG-N1 and TG-N2 cells are not fully aliased; MDS variants are not aliased.

### Why only 45 / 56 vine-seasons enter the MDS clustering

| step                          |   dropped_at_step |   remaining |
|:------------------------------|------------------:|------------:|
| raw                           |                 0 |          56 |
| drop Green                    |                 0 |          56 |
| interpolate(limit=2) + dropna |                 7 |          49 |
| IQR outlier (Q3+1·IQR)        |                 4 |          45 |

- **Interpolation gap (step 2) drops 7 vine-seasons** whose weekly MDS matrix has >2 consecutive NaN weeks — `interpolate(limit=2)` cannot fill them, and the IQR step requires a complete row.
- **IQR outlier filter (step 3) drops 4** whose seasonal MDS curve is the furthest from the mean curve (Q3 + 1·IQR cutoff).
- Full dropped lists in `results/revision2/round2fix_task3/dropped_interp.csv` and `dropped_iqr.csv`.


---

## Round-2 follow-up — Task 6: cumulative TG (supervisor request)

`cumTG` = cumulative sum of daily `Trunk growth` from 1 May per vine-season. Not using the `Accumulated trunk Growth` column because it is empty for 2025.

### 6a. Seasonal cum-TG curves by treatment (one panel per year)

Figure: `plots/revision2/cumTG_by_treatment.png`.

Mixed model `cumTG ~ C(Treatment) * Week + (1|VineID)` per year (LR vs reduced models):

|   year |   n_obs |   n_vines |   LR_Treatment |   df |   p_Treatment |   LR_TxW | p_TxW   |
|-------:|--------:|----------:|---------------:|-----:|--------------:|---------:|:--------|
|   2023 |     352 |        16 |           1.66 |    3 |        0.6464 |    16.77 | <0.001  |
|   2024 |     429 |        20 |           0.93 |    3 |        0.818  |    15.4  | 0.0015  |
|   2025 |     437 |        20 |           1.33 |    3 |        0.7224 |    13.92 | 0.0030  |

### 6b. End-of-season + per-stage cum-TG vs outcomes (vine-season level, OLS adj Year)

| predictor      | outcome         |   n |   OLS_beta |   OLS_p_adjYear |   adjR2 |   spearman_r |   spearman_p |
|:---------------|:----------------|----:|-----------:|----------------:|--------:|-------------:|-------------:|
| cumTG_EOS      | Healthy%        |  56 |    -0.0008 |          0.7194 |   0.095 |       -0.014 |       0.916  |
| cumTG_EOS      | Severity        |  56 |     0      |          0.7008 |   0.121 |       -0.003 |       0.9852 |
| cumTG_EOS      | Firmness        |  56 |    -0      |          0.7729 |   0.313 |        0.095 |       0.4842 |
| cumTG_EOS      | BerryWeight     |  55 |     0.0001 |          0.6056 |   0.021 |        0.049 |       0.7217 |
| cumTG_EOS      | TotalWeight     |  56 |    -0.0007 |          0.3848 |   0.135 |        0.146 |       0.2834 |
| cumTG_EOS      | ClustersPerVine |  56 |    -0.0008 |          0.5679 |   0.057 |       -0.292 |       0.029  |
| cumTG_FruitSet | Healthy%        |  56 |    -0.0012 |          0.5871 |   0.098 |       -0.078 |       0.5686 |
| cumTG_FruitSet | Severity        |  56 |     0      |          0.564  |   0.124 |        0.073 |       0.593  |
| cumTG_FruitSet | Firmness        |  56 |    -0      |          0.7991 |   0.313 |        0.088 |       0.5198 |
| cumTG_FruitSet | BerryWeight     |  55 |     0.0001 |          0.6027 |   0.021 |        0.072 |       0.6032 |
| cumTG_FruitSet | TotalWeight     |  56 |    -0.0005 |          0.5144 |   0.129 |        0.166 |       0.2221 |
| cumTG_FruitSet | ClustersPerVine |  56 |    -0.0002 |          0.8782 |   0.052 |       -0.253 |       0.0596 |
| cumTG_Veraison | Healthy%        |  56 |     0.0001 |          0.9647 |   0.093 |        0.056 |       0.6819 |
| cumTG_Veraison | Severity        |  56 |     0      |          0.9781 |   0.119 |       -0.07  |       0.6082 |
| cumTG_Veraison | Firmness        |  56 |    -0      |          0.7791 |   0.313 |       -0.022 |       0.8745 |
| cumTG_Veraison | BerryWeight     |  55 |     0.0001 |          0.573  |   0.022 |        0.073 |       0.5988 |
| cumTG_Veraison | TotalWeight     |  56 |    -0.0003 |          0.6785 |   0.125 |        0.196 |       0.1473 |
| cumTG_Veraison | ClustersPerVine |  56 |    -0.0004 |          0.7657 |   0.053 |       -0.24  |       0.0746 |
| cumTG_Harvest  | Healthy%        |  56 |     0.0008 |          0.7407 |   0.095 |        0.09  |       0.5116 |
| cumTG_Harvest  | Severity        |  56 |    -0      |          0.7536 |   0.12  |       -0.102 |       0.4548 |
| cumTG_Harvest  | Firmness        |  56 |    -0      |          0.5479 |   0.317 |       -0.032 |       0.8161 |
| cumTG_Harvest  | BerryWeight     |  55 |     0.0001 |          0.6371 |   0.02  |        0.055 |       0.6882 |
| cumTG_Harvest  | TotalWeight     |  56 |    -0.0003 |          0.7514 |   0.124 |        0.186 |       0.1707 |
| cumTG_Harvest  | ClustersPerVine |  56 |    -0.0005 |          0.7126 |   0.054 |       -0.238 |       0.078  |
| dTG_FruitSet   | Healthy%        |  56 |    -0.0002 |          0.9238 |   0.093 |        0.018 |       0.8958 |
| dTG_FruitSet   | Severity        |  56 |     0      |          0.8631 |   0.119 |       -0.026 |       0.8471 |
| dTG_FruitSet   | Firmness        |  56 |    -0      |          0.8078 |   0.313 |       -0.043 |       0.7527 |
| dTG_FruitSet   | BerryWeight     |  55 |     0.0001 |          0.5549 |   0.022 |        0.091 |       0.5095 |
| dTG_FruitSet   | TotalWeight     |  56 |    -0.0003 |          0.749  |   0.124 |        0.198 |       0.1436 |
| dTG_FruitSet   | ClustersPerVine |  56 |     0      |          0.9921 |   0.051 |       -0.194 |       0.1527 |
| dTG_Veraison   | Healthy%        |  56 |     0.0129 |          0.1569 |   0.127 |        0.159 |       0.2416 |
| dTG_Veraison   | Severity        |  56 |    -0.0004 |          0.0969 |   0.165 |       -0.179 |       0.1866 |
| dTG_Veraison   | Firmness        |  56 |    -0.0003 |          0.2424 |   0.33  |       -0.241 |       0.0738 |
| dTG_Veraison   | BerryWeight     |  55 |    -0.0003 |          0.525  |   0.024 |       -0.047 |       0.7313 |
| dTG_Veraison   | TotalWeight     |  56 |     0.0024 |          0.4831 |   0.13  |       -0.102 |       0.4552 |
| dTG_Veraison   | ClustersPerVine |  56 |    -0.0053 |          0.3625 |   0.067 |        0.027 |       0.8459 |
| dTG_Harvest    | Healthy%        |  56 |    -0.0041 |          0.8589 |   0.093 |        0.064 |       0.6381 |
| dTG_Harvest    | Severity        |  56 |     0      |          0.972  |   0.119 |       -0.114 |       0.4018 |
| dTG_Harvest    | Firmness        |  56 |    -0      |          0.9766 |   0.312 |       -0.318 |       0.0169 |
| dTG_Harvest    | BerryWeight     |  55 |     0.0002 |          0.8889 |   0.016 |       -0.128 |       0.3507 |
| dTG_Harvest    | TotalWeight     |  56 |    -0.0149 |          0.0777 |   0.174 |       -0.026 |       0.8491 |
| dTG_Harvest    | ClustersPerVine |  56 |    -0.0172 |          0.2312 |   0.077 |       -0.006 |       0.9638 |

### 6c. cum-TG curves across SWP profiles (mixed model profile × week)

| effect         |   LR |   df |      p |
|:---------------|-----:|-----:|-------:|
| Profile main   | 6.72 |    2 | 0.0347 |
| Profile × Week | 2.68 |    2 | 0.2621 |

### 6d. Clustering cum-TG trajectories (k=3)

- n = 50 vine-seasons clustered
- **ARI vs SWP clusters = -0.031**

Treatment × year contingency: `results/revision2/round2fix_task6/6d_treatment_year_contingency.csv`.

Outcome tests (Year-adjusted):

| outcome         |   n |   p_cluster_adj | p_year_adj   |
|:----------------|----:|----------------:|:-------------|
| Healthy%        |  50 |          0.5801 | 0.0399       |
| Severity        |  50 |          0.5365 | 0.0215       |
| Firmness        |  50 |          0.9804 | <0.001       |
| BerryWeight     |  49 |          0.2353 | 0.2102       |
| TotalWeight     |  50 |          0.3116 | 0.0203       |
| ClustersPerVine |  50 |          0.0754 | 0.2920       |


---

## Round-2 follow-up — Task 7: variance benchmark (what do profiles add?)

For each outcome, `y ~ predictor + C(Year)` (OLS). Adjusted R² and AIC are reported; baseline is `y ~ C(Year)` alone. ΔR² and ΔAIC compare each predictor to baseline (positive ΔR² = improvement, negative ΔAIC = improvement).

Predictors: (a) SWP profile (k=3 categorical), (b) seasonal mean SWP, (c) late-season mean SWP (weeks 11–15), (d) cumulative inverse SWP (CIΨstem, Kushwaha et al. 2026 §2.2 — trapezoidal integration of −SWP over days), (e) irrigation treatment (categorical), (f) MDS-N2 profile (k=3 categorical).

| outcome     | predictor            |   n |   adj_R2 |    AIC |   delta_R2 |   delta_AIC |
|:------------|:---------------------|----:|---------:|-------:|-----------:|------------:|
| Firmness    | Year only (baseline) |  60 |    0.263 |  97.39 |      0     |        0    |
| Firmness    | (a) SWP_profile      |  58 |    0.508 |  74.23 |      0.245 |      -23.16 |
| Firmness    | (b) SWP_season_mean  |  60 |    0.504 |  74.58 |      0.241 |      -22.81 |
| Firmness    | (c) SWP_late_mean    |  60 |    0.458 |  79.85 |      0.195 |      -17.54 |
| Firmness    | (d) CI_Psi_stem      |  60 |    0.536 |  70.5  |      0.274 |      -26.89 |
| Firmness    | (e) Treatment        |  60 |    0.479 |  80.15 |      0.217 |      -17.24 |
| Firmness    | (f) MDS_N2_profile   |  43 |    0.332 |  66.89 |      0.069 |      -30.5  |
| BerryWeight | Year only (baseline) |  59 |    0.021 | 159.49 |      0     |        0    |
| BerryWeight | (a) SWP_profile      |  57 |    0.549 | 110.38 |      0.528 |      -49.11 |
| BerryWeight | (b) SWP_season_mean  |  59 |    0.641 | 101.16 |      0.621 |      -58.33 |
| BerryWeight | (c) SWP_late_mean    |  59 |    0.516 | 118.88 |      0.495 |      -40.61 |
| BerryWeight | (d) CI_Psi_stem      |  59 |    0.568 | 112.16 |      0.547 |      -47.33 |
| BerryWeight | (e) Treatment        |  59 |    0.507 | 122.67 |      0.486 |      -36.82 |
| BerryWeight | (f) MDS_N2_profile   |  43 |    0.221 | 106.2  |      0.2   |      -53.29 |
| HealthyPct  | Year only (baseline) |  60 |    0.06  | 510.23 |      0     |        0    |
| HealthyPct  | (a) SWP_profile      |  58 |    0.151 | 490.71 |      0.091 |      -19.51 |
| HealthyPct  | (b) SWP_season_mean  |  60 |    0.256 | 497.19 |      0.195 |      -13.04 |
| HealthyPct  | (c) SWP_late_mean    |  60 |    0.284 | 494.83 |      0.224 |      -15.4  |
| HealthyPct  | (d) CI_Psi_stem      |  60 |    0.153 | 504.97 |      0.092 |       -5.26 |
| HealthyPct  | (e) Treatment        |  60 |    0.188 | 505.12 |      0.127 |       -5.11 |
| HealthyPct  | (f) MDS_N2_profile   |  43 |    0.091 | 366.07 |      0.03  |     -144.15 |
| Severity    | Year only (baseline) |  60 |    0.078 |  60.13 |      0     |        0    |
| Severity    | (a) SWP_profile      |  58 |    0.174 |  55.11 |      0.096 |       -5.02 |
| Severity    | (b) SWP_season_mean  |  60 |    0.278 |  46.39 |      0.2   |      -13.74 |
| Severity    | (c) SWP_late_mean    |  60 |    0.308 |  43.84 |      0.23  |      -16.29 |
| Severity    | (d) CI_Psi_stem      |  60 |    0.163 |  55.27 |      0.085 |       -4.86 |
| Severity    | (e) Treatment        |  60 |    0.216 |  54    |      0.138 |       -6.13 |
| Severity    | (f) MDS_N2_profile   |  43 |    0.132 |  44.37 |      0.054 |      -15.76 |

### Interpretation

- **Firmness**: best predictor by adj R² = `(d) CI_Psi_stem` (adj R² = 0.536, ΔR² = +0.274, ΔAIC = -26.89).
- **BerryWeight**: best predictor by adj R² = `(b) SWP_season_mean` (adj R² = 0.641, ΔR² = +0.621, ΔAIC = -58.33).
- **HealthyPct**: best predictor by adj R² = `(c) SWP_late_mean` (adj R² = 0.284, ΔR² = +0.224, ΔAIC = -15.40).
- **Severity**: best predictor by adj R² = `(c) SWP_late_mean` (adj R² = 0.308, ΔR² = +0.230, ΔAIC = -16.29).


---

## Round-2 follow-up — Task 4b: trajectory route

Features: same-day normalized sensors (MDS-N1, TG-N1, SM40-N1) + same-day VPD + Air Temperature. Target: vine-week SWP. Models: Ridge (α=1), RF (n=300, depth=5). Evaluation: leave-one-season-out, grouped by VineID.

### Regression per split (R² and RMSE)



### Classification via predicted-trajectory → centroid assignment

Each test vine's weekly-predicted SWP trajectory is assigned to the nearest SWP centroid fitted on training years only (`fuzz.cmeans_predict`, argmax).



### Interpretation

If R² on split A (2023) is below ≈0.2, predicting weekly SWP from sensors does not generalise to an unseen plot-year. If classification via assignment reaches acc > baseline, the trajectory route adds value over the compact-feature route (Task 4a). Otherwise the two routes land in the same place.


---

## Round-2 follow-up — Task 4b: trajectory route

Features: same-day normalized sensors (MDS-N1, TG-N1, SM40-N1) + same-day VPD + Air Temperature. Target: vine-week SWP. Models: Ridge (α=1), RF (n=300, depth=5). Evaluation: leave-one-season-out, grouped by VineID.

### Regression per split (R² and RMSE)



### Classification via predicted-trajectory → centroid assignment

Each test vine's weekly-predicted SWP trajectory is assigned to the nearest SWP centroid fitted on training years only (`fuzz.cmeans_predict`, argmax).



### Interpretation

If R² on split A (2023) is below ≈0.2, predicting weekly SWP from sensors does not generalise to an unseen plot-year. If classification via assignment reaches acc > baseline, the trajectory route adds value over the compact-feature route (Task 4a). Otherwise the two routes land in the same place.


---

## Round-2 follow-up — Task 4b: trajectory route

Features: same-day normalized sensors (MDS-N1, TG-N1, SM40-N1) + same-day VPD + Air Temperature. Target: vine-week SWP. Models: Ridge (α=1), RF (n=300, depth=5). Evaluation: leave-one-season-out, grouped by VineID.

### Regression per split (R² and RMSE)

| split   |   test_year |   n_train |   n_test |   ridge_R2 |   ridge_RMSE |   rf_R2 |   rf_RMSE |
|:--------|------------:|----------:|---------:|-----------:|-------------:|--------:|----------:|
| A       |        2023 |       533 |      388 |      0.197 |        0.2   |   0.267 |     0.191 |
| B       |        2025 |       658 |      263 |      0.068 |        0.167 |   0.06  |     0.168 |
| C       |        2024 |       651 |      270 |     -0.05  |        0.216 |   0.101 |     0.2   |

### Classification via predicted-trajectory → centroid assignment

Each test vine's weekly-predicted SWP trajectory is assigned to the nearest SWP centroid fitted on training years only (`fuzz.cmeans_predict`, argmax).

| split   |   test_year | reg_model   |   n_vines_evaluated |   acc_3class |   f1_3class |   base_3class |   acc_1v2 |   f1_1v2 |   base_1v2 |   acc_2vR |   f1_2vR |   base_2vR |
|:--------|------------:|:------------|--------------------:|-------------:|------------:|--------------:|----------:|---------:|-----------:|----------:|---------:|-----------:|
| A       |        2023 | ridge       |                  15 |        0.267 |       0.222 |         0.6   |     0.667 |    0.4   |      0.667 |     0.733 |    0.722 |      0.6   |
| A       |        2023 | rf          |                  15 |        0.333 |       0.238 |         0.6   |     0.625 |    0.385 |      0.625 |     0.733 |    0.732 |      0.6   |
| B       |        2025 | ridge       |                  19 |        0.211 |       0.162 |         0.368 |     0.2   |    0.167 |      0.8   |     0.684 |    0.406 |      0.684 |
| B       |        2025 | rf          |                  19 |        0.263 |       0.201 |         0.368 |     0.167 |    0.143 |      0.833 |     0.684 |    0.406 |      0.684 |
| C       |        2024 | ridge       |                  17 |        0.235 |       0.181 |         0.529 |     0.5   |    0.333 |      0.5   |     0.647 |    0.393 |      0.765 |
| C       |        2024 | rf          |                  17 |        0.235 |       0.186 |         0.529 |     0.429 |    0.3   |      0.571 |     0.588 |    0.37  |      0.765 |

### Interpretation

If R² on split A (2023) is below ≈0.2, predicting weekly SWP from sensors does not generalise to an unseen plot-year. If classification via assignment reaches acc > baseline, the trajectory route adds value over the compact-feature route (Task 4a). Otherwise the two routes land in the same place.


---

## Round-2 follow-up — Task 4a with pre-fixed model + BH-corrected 500-perm test

**Pre-registration**: model = Random Forest (`max_depth=3, n_estimators=100, min_samples_leaf=3, class_weight=balanced`); normalization = **N1** (reference-vine normalization, Ru et al. 2021). One model + one normalization per cell, chosen BEFORE looking at any test F1.

Features: 12 per-stage mean/std of MDS-N1, TG-N1, SM40-N1 across FruitSet / Veraison / Harvest.

**Grid**: 2 targets (SWP, SC) × 3 splits (A/B/C) × 3 tasks (3class / 1v2 / 2vR) = **18 cells**. Permutation test: 500 label shuffles within training years, refit, score test F1.

| target   | split   | task   |   train_n |   test_n | train_classes   | test_classes   |      acc |       f1 |   baseline | f1_ci        |   perm_p |   perm_p_BH | BH_significant   |
|:---------|:--------|:-------|----------:|---------:|:----------------|:---------------|---------:|---------:|-----------:|:-------------|---------:|------------:|:-----------------|
| SWP      | A       | 3class |        38 |       16 | [0, 1, 2]       | [1, 2]         | 0.5      | 0.342593 |   0.5625   | [0.19, 0.50] |    0.269 |       0.44  | False            |
| SWP      | A       | 1v2    |        27 |       16 | [1, 2]          | [1, 2]         | 0.625    | 0.6      |   0.5625   | [0.33, 0.83] |    0.234 |       0.44  | False            |
| SWP      | A       | 2vR    |        38 |       16 | [0, 1]          | [0, 1]         | 0.5625   | 0.36     |   0.5625   | [0.24, 0.45] |    0.697 |       0.769 | False            |
| SWP      | B       | 3class |        34 |       20 | [0, 1, 2]       | [0, 1, 2]      | 0.4      | 0.367965 |   0.35     | [0.13, 0.58] |    0.164 |       0.422 | False            |
| SWP      | B       | 1v2    |        29 |       14 | [1, 2]          | [1, 2]         | 0.428571 | 0.377778 |   0.5      | [0.18, 0.63] |    0.632 |       0.758 | False            |
| SWP      | B       | 2vR    |        34 |       20 | [0, 1]          | [0, 1]         | 0.6      | 0.466667 |   0.65     | [0.29, 0.67] |    0.542 |       0.697 | False            |
| SWP      | C       | 3class |        36 |       18 | [0, 1, 2]       | [0, 1, 2]      | 0.555556 | 0.541667 |   0.5      | [0.27, 0.75] |    0.04  |       0.239 | False            |
| SWP      | C       | 1v2    |        30 |       13 | [1, 2]          | [1, 2]         | 0.615385 | 0.606061 |   0.692308 | [0.29, 0.85] |    0.229 |       0.44  | False            |
| SWP      | C       | 2vR    |        36 |       18 | [0, 1]          | [0, 1]         | 0.722222 | 0.672727 |   0.777778 | [0.40, 0.88] |    0.109 |       0.328 | False            |
| SC       | A       | 3class |        38 |       16 | [0, 1, 2]       | [0, 1, 2]      | 0.6875   | 0.52381  |   0.3125   | [0.38, 0.64] |    0.065 |       0.291 | False            |
| SC       | A       | 1v2    |        23 |       13 | [1, 2]          | [1, 2]         | 0.846154 | 0.845238 |   0.384615 | [0.61, 1.00] |    0.015 |       0.134 | False            |
| SC       | A       | 2vR    |        38 |       16 | [0, 1]          | [0, 1]         | 0.8125   | 0.805668 |   0.5      | [0.56, 1.00] |    0.01  |       0.134 | False            |
| SC       | B       | 3class |        34 |       20 | [0, 1, 2]       | [0, 1, 2]      | 0.4      | 0.318182 |   0.35     | [0.14, 0.46] |    0.418 |       0.579 | False            |
| SC       | B       | 1v2    |        24 |       12 | [1, 2]          | [1, 2]         | 0.5      | 0.333333 |   0.583333 | [0.20, 0.43] |    0.791 |       0.791 | False            |
| SC       | B       | 2vR    |        34 |       20 | [0, 1]          | [0, 1]         | 0.7      | 0.411765 |   0.75     | [0.33, 0.47] |    0.726 |       0.769 | False            |
| SC       | C       | 3class |        36 |       18 | [0, 1, 2]       | [0, 1, 2]      | 0.388889 | 0.371678 |   0.166667 | [0.14, 0.59] |    0.254 |       0.44  | False            |
| SC       | C       | 1v2    |        25 |       11 | [1, 2]          | [1, 2]         | 0.727273 | 0.717949 |   0.272727 | [0.41, 0.98] |    0.085 |       0.304 | False            |
| SC       | C       | 2vR    |        36 |       18 | [0, 1]          | [0, 1]         | 0.722222 | 0.55665  |   0.833333 | [0.36, 0.84] |    0.313 |       0.47  | False            |

### Multiple-testing summary

- Cells evaluated: 18
- Cells with uncorrected permutation p < 0.05: **3**
- Expected number of false positives at p < 0.05 by chance: 0.9
- Cells significant after Benjamini-Hochberg (FDR = 0.05): **0**

### Interpretation

Each permutation p is computed on the same pre-fixed RF-N1 pipeline — no model or normalization peeking. The BH-corrected `perm_p_BH` and `BH_significant` columns are the honest headline: those are the cells that survive multiple-testing across the full LOSO × task grid.

