# Paper revision — results

Branch `paper-revision` of `pazadz10/CrackSense--Grapes--Paz-Thesies`. Seed = 42. Paths resolve from repo root. All figures saved as PNG (600 dpi) + PDF in `plots/paper/`.

## What could not be done

- **Task 1 Period B (start-of-irrigation to harvest totals)**: the repo has no daily irrigation column. Only the annual total (`Water ha year-1` in `Constant information`) is available, so a within-season cumulative irrigation cannot be reconstructed from this file.
- **Task 1 2025 total**: `Water ha year-1` is `NaN` for every 2025 treatment row in the data file. Our manuscript's 1,121 mm figure is not reproducible from the repo.
- **Task 2 block/replicate column**: there is no explicit `block` or `replicate` column. `Variance Zone` and `Row and Line` exist but they do not map to the 5-block layout used in Kushwaha et al. We therefore check the unit of observation indirectly (identical-values test + `_e/_w` suffix check).

---

## Task 1 — Irrigation totals vs Kushwaha et al. (2026)

| source                            |   mm |
|:----------------------------------|-----:|
| thesis manuscript (2024 High)     |  888 |
| thesis manuscript (2025 High)     | 1121 |
| Kushwaha 2026 (2024 High)         |  796 |
| Kushwaha 2026 (2025 High)         |  978 |
| Data: Water ha year-1 (2024 Blue) |  796 |
| Data: Water ha year-1 (2025 Blue) |  nan |

- **Data value matches Kushwaha for 2024 High (796 mm)**. Our manuscript's 888 mm for 2024 is 11% higher than both; the discrepancy is not explained by the data file as stored.
- **2025**: the `Water ha year-1` column is empty for all 2025 rows. Kushwaha reports 978 mm, our manuscript 1,121 mm. Neither can be confirmed from the data in the repo.
- **Period B not computable** — no daily irrigation column.

Harvest dates (last monthly flight per season): 2023-09-26, 2024-10-09, 2025-10-15.

Full table: `results/paper/irrigation_totals.csv`.

---

## Task 2 — Unit of observation

### Distinct TreeIDs per (season, treatment)

|   Study year | Treatment   |   n_TreeIDs |
|-------------:|:------------|------------:|
|         2023 | Black       |           5 |
|         2023 | Blue        |           5 |
|         2023 | Green       |           5 |
|         2023 | White       |           5 |
|         2023 | Yellow      |           5 |
|         2024 | Blue        |           8 |
|         2024 | Red         |           9 |
|         2024 | White       |           9 |
|         2024 | Yellow      |           9 |
|         2025 | Blue        |           8 |
|         2025 | Red         |           9 |
|         2025 | White       |           9 |
|         2025 | Yellow      |           9 |

### Identical-value share for pairs within (year × treatment × date)

| variable              |   total_pairs |   identical_pairs |   share_identical |
|:----------------------|--------------:|------------------:|------------------:|
| SWP                   |          4087 |               383 |            0.0937 |
| Stotmatal CondUctance |          3376 |               248 |            0.0735 |
| Firmness (N)          |          1353 |                89 |            0.0658 |
| HealthyClusters%      |           130 |                 1 |            0.0077 |
| SeverityIndex         |           130 |                 1 |            0.0077 |

A high share would suggest block averages copied to each vine.

### `_e / _w` suffix presence in raw daily sensor TreeID

|   Study year |   rows_with_ew |   total_rows |
|-------------:|---------------:|-------------:|
|         2023 |              0 |         4133 |
|         2024 |              0 |         5000 |
|         2025 |              0 |         7300 |

Zero rows carry the suffix in the daily sheet of the current file — the two trunk sensors per vine, if present in the original data, were already collapsed upstream.

### Conclusion

With 5 distinct TreeIDs in 2023 and 8-9 distinct TreeIDs in 2024/2025 per treatment, with ≤10% identical-value share across SWP / SC / firmness and <1% for the cracking outcomes, and no `_e/_w` suffix in the current daily sheet, **each vine-season in this file represents an individual vine, not a block average**. The 10% identical-value share for SWP within a (treatment × date) cell is at most consistent with the measurement resolution of the pressure chamber (0.05 MPa steps). Kushwaha et al. average across the two central vines per block before analysis; we do not.

---

## Task 3 — Strict clustering without 2025

### Strict (fit on 2023+2024, apply to 2025 via nearest centroid) vs pooled labels on 2025

| target   |   n_2025 |   raw_match_pct |   ARI |
|:---------|---------:|----------------:|------:|
| SWP      |       20 |              85 | 0.558 |
| SC       |       20 |               5 | 0.828 |

For SC, raw-label match is 5% because FCM re-numbers clusters when the fit set changes, but the ARI of 0.83 shows the partition is nearly identical. SWP: 85% of 2025 vine-seasons land in the same cluster under both schemes; ARI 0.56 reflects the 3 label flips.

### 2025 hold-out classification with strict labels (same 4 models and features as Table 16)

| target   | model            |   accuracy |   macro_f1 |   log_loss |   brier |   recall_0 |   recall_1 |   recall_2 |
|:---------|:-----------------|-----------:|-----------:|-----------:|--------:|-----------:|-----------:|-----------:|
| SWP      | RandomForest     |       0.65 |      0.634 |      0.909 |   0.552 |      0.222 |      1     |      1     |
| SWP      | XGBoost          |       0.55 |      0.513 |      1.382 |   0.777 |      0.111 |      0.833 |      1     |
| SWP      | GradientBoosting |       0.5  |      0.483 |      3.649 |   0.85  |      0.111 |      1     |      0.6   |
| SWP      | LogReg           |       0.55 |      0.509 |      0.881 |   0.525 |      0.556 |      0.833 |      0.2   |
| SC       | RandomForest     |       0.6  |      0.546 |      0.877 |   0.514 |      0.75  |      0.2   |      0.714 |
| SC       | XGBoost          |       0.55 |      0.502 |      1.234 |   0.702 |      0.625 |      1     |      0.143 |
| SC       | GradientBoosting |       0.5  |      0.4   |      3.786 |   0.851 |      0.875 |      0.6   |      0     |
| SC       | LogReg           |       0.6  |      0.458 |      0.951 |   0.57  |      0.75  |      0     |      0.857 |

Confusion matrices saved per row in `results/paper/strict_2025_classification.csv` (last column `cm`).

---

## Task 4 — Cluster diagnostics

### Cluster sizes per season (SWP + SC, k=3, pooled)

|   Unnamed: 0 |   2023 |   2024 |   2025 |   Total | Target   |
|-------------:|-------:|-------:|-------:|--------:|:---------|
|            0 |      0 |      5 |      6 |      11 | SWP      |
|            1 |     11 |      9 |      7 |      27 | SWP      |
|            2 |      9 |      4 |      7 |      20 | SWP      |
|            0 |      4 |      7 |      8 |      19 | SC       |
|            1 |      6 |      8 |      7 |      21 | SC       |
|            2 |     10 |      3 |      5 |      18 | SC       |

Cluster numbering here uses the raw FCM output (0/1/2); the paper-ready names "Sustained high / Deficit-recovery / Sustained low" are defined by ascending/descending centroid mean (see `swp_profile_naming.csv` and `sc_profile_shape.csv`).

### Membership confidence

| target   |   n |   mean_max_membership |   median_max_membership |   n_low_conf_lt_0.6 |
|:---------|----:|----------------------:|------------------------:|--------------------:|
| SWP      |  58 |                 0.659 |                   0.692 |                  18 |
| SC       |  58 |                 0.644 |                   0.61  |                  27 |

### Stability under 100 random seeds (ARI vs seed=42)

| target   |   mean_ARI |   min_ARI |   pct_ARI_eq_1 |
|:---------|-----------:|----------:|---------------:|
| SWP      |      1     |      1    |            100 |
| SC       |      0.983 |      0.95 |             66 |

### Validity indices for k = 2, 3, 4 (CH, FPC, Xie-Beni)

| target   |   k |    CH |   FPC |   XieBeni |
|:---------|----:|------:|------:|----------:|
| SWP      |   2 | 40.9  | 0.685 |     0.273 |
| SWP      |   3 | 32.75 | 0.528 |     0.454 |
| SWP      |   4 | 31.62 | 0.452 |     0.246 |
| SC       |   2 | 37.77 | 0.691 |     0.267 |
| SC       |   3 | 32.56 | 0.524 |     0.568 |
| SC       |   4 | 28.22 | 0.429 |     2.775 |

CH and FPC favour k=2 for both targets; Xie-Beni favours k=2 for SC and k=4 for SWP. k=3 is chosen for biological interpretability (low / mid / high stress).

---

## Task 5 — Figures

### Treatment color mapping

- **2024 / 2025**: Blue = **High** (dark blue), White = **Low** (gray), Red = **High-to-Low** (red), Yellow = **Low-to-High** (orange).
- **2023**: Blue (3 d high) and Yellow (1 d high) → **blue** (high-water regime); White (3 d low) and Black (1 d low) → **gray** (low-water regime). Green (Supplant) excluded from paper figures.

### Figure 3 — Seasonal SWP, SC, firmness by treatment (3 × 3 grid)

- Rows = seasons (2023, 2024, 2025); columns = SWP (MPa), SC (mol m⁻² s⁻¹), firmness (N). Mean ± SE per treatment × date, with month-only x-axis and panel letters a–i.
- Files: `plots/paper/fig3_seasonal_by_treatment.{png,pdf}`.

### Figure 4 — End-of-season fruit condition

- Top row: Healthy clusters (%) by treatment, one panel per season. Bottom row: Fruit-damage severity index.
- Treatment colors as above; panel letters a–f.
- Files: `plots/paper/fig4_fruit_condition.{png,pdf}`.

### Figure 5 — SWP profiles

- **Lines plotted = FCM centroids** (not the mean of member vine-seasons). Legend labels this explicitly as "<name> centroid (n=…)". Members are shown as thin faded lines in the same color behind the bold centroid.
- **Week 1 corresponds to the first monthly field measurement of each season** (per `WEEK_MAP` in `pipeline.py`): 2023 week 1 = no measurement, 2 = May 10; 2024 week 1 = May 2; 2025 week 1 = Apr 28.
- Profile naming (ascending stress):

|   old_cluster_number | paper_name       |   centroid_mean_SWP_MPa |
|---------------------:|:-----------------|------------------------:|
|                    1 | Sustained high   |                  -0.688 |
|                    0 | Deficit–recovery |                  -0.833 |
|                    2 | Sustained low    |                  -0.93  |

- File: `plots/paper/fig5_SWP_profiles.{png,pdf}`.

### Figure 6 — SC profiles

- Same style as Fig 5, SC in mol m⁻² s⁻¹. Lines = FCM centroids, thin lines = member vine-seasons.
- Centroid shape descriptors (weeks 5-14):

| profile          |   mean |   start_wk5 |   end_wk14 |   peak_wk |   trough_wk |
|:-----------------|-------:|------------:|-----------:|----------:|------------:|
| High conductance |  0.202 |       0.314 |      0.103 |         5 |          14 |
| Intermediate     |  0.166 |       0.215 |      0.13  |         8 |          12 |
| Low conductance  |  0.087 |       0.109 |      0.076 |         8 |          13 |

- File: `plots/paper/fig6_SC_profiles.{png,pdf}`.

### Figure 7 — Outcomes by SWP profile (4 panels)

- Boxplots for berry weight (g), end-of-season firmness (N), healthy clusters (%), severity index — ordered Sustained high → Deficit-recovery → Sustained low. Individual points colored by season (2023 black, 2024 blue, 2025 red).
- Panel letters a–d; no p-values on panels.
- File: `plots/paper/fig7_outcomes_by_SWP_profile.{png,pdf}`.

#### fig7_stats.csv

| outcome     |   n | ANOVA_p   | KW_p   |   eta2 |   eps2 | Tukey_pairs                                                                                                        | Profile_p_year_adj_OLS   | Profile_p_vine_random   |
|:------------|----:|:----------|:-------|-------:|-------:|:-------------------------------------------------------------------------------------------------------------------|:-------------------------|:------------------------|
| BerryWeight |  57 | <0.001    | <0.001 |  0.528 |  0.547 | Deficit–recoveryvsSustained high:<0.001;Deficit–recoveryvsSustained low:0.732;Sustained highvsSustained low:<0.001 | <0.001                   | <0.001                  |
| Firmness    |  58 | <0.001    | <0.001 |  0.337 |  0.288 | Deficit–recoveryvsSustained high:<0.001;Deficit–recoveryvsSustained low:0.919;Sustained highvsSustained low:<0.001 | <0.001                   | <0.001                  |
| HealthyPct  |  58 | 0.024     | 0.085  |  0.127 |  0.053 | Deficit–recoveryvsSustained high:0.211;Deficit–recoveryvsSustained low:0.873;Sustained highvsSustained low:0.024   | 0.022                    | 0.082                   |
| Severity    |  58 | 0.024     | 0.071  |  0.126 |  0.06  | Deficit–recoveryvsSustained high:0.248;Deficit–recoveryvsSustained low:0.816;Sustained highvsSustained low:0.023   | 0.017                    | 0.143                   |

### Figure 8 — Accumulated trunk growth

- Panel a: daily-mean cumulative TG trajectories by treatment and season (linestyle = season).
- Panel b: FCM k=3 centroids of weekly cumulative-TG trajectories (same pipeline as SWP), labelled "Low / Mid / High growth".
- File: `plots/paper/fig8_cumulativeTG.{png,pdf}`.

- ARI(TG k=3, SWP k=3) = -0.031  (n=48 vine-seasons)

#### TG-cluster outcome tests (Year-adjusted OLS + ANOVA/KW)

| outcome     |   n |   ANOVA_p |   KW_p |   eta2 |   eps2 |   TG_p_year_adj_OLS |
|:------------|----:|----------:|-------:|-------:|-------:|--------------------:|
| BerryWeight |  49 |     0.451 |  0.405 |  0.034 | -0.004 |               0.235 |
| Firmness    |  50 |     0.752 |  0.721 |  0.012 | -0.029 |               0.98  |
| HealthyPct  |  50 |     0.725 |  0.662 |  0.014 | -0.025 |               0.58  |
| Severity    |  50 |     0.716 |  0.745 |  0.014 | -0.03  |               0.536 |

#### Data check (not fixed — reported as-is)

|   year | TG_units                                                   |   TG_min_daily |   TG_max_daily |   cumTG_min |   cumTG_max |   n_vineseasons_with_>5pct_drop |
|-------:|:-----------------------------------------------------------|---------------:|---------------:|------------:|------------:|--------------------------------:|
|   2023 | as stored in `Trunk growth` column (sum of daily readings) |         -321.2 |            215 |        -0.6 |        3749 |                              15 |
|   2024 | as stored in `Trunk growth` column (sum of daily readings) |         -180   |            214 |       -16   |        5351 |                              20 |
|   2025 | as stored in `Trunk growth` column (sum of daily readings) |          -54   |             89 |       -21   |        2409 |                              16 |

Negative daily `Trunk growth` values and >5% drops in the cumulative curve are present in every season. The paper figure plots the cumulative sum as-stored; the paper narrative must acknowledge that the signal is not strictly monotone and that no correction was applied.

---

## Round 2 fixes

### Fig 3 — fig3_seasonal_by_treatment

- **2025 date bug fixed**: in the raw `Field Monthly measurements` sheet, 20 rows with Study year = 2025 had Flight date stored as `10.06.24` (typo: `24` instead of `25`). Our parser read them as 10 June 2024. These were coerced to 10 June 2025 (keeping day and month, correcting the year only). The 2025 Flight-date range after the fix is **2025-04-28 to 2025-10-15** — all points in Apr–Oct 2025. **Rows affected: 20.**
- **2023 colors (regime-preserving, distinguishable)**: 3 d high = blue `#1f77b4`; 1 d high = light blue `#7fb5e0`; 3 d low = gray `#7f7f7f`; 1 d low = dark gray `#404040`. Orange is **not** used in 2023.
- Row labels (2023 / 2024 / 2025) added at left; column titles (SWP, SC, Firmness) added above the top row; two separate legends (2023 four-treatment, 2024/2025 four-regime) at the bottom.

### Fig 4 — fig4_fruit_condition

- Same 2023 colors as Fig 3 (no orange in 2023).
- Season labels above each column.
- `showfliers=False` on the boxplots; the overlaid points draw outliers once only.

### Fig 6 — fig6_SC_profiles

- SC profile names changed to **High conductance / Intermediate / Low conductance** (SWP names in Fig 5 unchanged).
- Corrected two-sentence SC shape description: the "High conductance" centroid starts near 0.31 mol m⁻² s⁻¹ at week 5 and declines to ~0.10 mol m⁻² s⁻¹ by week 14; the "Low conductance" centroid stays under ~0.11 mol m⁻² s⁻¹ throughout. The **"Intermediate" centroid tracks between the two in level for weeks 5–12**, with a mild dip around weeks 7–9, and converges toward the "High conductance" centroid at the end — it is truly intermediate in magnitude rather than having distinct timing.

### Fig 7 — fig7_outcomes_by_SWP_profile

- `showfliers=False` on the boxplots; the season-colored points draw outliers once.

### Fig 8 — fig8_cumulativeTG

- Panel a now shows three sub-panels (one per season, Apr–Oct, shared y-axis). Treatment colors match Fig 3. Per-season legend above-left of each sub-panel, panel letter `a` in the top-left of the 2023 sub-panel.
- Y-axis label: **"Cumulative trunk growth (µm)"** — assumed on the basis that daily readings reach ~200 (seen in the data check table) and the cumulative total reaches ~5000 by October, both consistent with dendrometer micrometre output and inconsistent with millimetres.
- Negative daily values are kept as-is (trunk shrinkage is physical); no smoothing or clipping.
- Panel b cluster names: **Low growth / Intermediate growth / High growth**. Panel letter `b` top-left, legend bottom-right — no overlap.

---

## Round 3

Tables new in this round live in `results/paper/round3/`. Figures updated in-place in `plots/paper/` (PNG + PDF).

### Task A — Sensor-only classification metrics (comment 19)

Setup from `results/revision/task2/full_grid.csv` (Table 19): pooled labels; three feature sets `sensor` (24), `manual` (4), `sensor+manual` (28); split A tests on 2023, split B tests on 2025; targets SWP and SC. **Best of 4 models by test accuracy** per cell, as in Table 19. 95% bootstrap CI of accuracy from 2 000 resamples of the test set.

| target   | split   |   test_year | feature_set   | best_model_by_test_acc   |   accuracy |   macro_f1 |   majority_baseline |   acc_ci_lo |   acc_ci_hi |   recall_Deficit–recovery |   recall_Sustained high |   recall_Sustained low |   recall_Intermediate |   recall_High conductance |   recall_Low conductance |
|:---------|:--------|------------:|:--------------|:-------------------------|-----------:|-----------:|--------------------:|------------:|------------:|--------------------------:|------------------------:|-----------------------:|----------------------:|--------------------------:|-------------------------:|
| SWP      | A       |        2023 | sensor        | RandomForest             |      0.562 |      0.389 |               0.562 |       0.312 |       0.812 |                     0     |                   0.333 |                  0.857 |               nan     |                   nan     |                   nan    |
| SWP      | A       |        2023 | manual        | RandomForest             |      0.688 |      0.516 |               0.562 |       0.438 |       0.875 |                     0     |                   0.444 |                  1     |               nan     |                   nan     |                   nan    |
| SWP      | A       |        2023 | sensor+manual | XGBoost                  |      0.75  |      0.549 |               0.562 |       0.5   |       0.938 |                     0     |                   0.556 |                  1     |               nan     |                   nan     |                   nan    |
| SWP      | B       |        2025 | sensor        | GradientBoosting         |      0.4   |      0.324 |               0.35  |       0.2   |       0.6   |                     0     |                   0.571 |                  0.571 |               nan     |                   nan     |                   nan    |
| SWP      | B       |        2025 | manual        | LogReg                   |      0.65  |      0.58  |               0.35  |       0.45  |       0.85  |                     0.833 |                   0.143 |                  1     |               nan     |                   nan     |                   nan    |
| SWP      | B       |        2025 | sensor+manual | RandomForest             |      0.65  |      0.615 |               0.35  |       0.45  |       0.85  |                     0.333 |                   0.571 |                  1     |               nan     |                   nan     |                   nan    |
| SC       | A       |        2023 | sensor        | RandomForest             |      0.375 |      0.395 |               0.312 |       0.125 |       0.625 |                   nan     |                 nan     |                nan     |                 0.667 |                     0.4   |                     0.25 |
| SC       | A       |        2023 | manual        | LogReg                   |      0.812 |      0.59  |               0.312 |       0.625 |       1     |                   nan     |                 nan     |                nan     |                 0     |                     1     |                     1    |
| SC       | A       |        2023 | sensor+manual | GradientBoosting         |      0.688 |      0.623 |               0.312 |       0.438 |       0.875 |                   nan     |                 nan     |                nan     |                 0.333 |                     0.8   |                     0.75 |
| SC       | B       |        2025 | sensor        | XGBoost                  |      0.4   |      0.377 |               0.35  |       0.2   |       0.601 |                   nan     |                 nan     |                nan     |                 0.125 |                     0.429 |                     0.8  |
| SC       | B       |        2025 | manual        | XGBoost                  |      0.6   |      0.6   |               0.35  |       0.4   |       0.8   |                   nan     |                 nan     |                nan     |                 0.625 |                     0.571 |                     0.6  |
| SC       | B       |        2025 | sensor+manual | XGBoost                  |      0.65  |      0.642 |               0.35  |       0.45  |       0.85  |                   nan     |                 nan     |                nan     |                 0.625 |                     0.714 |                     0.6  |

- Confusion matrices for all 12 cells: `results/paper/round3/confusion_matrices.csv`.
- Appendix figure (3 × 4 grid): `plots/paper/figA_confusion_featuresets.{png,pdf}`.

### Task B — Uncertainty intervals (comment 16)

#### Outcome means per SWP phenotype — 95% t-based CI

| outcome     | label                       | phenotype        |   n |   mean |   ci_lo |   ci_hi |
|:------------|:----------------------------|:-----------------|----:|-------:|--------:|--------:|
| BerryWeight | Berry weight (g)            | Sustained high   |  26 |  8.286 |   8.023 |   8.549 |
| BerryWeight | Berry weight (g)            | Deficit–recovery |  11 |  7.093 |   6.625 |   7.561 |
| BerryWeight | Berry weight (g)            | Sustained low    |  20 |  6.913 |   6.641 |   7.185 |
| Firmness    | End-of-season firmness (N)  | Sustained high   |  27 |  2.64  |   2.403 |   2.878 |
| Firmness    | End-of-season firmness (N)  | Deficit–recovery |  11 |  1.87  |   1.699 |   2.04  |
| Firmness    | End-of-season firmness (N)  | Sustained low    |  20 |  1.946 |   1.709 |   2.183 |
| HealthyPct  | Healthy clusters (%)        | Sustained high   |  27 | 67.837 |  59.363 |  76.312 |
| HealthyPct  | Healthy clusters (%)        | Deficit–recovery |  11 | 77.911 |  69.436 |  86.385 |
| HealthyPct  | Healthy clusters (%)        | Sustained low    |  20 | 80.991 |  76.937 |  85.045 |
| Severity    | Fruit-damage severity index | Sustained high   |  27 |  1.62  |   1.414 |   1.827 |
| Severity    | Fruit-damage severity index | Deficit–recovery |  11 |  1.395 |   1.198 |   1.592 |
| Severity    | Fruit-damage severity index | Sustained low    |  20 |  1.305 |   1.233 |   1.378 |

#### Tukey pairwise mean differences with 95% CI

| outcome     | group1           | group2         |   meandiff |   ci_lo |   ci_hi |   p_adj | reject   |
|:------------|:-----------------|:---------------|-----------:|--------:|--------:|--------:|:---------|
| BerryWeight | Deficit–recovery | Sustained high |      1.193 |   0.642 |   1.744 |  0      | True     |
| BerryWeight | Deficit–recovery | Sustained low  |     -0.18  |  -0.756 |   0.395 |  0.7316 | False    |
| BerryWeight | Sustained high   | Sustained low  |     -1.373 |  -1.829 |  -0.917 |  0      | True     |
| Firmness    | Deficit–recovery | Sustained high |      0.771 |   0.323 |   1.219 |  0.0003 | True     |
| Firmness    | Deficit–recovery | Sustained low  |      0.076 |  -0.394 |   0.547 |  0.9193 | False    |
| Firmness    | Sustained high   | Sustained low  |     -0.694 |  -1.064 |  -0.325 |  0.0001 | True     |
| HealthyPct  | Deficit–recovery | Sustained high |    -10.073 | -24.278 |   4.131 |  0.2113 | False    |
| HealthyPct  | Deficit–recovery | Sustained low  |      3.08  | -11.826 |  17.987 |  0.8727 | False    |
| HealthyPct  | Sustained high   | Sustained low  |     13.154 |   1.438 |  24.87  |  0.0243 | True     |
| Severity    | Deficit–recovery | Sustained high |      0.226 |  -0.111 |   0.562 |  0.2483 | False    |
| Severity    | Deficit–recovery | Sustained low  |     -0.089 |  -0.443 |   0.264 |  0.8162 | False    |
| Severity    | Sustained high   | Sustained low  |     -0.315 |  -0.593 |  -0.037 |  0.0227 | True     |

#### η² with 95% bootstrap CI (2 000 resamples)

| outcome     | label                       |   eta2 |   eta2_ci_lo |   eta2_ci_hi |
|:------------|:----------------------------|-------:|-------------:|-------------:|
| BerryWeight | Berry weight (g)            |  0.528 |        0.392 |        0.68  |
| Firmness    | End-of-season firmness (N)  |  0.337 |        0.179 |        0.531 |
| HealthyPct  | Healthy clusters (%)        |  0.127 |        0.034 |        0.284 |
| Severity    | Fruit-damage severity index |  0.126 |        0.045 |        0.267 |

#### Table 16 accuracy and macro-F1 with 95% bootstrap CI

| target   | model               |   acc |   acc_ci_lo |   acc_ci_hi |   macro_f1 |   f1_ci_lo |   f1_ci_hi |
|:---------|:--------------------|------:|------------:|------------:|-----------:|-----------:|-----------:|
| SWP      | Random Forest       |  0.7  |       0.5   |        0.9  |      0.69  |      0.484 |      0.861 |
| SWP      | XGBoost             |  0.5  |       0.3   |        0.7  |      0.493 |      0.322 |      0.657 |
| SWP      | Gradient Boosting   |  0.55 |       0.35  |        0.75 |      0.447 |      0.282 |      0.57  |
| SWP      | Logistic Regression |  0.5  |       0.3   |        0.7  |      0.493 |      0.237 |      0.697 |
| SC       | Random Forest       |  0.6  |       0.399 |        0.8  |      0.578 |      0.349 |      0.781 |
| SC       | XGBoost             |  0.7  |       0.5   |        0.9  |      0.689 |      0.441 |      0.875 |
| SC       | Gradient Boosting   |  0.55 |       0.35  |        0.75 |      0.537 |      0.294 |      0.739 |
| SC       | Logistic Regression |  0.55 |       0.35  |        0.75 |      0.5   |      0.273 |      0.722 |

### Task C — Class distributions (comment 18)

| target   | subset                            |   n_total |   Sustained high |   Deficit–recovery |   Sustained low |   High conductance |   Intermediate |   Low conductance |
|:---------|:----------------------------------|----------:|-----------------:|-------------------:|----------------:|-------------------:|---------------:|------------------:|
| SWP      | Training (2023+2024)              |        38 |               20 |                  5 |              13 |                nan |            nan |               nan |
| SWP      | Training — 80/20 train portion    |        30 |               17 |                  3 |              10 |                nan |            nan |               nan |
| SWP      | Training — 80/20 hold-out portion |         8 |                3 |                  2 |               3 |                nan |            nan |               nan |
| SWP      | 2025 test                         |        20 |                7 |                  6 |               7 |                nan |            nan |               nan |
| SWP      | Split A — training (2024+2025)    |        38 |               16 |                 11 |              11 |                nan |            nan |               nan |
| SWP      | Split A — test (2023)             |        20 |               11 |                  0 |               9 |                nan |            nan |               nan |
| SC       | Training (2023+2024)              |        38 |              nan |                nan |             nan |                 14 |             11 |                13 |
| SC       | Training — 80/20 train portion    |        30 |              nan |                nan |             nan |                 12 |              8 |                10 |
| SC       | Training — 80/20 hold-out portion |         8 |              nan |                nan |             nan |                  2 |              3 |                 3 |
| SC       | 2025 test                         |        20 |              nan |                nan |             nan |                  7 |              8 |                 5 |
| SC       | Split A — training (2024+2025)    |        38 |              nan |                nan |             nan |                 15 |             15 |                 8 |
| SC       | Split A — test (2023)             |        20 |              nan |                nan |             nan |                  6 |              4 |                10 |

### Task D — Figure fixes

**Fig 3** (comment 22): the three panels in each column now share one y-axis range (SWP, SC, firmness). Column titles were rewritten to "Stem water potential (MPa)", "Stomatal conductance (mol m⁻² s⁻¹)" and "Berry firmness (N)". All text increased ~30% (tick labels 11 pt, axis labels 13 pt, panel letters 15 pt; figure width 17 cm).

**Fig 4** (comment 23): same ~30% text increase; shared row-y-axis preserved.

**Fig 7** (comment 27): n per phenotype printed under each x-axis label ("Sustained high\nn = 27", etc.). Significance brackets drawn for every Tukey pair with p < 0.05, labelled with formatted p ("p < 0.001", "p = 0.024"). Colours and phenotype order unchanged. Brackets actually drawn per panel:

| panel   | outcome     | brackets                                                                                 |
|:--------|:------------|:-----------------------------------------------------------------------------------------|
| a       | BerryWeight | Deficit–recovery vs Sustained high: p < 0.001;Sustained high vs Sustained low: p < 0.001 |
| b       | Firmness    | Deficit–recovery vs Sustained high: p < 0.001;Sustained high vs Sustained low: p < 0.001 |
| c       | HealthyPct  | Sustained high vs Sustained low: p = 0.024                                               |
| d       | Severity    | Sustained high vs Sustained low: p = 0.023                                               |

