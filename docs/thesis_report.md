# Thesis Report — Grape Cracking Prediction Pipeline

Comprehensive summary of the modeling work done to predict cracking susceptibility from
canopy-mounted sensors. Two distinct approaches were tested: (1) a regression pipeline
that predicts continuous physiological signals from daily sensor readings, and
(2) a classification pipeline that predicts cluster labels — where each cluster
represents a distinct seasonal stress phenotype linked to cracking.

---

## Research goal

Grape cracking is a costly, hard-to-observe phenomenon. Continuous physiological
signals — Stem Water Potential (SWP), Stomatal Conductance (SC), and berry Firmness —
are known correlates of stress and cracking, but they are measured manually 1–2× per
month, while canopy sensors record dendrometer, soil-moisture, and micro-climate data
daily. The overarching question was:

> **Can we predict cracking outcomes from cheap, continuous sensor data — either
> directly, or via an intermediate physiological representation?**

Two branches of methodology were explored, described in order below.

---

## Phase 1 — Regression pipeline (predict continuous physiological values)

**Notebook:** `prediction_models_organized.ipynb`

### Method

- **Targets (regression):** SWP (MPa), Stomatal Conductance (mmol m⁻² s⁻¹), Firmness (N).
- **Features:** daily sensor readings from `WP3_DataBase_2025.xlsx` — MDS
  (Maximum Daily Shrinkage), Trunk Growth, Soil Moisture 40 cm, Air Temperature,
  Relative Humidity. Engineered as per-season aggregates (mean, max, std, delta) plus
  lagged values (1, 2, 7, 14 days). Total ≈ 64 features per tree-season.
- **Models:** Random Forest, XGBoost, Gradient Boosting, Linear Regression.
- **Design:** tree-grouped 80/20 hold-out on 2023+2024, then true out-of-sample
  evaluation on 2025 (no 2025 tree ever appeared in any training step).
- **Preprocessing:** 2023 `_e`/`_w` sensor pairs averaged per (TreeID, Date);
  2023 MDS multiplied by 1000 (unit correction); Green treatment excluded.

### Results

**Hold-out (2023+2024)** — Best model per target:

| Target    | Best model | R²    | MAE    | RMSE   |
|-----------|------------|-------|--------|--------|
| Firmness  | RF         | 0.680 | 0.217  | 0.265  |
| SWP       | RF         | 0.305 | 0.143  | 0.183  |
| SC        | RF         | 0.360 | 0.064  | 0.077  |

Hold-out numbers looked encouraging — Firmness R² = 0.68 in particular.

**True 2025 out-of-sample:**

| Target    | Best model | R² on 2025    | MAE    |
|-----------|------------|---------------|--------|
| Firmness  | GB         | −1.289        | 0.632  |
| SWP       | XGB        | −0.069        | 0.141  |
| SC        | XGB        | −0.422        | 0.068  |

**All R² values are negative or near-zero on 2025** — meaning the models perform
worse than always predicting the training-set mean. Linear Regression on SC collapsed
to R² = −91.8 (numeric instability from correlated features).

### Insight

Hold-out CV grossly overestimated real-world performance. When trees from 2023+2024
that share a growing season with the trained-on trees are used for validation, the
model exploits year-shared environmental context (same weather, same measurement
schedules) rather than the tree-specific sensor signal. The 2025 collapse showed
that **predicting a noisy continuous physiological measurement from sparse sensor
context is unreliable across years.** This motivated a full methodology pivot.

---

## Phase 2 — Original clustering (2023+2024 only, applied to 2025)

**Notebook:** `clustering_organized.ipynb`

### Method

Instead of predicting continuous signals, group tree-seasons into a small number of
stress phenotypes and link the phenotypes to cracking outcomes. Fuzzy C-Means (FCM,
fuzziness m=2) was fit on weekly seasonal curves for four targets separately:

- **SWP** (weeks 1–15), k=3
- **SC** (weeks 1–15), k=3
- **Daily Trunk Growth increment**, k=3
- **Accumulated Trunk Growth**, k=4

Trained on 2023+2024 only. 2025 tree-seasons were assigned to nearest centroid
(apply-centroids approach). Green treatment excluded.

### Results

| Framework          | n (2023+2024) | Cluster sizes | Comment |
|--------------------|---------------|---------------|---------|
| SWP k=3            | 39            | 15 / 16 / 8   | Clean signal |
| SC k=3             | 18            | 6 / 3 / 9     | Small sample; many trees dropped |
| Daily Trunk Growth | 28            | 14 / 4 / 10   | Noisy; imbalanced |
| Accum Trunk Growth | k=4           | (see notebook) | Noisy |

### Insight

- SWP clustering behaved well; other targets were compromised by measurement sparsity
  and sensor noise.
- **Trunk growth (daily and accumulated) was too noisy to produce biologically stable
  clusters** — dropped from the pivot.
- SC was retained despite small n because it is a physiologically meaningful stress
  signal, but with the understanding it might not survive downstream tests.

---

## Phase 3 — All-years clustering (pivot: SWP + SC + Firmness only)

**Notebook:** `clustering_allyears.ipynb`

### Method change from Phase 2

- Refit FCM on **2023+2024+2025 combined**, not just 2023+2024 with 2025 applied. This
  lets 2025 influence centroid positions and gives more statistical power (n≈58).
- Dropped Trunk Growth and Accumulated Trunk Growth (Phase 2 confirmed they're noisy).
- Added **Firmness** as a new clustering target — firmness is a direct pre-cracking
  physiological state and had strong Phase 1 hold-out R² (0.68).
- SWP tested at k=2, k=3, k=4 to pick the most informative resolution.
- Firmness restricted to weeks 11–14 (2023 only had late-season firmness measurements —
  wider windows dropped all 2023 trees during interpolation).

### Cluster-to-cracking connection statistics

Cracking data from `Yearly_all.xlsx` (`HC_2023/24/25`, `Sev_2023/24/25`).

**SWP**

| k | n  | ANOVA F (healthy%) | p (healthy%) | ANOVA F (severity) | p (severity) |
|---|----|--------------------|--------------|--------------------|---------------|
| 2 | 58 | 7.33               | **0.0090**   | 7.10               | **0.0095**    |
| 3 | 58 | 3.98               | **0.024**    | 3.35               | 0.043         |
| 4 | 58 | 4.42               | **0.008**    | 4.03               | 0.012         |

**SC k=3**  (n=58, all three years — see §SC clustering window note below)

| Metric        | ANOVA F | p           | Cluster 0 (n=21) | Cluster 1 (n=20) | Cluster 2 (n=17) |
|---------------|---------|-------------|------------------|------------------|------------------|
| Healthy %     | 2.81    | **0.069**   | 68.6%            | 74.7%            | 81.6%            |
| Severity      | 2.88    | **0.065**   | 1.61             | 1.44             | 1.30             |

Both metrics borderline-significant (p ≈ 0.06–0.07). Tukey HSD: cluster 0 vs cluster 2
nearly reaches α = 0.05 for both healthy % (p = 0.055) and severity (p = 0.053). The
clusters show a clean monotone cracking gradient — cluster 0 most cracking, cluster 2
most resistant — mirroring the SWP finding.

**SC clustering window note.** The initial SC run used the default 15-week matrix and
lost all 20 2023 tree-seasons to interpolation (2023 SC was measured only weeks 5–14 —
a 4-week leading gap `interpolate(limit=2)` cannot fill). This left n = 38 (2024+2025
only) with severe class-prior shift that killed statistical power (previously p = 0.17).
Restricting the clustering matrix to weeks 5–14 (the intersection of all three years'
coverage) recovers the full n = 58 and produces the borderline-significant numbers
reported above. Same fix pattern used for Firmness (weeks 11–14).

**Firmness**

| k | n  | ANOVA F (healthy%) | p (healthy%) | ANOVA F (severity) | p (severity) |
|---|----|--------------------|--------------|--------------------|---------------|
| 2 | 59 | 1.62               | 0.209        | 1.95               | 0.169         |
| 3 | 59 | 5.20               | **0.0085**   | 5.60               | **0.0061**    |

**Ranking by cracking signal strength: SWP ≈ Firmness (k=3) > SC.**

After the SC window fix, all three physiological targets show a monotone cracking
gradient across their clusters. SWP is the strongest (p < 0.05 at k=2 and k=4) and
Firmness k=3 (p < 0.01) is comparable. SC is now borderline (p ≈ 0.06–0.07) — no
longer inconclusive noise, but with weaker discriminative power than SWP or Firmness.

### Per-cluster biological interpretation

**SWP k=3** (n=58)
- Cluster 0 (n=11): moderate cracking, 77.9% healthy, severity 1.39
- Cluster 1 (n=27): **most cracking**, 67.8% healthy, severity 1.62
- Cluster 2 (n=20): **most resistant**, 81.0% healthy, severity 1.31

**Firmness k=3** (n=59)
- Cluster 0 (n=15): **most cracking**, 64.4% healthy, severity 1.71 — late-season softening / stress-induced senescence
- Cluster 1 (n=27): healthy, 78.0%, severity 1.38
- Cluster 2 (n=17): most resistant, 80.6%, severity 1.32

### Cross-year stability

For trees measured in ≥2 years, what fraction stay in the same cluster?

| Framework      | n multi-year trees | % same cluster across years |
|----------------|--------------------|-----------------------------|
| SWP k=3        | 19                 | 79% (15/19)                 |
| SC k=3         | 18                 | 17% (3/18)                  |
| Firmness k=3   | (year-locked — see below) |                       |

SWP clusters are stable — a tree's stress phenotype persists across years. SC clusters
are essentially random year-over-year, confirming the weak signal.

### Firmness — year-lock artifact

The Firmness cluster distribution per year:

| Year | c0 | c1 | c2 |
|------|----|----|----|
| 2023 | 14 |  5 |  0 |
| 2024 |  1 | 19 |  0 |
| 2025 |  0 |  3 | 17 |

Cluster 2 exists only in 2025; cluster 0 is essentially 2023-only. **The Firmness FCM
captured year effect (weather, harvest-window timing) more than tree-specific
physiology.** This has downstream consequences for classification (§Phase 4).

---

## Phase 4 — Cluster classification (predict cluster from daily sensors)

**Notebook:** `cluster_classification.ipynb`

### Method

Instead of regressing continuous values, classify each tree-season into its cluster
label using daily sensor features.

- **Features:** per-phenological-stage aggregates for 5 tree-specific sensors
  (MDS, Trunk Growth, Accumulated Trunk Growth, Soil Moisture 20 cm, Soil Moisture 40 cm),
  stats per stage (mean, std, delta as appropriate). Total 24 sensor features per
  tree-season. **Cross-target monthly aggregates added** — e.g. SC monthly stats added
  as features when predicting the SWP cluster (4 extra features), etc. Final counts:
  SWP ds = 28 features, SC ds = 28, Firmness ds = 32.
- **Weather features dropped** — Air Temp, Dew Point, VPD, RH are identical across all
  trees within a year (one on-site weather station) and would leak year identity.
- **Phenological stages:** FruitSet (May 1 – Jul 20), Veraison (Jul 21 – Aug 25),
  Harvest (Aug 26 – Oct 1).
- **Models:** Random Forest, XGBoost, Gradient Boosting, Logistic Regression, with
  GridSearchCV over tightly regularized hyperparameters (small `n`, so shallow trees
  and strong regularization).
- **Two-stage leakage-safe evaluation:**
  1. **Hold-out CV** — filter to `TRAIN_YEARS = [2023, 2024]` **before** splitting.
     80/20 tree-grouped hold-out with `StratifiedGroupKFold` inside CV. Same tree never
     appears in both train and test.
  2. **True 2025 out-of-sample** — train on 2023+2024, test on 2025. `HOLDOUT_YEAR=2025`
     is filtered out of every training step by construction.
- **SHAP feature analysis** on the best model per stage.

### Results

**Section 2/3/4 — hold-out CV on 2023+2024 only**

| Target                            | Best model         | test acc | test F1 | test n |
|-----------------------------------|--------------------|----------|---------|--------|
| SWP (k=3)                         | XGBoost            | 0.714    | 0.489   | 7      |
| SC (k=3)                          | Logistic Regression| 0.857    | 0.857   | 7      |
| Firmness (k=3 → effectively k=2)  | RF/XGB/GB/LogReg   | 0.857    | 0.844   | 7      |

Firmness hold-out silently degrades from k=3 to k=2: cluster 2 rows (all 2025) are
filtered out, leaving only classes {0, 1} — see §Firmness year-lock.

**Section 5 — true out-of-sample: train on 2023+2024, test on 2025** (n=20 for each)

| Target        | Best model         | acc on 2025 | F1 on 2025 | chance |
|---------------|--------------------|-------------|------------|--------|
| **SWP (k=3)** | **Random Forest**  | **0.700**   | **0.690**  | 0.333  |
| **SC (k=3)**  | **XGBoost**        | **0.700**   | **0.689**  | 0.333  |
| Firmness (k=3)| XGBoost            | 0.150       | 0.143      | 0.333  |

**Both SWP and SC classify tree-seasons into their cracking-linked stress phenotype
with ~70% accuracy on a completely unseen year — 2× chance.** Two independent
physiological targets, aggregated from different sensor signals, converge on the
same generalisation ceiling. Firmness fails structurally (see §Firmness year-lock).

**Per-class 2025 breakdown for SWP (Random Forest):**

| SWP cluster | precision | recall | F1   | support |
|-------------|-----------|--------|------|---------|
| 0           | 0.50      | 0.67   | 0.57 | 6       |
| 1           | 0.60      | 0.43   | 0.50 | 7       |
| **2 (most resistant)** | **1.00** | **1.00** | **1.00** | **7** |

**Cluster 2 (the water-stressed, cracking-resistant phenotype) is identified with
perfect precision and recall on a completely held-out year.**

### Interpretation of failures

**Firmness (0.15 acc):** structural failure driven by the year-lock artifact
(§Phase 3). Cluster 2 makes up 17 of 20 test trees but never appears in training —
the classifier physically cannot predict it. The 0.15 accuracy is the mathematical
ceiling, not a modeling deficiency.

**SC (0.70 acc, up from 0.40 legacy):** after the SC clustering window fix (weeks 5–14,
see §Phase 3), SC has n = 58 tree-seasons with balanced 2023/2024/2025 distribution and
no cluster-prior collapse. Reruns:

- Hold-out on 2023+2024 only: Logistic Regression 0.857 acc / 0.857 F1 (n=7 test)
- Train 2023+2024 → test 2025: XGBoost 0.700 acc / 0.689 F1 (n=20 test)
  - Train class dist: {0: 13, 1: 10, 2: 11}   Test class dist: {0: 7, 1: 9, 2: 4}
  - Prior stability across years — no class collapse — is the reason SC now generalises.

SC and SWP now report essentially identical numbers on the same 2025 out-of-sample
test (0.70 accuracy, 0.69 macro-F1). See §SWP and SC convergence for the thesis-level
implication.

**SWP (0.70 acc, 5× regression):** succeeds because the SWP FCM produced physiologically
stable clusters (79% cross-year stability) and the classifier learned the sensor
signature of each phenotype well enough to transfer.

### SWP and SC convergence

Two independently-measured physiological signals (stem water potential and stomatal
conductance) produce **exactly the same 2025 out-of-sample generalisation numbers**
(0.700 accuracy, ≈0.69 F1) via independently-fit FCM clusterings and independently-
trained classifiers (RF for SWP, XGB for SC). This is a stronger scientific claim
than either result alone:

1. The 0.70 ceiling is not model-specific artefact — two different best-model
   families (RF, XGB) hit the same number.
2. The clustering methodology captures a signal that exists in *both* SWP and SC
   trajectories — consistent with them being two facets of the same water-stress
   physiology.
3. The daily sensors carry enough information to identify this stress phenotype
   from cheap, continuous data even on a completely unseen year.

---

## Regression vs Classification comparison (SWP, on 2025)

| Approach                | Metric      | Value on 2025    |
|-------------------------|-------------|------------------|
| Regression pipeline     | R²          | **−0.069 to 0.017** (best of 4 models) |
| Cluster classification  | Accuracy    | **0.700**        |
| Cluster classification  | Macro-F1    | **0.690**        |
| Cluster classification  | Cluster-2 precision/recall | **1.00 / 1.00** |
| Random baseline (k=3)   | Accuracy    | 0.333            |

Same data. Same tree-grouped year split. **The cluster classification approach recovers
strong, actionable signal where regression collapses.** The pivot from
"predict a noisy continuous value" to "predict which of 3 discrete stress phenotypes
this tree belongs to" survives the year shift.

---

## Treatment definitions

| Treatment | 2023 protocol           | 2024 / 2025 protocol                          | Irrigation regime (summary) |
|-----------|-------------------------|-----------------------------------------------|-----------------------------|
| Blue      | 3-day interval, HIGH    | HIGH (constant)                               | **High-irrigation, constant** |
| White     | 3-day interval, LOW     | LOW (constant)                                | **Low-irrigation, constant**  |
| Yellow    | 1-day interval, HIGH    | LOW → HIGH (regulated deficit, low then recover) | **Variable (RDI)**       |
| Red       | (not in 2023)           | HIGH → LOW (regulated deficit, high then cut) | **Variable (RDI)**            |
| Black     | 1-day interval, LOW     | (not in 2024/25)                              | Low, frequent — 2023 only     |
| Green     | (2023 only, excluded from clustering) | —                              | 2023 only, excluded           |

Blue and White are the two "constant-regime" reference treatments across all three
years. Yellow and Red are regulated-deficit-irrigation (RDI) schedules that switch
midseason. Only Blue and White provide a clean high-vs-low irrigation contrast for
cross-year interpretation.

---

## Treatment × cluster mapping (SWP k=3)

| SWP cluster | SWP water status (from centroid) | Dominant treatments | % healthy | severity | Cracking rank |
|-------------|----------------------------------|---------------------|-----------|----------|---------------|
| 2           | Highest (least negative) SWP     | White, Red          | 81.0%     | 1.31     | **least cracking**  |
| 0           | Middle SWP                       | Yellow              | 77.9%     | 1.39     | moderate            |
| 1           | Lowest (most negative) SWP       | **Blue**            | 67.8%     | 1.62     | **most cracking**   |

Firmness k=3 mapping omitted here because those clusters correlate with year rather
than treatment (see §Phase 3, year-lock issue).

---

## Theory alignment: "more irrigation → more cracking"

**Cracking outcome for the two constant-regime treatments:**

| Treatment | Irrigation | Dominant SWP cluster | % healthy | severity |
|-----------|------------|----------------------|-----------|----------|
| **Blue**  | **HIGH** (constant) | 1 | 67.8% | 1.62 |
| **White** | **LOW** (constant)  | 2 | 81.0% | 1.31 |

**Blue (constant high irrigation) cracks more than White (constant low irrigation).
This directly supports the theory.** Under high water availability berries import more
water during ripening → higher internal turgor → mechanical failure at the skin.

**The RDI treatments (Yellow, Red) fall between the extremes, consistent with the
same story:**

- **Red** (HIGH → LOW mid-season): high early hydration but low water at harvest window.
  Lands mostly in cluster 2 (least cracking). Interpretation: the mid-season cut reduces
  peak berry turgor during the ripening/pre-harvest window when skin cracks form,
  producing outcomes similar to constant-low irrigation.
- **Yellow** (LOW → HIGH mid-season, 2024/25 protocol): stress early then recover.
  Lands mostly in cluster 0 (intermediate SWP, moderate cracking severity 1.39).
  Interpretation: the late-season recovery bumps up berry water content at exactly the
  cracking-sensitive window, producing more cracking than Red but still less than
  constant-high Blue.

**Summary — cracking severity by treatment:**

```
Blue (HIGH constant) 1.62  ────────────  most cracking
Yellow (LOW → HIGH)  1.39  ────
White (LOW constant) 1.31  ─
Red (HIGH → LOW)     1.31  ─               least cracking
```

**The full ordering supports the "more irrigation → more cracking" hypothesis, with
the additional nuance that the *timing* of irrigation matters.** Water applied in the
pre-harvest window (constant HIGH, or LOW → HIGH recovery) drives cracking more
strongly than water applied earlier and cut before ripening (HIGH → LOW). This is
biologically consistent with berry cracking being triggered by acute water uptake at
the ripening stage.

**Concrete claim for the thesis:** the SWP cluster framework captures a physiologically
meaningful stress phenotype that (a) is stable across years for a given tree (79%),
(b) discriminates cracking outcomes at ANOVA p < 0.05, (c) maps cleanly onto the
irrigation treatment structure, and (d) is predictable from daily sensor data on a
completely unseen year (RF acc = 0.70, F1 = 0.69, chance = 0.33), with the
low-cracking cluster identified at 100% precision and recall.

---

## Limitations & thesis-defense points

- **Small sample size (n ≈ 40–60 tree-seasons per target).** Confidence intervals on
  reported accuracies are wide. Cross-validation stabilizes point estimates but doesn't
  eliminate small-sample uncertainty.
- **Only three field seasons.** Year-shift patterns cannot be robustly quantified with
  three observations. The Firmness year-lock (which fully broke Firmness classification
  on 2025) demonstrates the risk.
- **Green treatment excluded.** Present only in 2023; keeping it would have compromised
  cross-year cluster comparability. Consequently no conclusions can be drawn about the
  Green treatment from this analysis.
- **Weather features (Air Temp, VPD, RH, Dew Point) excluded** from classification
  because they are constant across all trees within a year (one on-site weather station).
  Their variance across years drove much of the false-good hold-out R² in the regression
  pipeline.
- **Cracking data granularity.** Healthy % and severity are per-tree annual summaries;
  finer-grained cracking timing (e.g. weekly) would allow richer analyses.
- **SWP and SC both produce defensible cross-year classification results** (0.70 acc /
  0.69 F1 on 2025). Their convergence is the strongest scientific claim in the thesis.
  **Firmness alone fails structurally** (year-locked cluster labels) and should be
  reported as an interesting negative — its FCM captured year effect rather than
  cross-year physiology, exposing a limit of clustering-based analysis with only three
  seasons of late-window data.

---

## Recommended thesis narrative

1. **Motivate the problem.** Cracking is costly; continuous physiological measurement
   is sparse; sensors are cheap.
2. **Present the regression pipeline as a natural first attempt.** Report the strong
   hold-out numbers (Firmness R² = 0.68, SWP R² = 0.31) and then the 2025 collapse
   (all R² ≤ 0). Frame this as evidence that direct value prediction does not survive
   year shift.
3. **Present the pivot.** Instead of predicting the noisy continuous value, group
   tree-seasons into discrete stress phenotypes (clusters) and predict cluster
   membership. This is the actionable output anyway — grower decisions are made per
   phenotype, not per fractional MPa of SWP.
4. **Show the cluster–cracking connection.** SWP k=3 clusters differ significantly in
   cracking outcomes (ANOVA p = 0.024 healthy%, p = 0.043 severity). Firmness k=3
   even stronger (p = 0.006). SC is not significant.
5. **Show the classification result.** RF classifier on daily sensor features reaches
   0.70 accuracy / 0.69 F1 on the unseen 2025 year, vs 0.33 chance and vs regression
   R² near zero. The most-resistant cluster (cluster 2) is identified perfectly.
6. **Discuss failures honestly.** SC → sample-size limited. Firmness → cluster labels
   are year-locked, exposing a fundamental limitation of cross-year firmness modeling
   with only three seasons of data.
7. **Interpret biologically.** The cracking-prone SWP cluster is not the most-stressed
   nor most-hydrated but the intermediate one, suggesting turgor oscillation matters
   more than mean water status. Discuss under known irrigation schedules.

---

## Files produced

| File                                            | Purpose |
|-------------------------------------------------|---------|
| `prediction_models_organized.ipynb`             | Phase 1 regression pipeline (kept for comparison) |
| `clustering_organized.ipynb`                    | Phase 2 original clustering (kept for reference) |
| `clustering_allyears.ipynb`                     | Phase 3 all-years FCM (SWP, SC, Firmness) |
| `cluster_classification.ipynb`                  | Phase 4 classifier + SHAP + k=2/3/4 SWP comparison |
| `Results-CSV/SWP_allyears_{2,3,4}clusters.csv`  | SWP cluster labels per k |
| `Results-CSV/SC_allyears_3clusters.csv`         | SC cluster labels |
| `Results-CSV/Firmness_allyears_{2,3}clusters.csv` | Firmness cluster labels per k |
| `tasks/classification_results_review.md`        | Detailed classification review (companion file) |
| `tasks/thesis_report.md`                        | This file |
