# CrackSense — Grapes — Paz Thesis

Thesis pipeline for predicting grape cracking from physiological phenotypes
and daily canopy sensors (Lachish site, 2023–2025).

The analysis has two stages:

1. **Clustering** — Fuzzy C-Means groups each tree-season into a stress
   phenotype based on its seasonal curve (SWP, Stomatal Conductance, Firmness).
   Phenotypes are then tested for association with cracking, firmness, and yield.
2. **Classification** — leakage-safe classifiers (RF, XGBoost, Gradient Boosting,
   Logistic Regression) predict the cluster label from daily sensor features.
   Evaluated on a true out-of-sample 2025 hold-out (train 2023+2024, test 2025).

## Repository layout

```
data/        source Excel workbooks (daily, monthly, yearly, cracking)
notebooks/   analysis notebooks (clustering, classification)
scripts/     reproducible scripts for figures and statistics
results/     cluster-label CSVs produced by the clustering notebook
plots/
  eda/       descriptive figures (coverage, seasonal, yield, cracking)
  clustering/ cluster-related figures (CH index, centroids, outcome boxplots)
docs/        thesis report
```

## Data

| File | Content |
|------|---------|
| `data/WP3_DataBase_2025.xlsx` | daily sensor + monthly measurements + yearly yield (all 3 years) |
| `data/Yearly_all.xlsx`        | per-tree Healthy Clusters % and Severity Index (all 3 years) |

## Notebooks

| Notebook | What it does |
|----------|--------------|
| `notebooks/01_clustering_allyears.ipynb` | Fuzzy C-Means on 2023+2024+2025 for SWP, SC, Firmness; produces cluster labels and cluster × cracking tests |
| `notebooks/02_cluster_classification.ipynb` | Train classifiers to predict cluster labels from daily sensor features; evaluate on unseen 2025 |

## Scripts

Each script writes outputs under `plots/` or prints statistics to stdout.
All scripts resolve paths relative to the repo root, so they work from any
working directory.

| Script | Produces |
|--------|----------|
| `scripts/make_eda_plots.py`     | EDA figures 1–7 (coverage matrices, seasonal curves, yield, cracking) |
| `scripts/make_cluster_plots.py` | CH-index, cluster centroids, mean±SE curves, cluster × cracking / firmness boxplots |
| `scripts/make_yield_plots.py`   | cluster × yield boxplots (Total Weight / Berry Weight / Clusters per vine) |
| `scripts/effect_sizes.py`       | η², ω², ε² and Cohen's d for all cluster × outcome tests |
| `scripts/posthoc.py`            | Tukey HSD + Dunn pairwise post-hoc |
| `scripts/yield_stats.py`        | ANOVA / Kruskal-Wallis / Tukey for cluster × yield |

## Report

`docs/thesis_report.md` — full write-up of the methodology, results, treatment
mapping, theory alignment, limitations, and recommended narrative.

## Requirements

Python 3.10+ with: `pandas`, `numpy`, `scikit-learn`, `scikit-fuzzy`, `xgboost`,
`statsmodels`, `scikit-posthocs`, `scipy`, `matplotlib`, `seaborn`, `shap`.
