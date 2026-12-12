# Thesis revision — analysis tasks for Claude Code

Repo: `pazadz10/CrackSense--Grapes--Paz-Thesies`
Context: M.Sc. thesis "Data-Driven Seasonal Physiological Profiling of Fruit Cracking Risk in Grapevines".
Reviewers asked for new analyses. Your job is to run them and produce numbers, tables and figures.
**Do not edit the thesis text.** The final deliverable is `results/revision/REVISION_RESULTS.md`.

## Ground rules

- Work on a new branch `revision`. Do not modify or overwrite anything in `results/` or `plots/`. Write new outputs only to `results/revision/` and `plots/revision/`.
- Put the shared logic (loading, ID cleaning, week map, clustering, features, classification) in one module, `scripts/pipeline.py`, and write one script per task in `scripts/revision/`. Notebooks stay as they are.
- Fix all random seeds (42). Every script must run from the repo root with `python scripts/revision/<task>.py`.
- Add `requirements.txt` with pinned versions (pandas, numpy, scikit-learn, xgboost, scikit-fuzzy, statsmodels, scipy, shap, matplotlib, seaborn, openpyxl).
- After each task, append a section to `REVISION_RESULTS.md` with: what was run, a results table (markdown), the figure paths, and 2–3 sentences of plain interpretation. Every number that will appear in the thesis must be in that file.
- **Stop and report to me after Task 0 and after Task 2.**

---

## Task 0 — Reproduce and fix the base pipeline

1. **Paths.** The notebooks use `FILE_PATH = "WP3_DataBase_2025.xlsx"` and `"Yearly_all.xlsx"`, but the files are in `data/`. Make `pipeline.py` resolve paths from the repo root, like `scripts/effect_sizes.py` does.
2. **Vine IDs.** 2023 was a different plot from 2024–2025, but 4 TreeIDs (for example `Blue1`) appear in both 2023 and 2024. They are different physical vines. Create `VineID = f"{plot}_{TreeID_clean}"`, with plot `P1` for 2023 and `P2` for 2024–2025. Use VineID everywhere a vine identity matters: CV groups, the stability analysis and merges.
3. **Reproduce.** Re-run clustering (SWP k=3, SC k=3 weeks 5–14, Firmness k=3 weeks 11–14) and the 2025 hold-out classification. Report:
   - whether the cluster labels are identical to `results/*_allyears_3clusters.csv`;
   - cluster stability between 2024 and 2025 with the corrected IDs (the thesis says 83% for SWP and 56% for SC);
   - 2025 accuracy and macro-F1 per model for SWP and SC (the thesis says best 0.70, mean 0.563 / 0.600).
   - List every number that changed.
4. **n = 59 vs 58.** The firmness × SWP-cluster test reports n=59, but only 58 vine-seasons were clustered. Find the cause in `scripts/make_cluster_plots.py` (the `final_firm` merge) and report it. Suspects: case or ID normalization differences, or the plot/ID collision above.

**→ STOP. Report the results of Task 0 before continuing.**

---

## Task 1 — Model selection without peeking at the test set

Currently `best_name = max(results, key=... f1 on the test year)`. That selects on the test set.

- Select the model by its inner-CV macro-F1 (`grid.best_score_`) on the training years only. Report that model's test performance as "the selected model".
- Keep reporting all four models and their mean, as the thesis already does.

## Task 2 — Leave-one-season-out evaluation and feature-set ablation (most important)

Reviewer: testing on 2025 is not independent, because the same 20 vines were measured in 2024 (training). Write `evaluate(train_years, test_year, feature_set)` and run the full grid:

**Splits**
| Split | Train | Test | Note |
|---|---|---|---|
| A | 2024+2025 | 2023 | different plot and vines: **cleanest test** |
| B | 2023+2024 | 2025 | current thesis setup (same vines as 2024) |
| C | 2023+2025 | 2024 | same vines as 2025: dependent |

**Feature sets**
- `sensor`: the 24 stage-level sensor features only (`FEATURE_CONFIG` × 3 stages)
- `sensor+manual`: the current 28 (24 + the 4 cross-target season summaries)
- `manual`: the 4 cross-target summaries only

**Targets:** SWP k=3 and SC k=3. Run Firmness too, but report it separately.

**Report for every target × split × feature set × model:**
- accuracy, macro-F1, **log-loss**, **multiclass Brier score**, and majority-class baseline accuracy
- class distribution in train and test
- for the selected model (Task 1): confusion matrix and per-class precision/recall/F1
- a 95% bootstrap CI (1,000 resamples of test rows) for the selected model's accuracy and macro-F1
- One summary table: rows = split × feature set, columns = selected model's acc / F1 / log-loss / Brier / baseline, for SWP and SC.

**Caveats to handle and state explicitly**
- SWP cluster 0 (early deficit, late recovery) does not exist in 2023, so split A has 2 classes in test and 3 in train. Report it as is, and also report recall for clusters 1 and 2.
- Cluster labels come from clustering that pooled all years, including the test year. Add a **strict variant for split A**: re-run FCM on 2024+2025 only, then assign 2023 vines to the nearest centroid (FCM membership, argmax). Report how many 2023 labels change and the classification results with the strict labels.
- Training-set accuracy of 1.000 for boosting was flagged as overfitting. For every model, report train-CV vs test macro-F1 to show the gap.

**→ STOP. Report the results of Tasks 1–2 before continuing.**

---

## Task 3 — Choosing k: CH and fuzzy indices

`run_clustering` computes CH on **KMeans** labels and finds CH-optimal **k=2** for SWP (see `plots/clustering/ch_index_SWP.png`), while k=3 was used.

- For SWP, SC and Firmness, k = 2..6, produce one table with: CH (KMeans, as implemented), CH computed on the **FCM hard labels**, the fuzzy partition coefficient (FPC, from `skfuzzy.cmeans`) and the Xie–Beni index.
- State the optimal k under each index.
- Plot all indices vs k (one figure per target).

## Task 4 — Trunk growth (TG) in the profiling (reviewer's main point)

Use the daily dendrometer data (`Trunk growth`, `Accumulated trunk Growth`, `MDS_fixed`):

- **4a.** Build weekly TG trajectories per vine-season, on the same week index and growing-season window as SWP: the weekly mean of daily `Trunk growth`, or the weekly delta of `Accumulated trunk Growth` (choose one and justify). Cluster them with the same pipeline (interpolation limit 2, IQR outlier rule, FCM m=2; k from Task 3's indices). Report the centroids, the cross-tab of cluster × treatment × year, and the agreement with the SWP clusters (adjusted Rand index, contingency table).
- **4b.** Test the TG clusters against the outcomes, exactly as for SWP: healthy %, severity, end-of-season firmness, berry weight, total yield and clusters per vine. Use ANOVA + Kruskal–Wallis, η²/ε², and Tukey HSD.
- **4c.** Compare the stage-level TG features (FruitSet / Veraison / Harvest means) across the **SWP** profiles with ANOVA/KW, to link TG to the existing profiles.

## Task 5 — Statistical support for "SWP separates the irrigation treatments" (thesis §5.1.1)

Per season, fit a linear mixed model: `SWP ~ C(treatment) * week + (1 | VineID)` (statsmodels `mixedlm`), on the weekly data. Report the treatment main effect and the treatment × week interaction. As a simpler companion, run a one-way ANOVA/KW of the vine-level seasonal mean SWP by treatment, plus Tukey, for each season.

## Task 6 — Robustness of the association tests to season and non-independence

Firmness differs strongly between years (2023 is much firmer), and 2024/2025 share vines.

- For firmness, healthy % and severity vs SWP cluster: fit `outcome ~ C(cluster) + C(year)` (OLS, type-II ANOVA). Also fit a mixed model `outcome ~ C(cluster) + (1 | year)` and, separately, with `(1 | VineID)`.
- Report whether the cluster effect stays significant after accounting for year.
- Also report the firmness test **within each year separately** (n is small; descriptive only).

## Task 7 (optional) — Combined SWP + SC clustering

Z-score each variable (per variable, across all vine-seasons), concatenate weeks 5–14 of SWP and SC, and run FCM for k=2..4 with the same indices as in Task 3. Report the agreement with the SWP-only clusters (ARI) and the outcome tests as in Task 4b. State plainly whether this adds anything over SWP alone.

## Task 8 — Pipeline flowchart figure

Create `plots/revision/pipeline_flowchart.png` (300 dpi) and an editable `.svg` (graphviz or matplotlib), with two lanes and the link between them:

- **Stage 1, Clustering:** periodic manual measurements (SWP, SC) → weekly trajectories (weeks 1–15 / 5–14) → interpolation + outlier screening → FCM → physiological profile label per vine-season → association tests with cracking, firmness and yield (outcomes enter only here).
- **Stage 2, Classification:** daily sensors (dendrometer, soil moisture 20/40 cm) → stage-level features (24) [+ 4 manual summaries in the `sensor+manual` set] → classifiers (LR, RF, GB, XGBoost) → predicted profile label, evaluated on a withheld season.
- An arrow from "profile label" (Stage 1) to "classification target" (Stage 2).

Keep it simple and black-and-white printable.

## Task 9 — Facts to confirm for the text

Answer each of these in `REVISION_RESULTS.md`:

1. List the 24 sensor features exactly. Expected: per stage, MDS mean+std, Trunk growth mean, Accumulated TG delta, SM20 mean+delta, SM40 mean+delta = 8 × 3.
2. The 4 "monthly" cross-target features are computed over all monthly measurements in the season (mean/std/max/min), not per month. Confirm this, and confirm which variable is used for which target.
3. The soil-moisture depths actually present in the data. The columns are `Soil moisture 20cm` and `Soil moisture40cm`; Table 3 in the thesis says 15/30/45/60 cm.
4. The outlier rule actually used: `Q3 + 1.0 × IQR` (not 1.5).
5. Which vine-seasons the outlier filter removed, per target.
6. The cultivar name, if it appears anywhere in the data files.
