# Revision round 2: identifying the SWP/SC profiles from sensors

**Goal (unchanged):** identify each vine-season's existing physiological profile (the SWP k=3 clusters, and the SC k=3 clusters) from the continuous sensors only.
Round 1 showed that the sensor-only models were no better than guessing. Two data problems explain part of that:

1. `Accumulated trunk Growth` is **empty for all of 2025**, so the TG clustering used only 42 vine-seasons.
2. `Soil moisture 20cm` is **empty for 2025** (1 vine). Six of the 24 features were therefore mean-imputed for the whole 2025 season.

Also, raw sensor values differ in level between plots and years, so the models learned "which plot or year" rather than "which water status".

Rules are as in round 1: branch `revision2`, outputs only to `results/revision2/` and `plots/revision2/`, shared code in `scripts/pipeline.py`, seeds fixed at 42, and every number in `results/revision2/REVISION2_RESULTS.md`.
**Nothing is tuned on a test year. Every configuration you try is reported, including the ones that fail.**
**Stop and report after Task 2.**

---

## Task 0 — Finish the round-1 fixes

1. Explain why the 2025 hold-out gives 0.65 instead of the thesis's 0.70. Diff the old notebook against `pipeline.py` and name the exact cause.
2. Reproduce the thesis's n=59 (SWP cluster × end-of-season firmness) with the original `scripts/make_cluster_plots.py`, and identify the extra row.
3. Fix the Firmness classification bug (accuracy below chance, selected model = None). Confirm that SWP and SC are not affected by it.
4. Report p-values below 0.001 as "<0.001". Remove the duplicated sections in `REVISION_RESULTS.md`.

## Task 1 — Sensor data audit

For every vine-season (exclude Green), for each of `MDS`, `Trunk growth`, `Maximum trunk growth`, `Minimum trunk growth`, `Accumulated trunk Growth`, `Soil moisture 20cm`, `Soil moisture40cm`:

- Days with data between 1 May and 1 Oct. Give a table per year × treatment.
- Gaps longer than 7 days, physically implausible values, and sudden level jumps (sensor reset or re-mounting). Flag them; don't silently drop them.
- The two dendrometers per trunk (`_e` / `_w`): their correlation per vine-season, and whether averaging them is justified.
- Whether soil-moisture sensors are per vine or shared by several vines in a treatment. Check the `Soil moisture Sensor ID` column. If they are shared, say so: then soil moisture is a treatment-level feature, not a vine-level one.

**Usable variables:** only variables present for (almost) all vine-seasons in all three years. Expected: `MDS`, `Trunk growth`, `Soil moisture40cm`. Confirm this. **Never impute a variable that is missing for a whole year: drop it instead.**

## Task 2 — Normalization (removing weather, plot and year effects)

Build daily vine-level series for MDS, TG (`Trunk growth`) and SM40 with **two normalizations, both decided in advance**:

- **N1, signal intensity relative to well-watered reference vines** (following Ru et al., 2021, which the thesis already cites). For each day, within the same plot-year:
  - MDS: `MDS_SI = MDS_vine / mean(MDS_reference)`.
  - TG and SM40: `value_vine − mean(value_reference)`. Use a difference, not a ratio, because TG can be ≈0 or negative.
  - Reference vines: the high-water treatments in 2023 (Blue = 3d-high, Yellow = 1d-high; check the codes in the data) and constant High (Blue) in 2024–2025.
  - Note that the reference vines themselves become ≈1 or ≈0 by construction. Report how this affects the high-irrigation class.
- **N2, daily z-score across all vines within the same plot-year.**

Then:

- **Sanity check, the key test.** On each SWP measurement date (±1 day), relate the normalized sensors to the manually measured SWP of the same vine:
  - Pearson and Spearman correlation per year.
  - A mixed model `SWP ~ sensor + (1 | VineID)` per year.
  - Do this for raw, N1 and N2.
  - If none of the sensors tracks SWP, the profiles cannot be recovered from these sensors, and that is the answer. Report it plainly.

**→ STOP. Report Tasks 0–2 before continuing.**

---

## Task 3 — Dendrometer (TG / MDS) clustering on all vines

- Build weekly trajectories on the **same week index and window as SWP** (weeks 1–15, using the SWP `WEEK_MAP` logic for daily data: the weekly mean of the daily values). Do this for `TG` and `MDS`, with N1 and N2. This should give ≈56 vine-seasons (2023 has dendrometers on 16 of 20 vines). Report the exact n.
- Cluster each trajectory type with the same pipeline as SWP (interpolation limit 2, the same outlier rule, FCM m=2). Run **k=3**, to compare with the SWP profiles, and also report the k-selection indices (CH, FPC, Xie–Beni) for k=2..6.
- For each solution:
  - ARI with the SWP clusters and with the SC clusters;
  - a contingency table against SWP clusters and against treatment × year;
  - outcome tests (healthy %, severity, end-of-season firmness, berry weight), each with `C(Year)` as a covariate.
- **Also run joint clustering, SWP + dendrometer** (reviewer R asked to include TG in the profiling): z-score each variable, concatenate the weekly trajectories, run FCM with k=3. Report its ARI with SWP-only and the outcome tests with `C(Year)`.

## Task 4 — Sensor-only classification of the SWP and SC profiles (redone)

Use only the usable variables from Task 1, normalized (N1 and N2 as separate runs), with **no manual measurements**.

**4a. Compact stage features.** For each stage (FruitSet / Veraison / Harvest), take the mean of MDS, TG and SM40, giving 9 features. Optionally add the MDS std per stage, for 12. Fix the feature set in advance.

- Models: L2 logistic regression and Random Forest (depth ≤ 3) only. Hyperparameters are chosen by grouped inner CV on the training years.
- Tasks:
  1. 3-class profile (as before);
  2. **binary high (cluster 1) vs low (cluster 2)**, dropping cluster 0. This matches the thesis's "two-group" conclusion;
  3. binary low (2) vs not-low (0+1).
- Splits A/B/C as in round 1. **A (test on 2023) is the main one.**

**4b. Trajectory route (more training data).**

1. Predict the **weekly SWP value** from the same-week sensor values: normalized MDS, TG, SM40, plus same-day VPD and temperature, which are allowed here because the target is a weekly value. This gives ≈800 vine-week rows instead of ≈58 vine-seasons. Use ridge regression and RF.
2. Evaluate with leave-one-season-out, grouped by VineID. Report R² and RMSE per split.
3. Assemble each test vine's **predicted** SWP trajectory (weeks 1–15) and assign it to a profile using the SWP centroids fitted on the **training years only** (FCM membership, argmax).
4. Report profile accuracy and macro-F1 per split, for the 3-class and binary tasks.

**Evaluation for 4a and 4b:**

- accuracy, macro-F1 and the majority-class baseline;
- a 95% bootstrap CI;
- a confusion matrix;
- a **permutation test**: 1,000 label shuffles within the training years, re-fitting each time, giving a p-value for "better than chance";
- the class distribution in the test year, with the caveat that cluster 0 does not exist in 2023.

## Task 5 — Summary and verdict

Make one table: target (SWP, SC) × task (3-class, high-vs-low, low-vs-rest) × route (4a-N1, 4a-N2, 4b) × split (A, B, C), with acc / F1 / baseline / permutation p for each cell.

Below it, write **5–8 plain sentences** answering:

1. Do the dendrometer or soil sensors track SWP at all (Task 2)?
2. Does dendrometer-based clustering recover the SWP profiles (Task 3)?
3. Can any sensor-only route identify the profiles, or at least high vs low, above chance on the independent 2023 test (split A)?
4. Which result is strong enough to report in the thesis, and which is not?
