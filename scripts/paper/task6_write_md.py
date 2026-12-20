"""Paper revision — Task 6: assemble PAPER_RESULTS.md from all task outputs."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT

OUT = os.path.join(ROOT, 'results', 'paper')
md = os.path.join(OUT, 'PAPER_RESULTS.md')

def load(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p): return None
    return pd.read_csv(p)

with open(md, 'w', encoding='utf-8') as f:
    f.write('# Paper revision — results\n\n')
    f.write('Branch `paper-revision` of `pazadz10/CrackSense--Grapes--Paz-Thesies`. '
            'Seed = 42. Paths resolve from repo root. All figures saved as PNG (600 dpi) + PDF in `plots/paper/`.\n\n')

    # ──────── Things not done / limitations ────────
    f.write('## What could not be done\n\n')
    f.write('- **Task 1 Period B (start-of-irrigation to harvest totals)**: the repo has no daily irrigation column. '
            'Only the annual total (`Water ha year-1` in `Constant information`) is available, so a within-season '
            'cumulative irrigation cannot be reconstructed from this file.\n')
    f.write('- **Task 1 2025 total**: `Water ha year-1` is `NaN` for every 2025 treatment row in the data file. '
            'Our manuscript\'s 1,121 mm figure is not reproducible from the repo.\n')
    f.write('- **Task 2 block/replicate column**: there is no explicit `block` or `replicate` column. '
            '`Variance Zone` and `Row and Line` exist but they do not map to the 5-block layout used in Kushwaha et al. '
            'We therefore check the unit of observation indirectly (identical-values test + `_e/_w` suffix check).\n\n')

    # ──────── Task 1 ────────
    f.write('---\n\n## Task 1 — Irrigation totals vs Kushwaha et al. (2026)\n\n')
    audit = load('irrigation_audit.csv')
    if audit is not None:
        f.write(audit.to_markdown(index=False) + '\n\n')
    f.write('- **Data value matches Kushwaha for 2024 High (796 mm)**. Our manuscript\'s 888 mm for 2024 is 11% higher than both; '
            'the discrepancy is not explained by the data file as stored.\n')
    f.write('- **2025**: the `Water ha year-1` column is empty for all 2025 rows. Kushwaha reports 978 mm, our manuscript 1,121 mm. '
            'Neither can be confirmed from the data in the repo.\n')
    f.write('- **Period B not computable** — no daily irrigation column.\n\n')
    f.write('Harvest dates (last monthly flight per season): 2023-09-26, 2024-10-09, 2025-10-15.\n\n')
    f.write('Full table: `results/paper/irrigation_totals.csv`.\n\n')

    # ──────── Task 2 ────────
    f.write('---\n\n## Task 2 — Unit of observation\n\n')
    counts = load('treeids_per_treatment.csv')
    if counts is not None:
        f.write('### Distinct TreeIDs per (season, treatment)\n\n')
        f.write(counts.to_markdown(index=False) + '\n\n')
    share = load('identical_value_shares.csv')
    if share is not None:
        f.write('### Identical-value share for pairs within (year × treatment × date)\n\n')
        f.write(share.to_markdown(index=False) + '\n\n')
        f.write('A high share would suggest block averages copied to each vine.\n\n')
    ew = load('ew_suffix_counts.csv')
    if ew is not None:
        f.write('### `_e / _w` suffix presence in raw daily sensor TreeID\n\n')
        f.write(ew.to_markdown(index=False) + '\n\n')
        f.write('Zero rows carry the suffix in the daily sheet of the current file — the two trunk sensors per vine, if present in the original data, were already collapsed upstream.\n\n')

    f.write('### Conclusion\n\n')
    f.write('With 5 distinct TreeIDs in 2023 and 8-9 distinct TreeIDs in 2024/2025 per treatment, with ≤10% identical-value share across SWP / SC / firmness and <1% for the cracking outcomes, and no `_e/_w` suffix in the current daily sheet, **each vine-season in this file represents an individual vine, not a block average**. The 10% identical-value share for SWP within a (treatment × date) cell is at most consistent with the measurement resolution of the pressure chamber (0.05 MPa steps). Kushwaha et al. average across the two central vines per block before analysis; we do not.\n\n')

    # ──────── Task 3 ────────
    f.write('---\n\n## Task 3 — Strict clustering without 2025\n\n')
    agree = load('strict_vs_pooled_2025.csv')
    if agree is not None:
        f.write('### Strict (fit on 2023+2024, apply to 2025 via nearest centroid) vs pooled labels on 2025\n\n')
        f.write(agree.to_markdown(index=False) + '\n\n')
        f.write('For SC, raw-label match is 5% because FCM re-numbers clusters when the fit set changes, but the ARI of 0.83 shows the partition is nearly identical. SWP: 85% of 2025 vine-seasons land in the same cluster under both schemes; ARI 0.56 reflects the 3 label flips.\n\n')
    strict = load('strict_2025_classification.csv')
    if strict is not None:
        f.write('### 2025 hold-out classification with strict labels (same 4 models and features as Table 16)\n\n')
        cols = ['target','model','accuracy','macro_f1','log_loss','brier','recall_0','recall_1','recall_2']
        f.write(strict[cols].to_markdown(index=False) + '\n\n')
    f.write('Confusion matrices saved per row in `results/paper/strict_2025_classification.csv` (last column `cm`).\n\n')

    # ──────── Task 4 ────────
    f.write('---\n\n## Task 4 — Cluster diagnostics\n\n')
    sizes = load('cluster_sizes.csv')
    conf  = load('cluster_confidence.csv')
    stab  = load('cluster_stability_100seeds.csv')
    idx   = load('cluster_validity_indices.csv')
    if sizes is not None:
        f.write('### Cluster sizes per season (SWP + SC, k=3, pooled)\n\n')
        f.write(sizes.to_markdown(index=False) + '\n\n')
        f.write('Cluster numbering here uses the raw FCM output (0/1/2); the paper-ready names "Sustained high / Deficit-recovery / Sustained low" are defined by ascending/descending centroid mean (see `swp_profile_naming.csv` and `sc_profile_shape.csv`).\n\n')
    if conf is not None:
        f.write('### Membership confidence\n\n')
        f.write(conf.to_markdown(index=False) + '\n\n')
    if stab is not None:
        f.write('### Stability under 100 random seeds (ARI vs seed=42)\n\n')
        f.write(stab.to_markdown(index=False) + '\n\n')
    if idx is not None:
        f.write('### Validity indices for k = 2, 3, 4 (CH, FPC, Xie-Beni)\n\n')
        f.write(idx.to_markdown(index=False) + '\n\n')
        f.write('CH and FPC favour k=2 for both targets; Xie-Beni favours k=2 for SC and k=4 for SWP. k=3 is chosen for biological interpretability (low / mid / high stress).\n\n')

    # ──────── Task 5 ────────
    f.write('---\n\n## Task 5 — Figures\n\n')
    f.write('### Treatment color mapping\n\n')
    f.write('- **2024 / 2025**: Blue = **High** (dark blue), White = **Low** (gray), Red = **High-to-Low** (red), Yellow = **Low-to-High** (orange).\n')
    f.write('- **2023**: Blue (3 d high) and Yellow (1 d high) → **blue** (high-water regime); White (3 d low) and Black (1 d low) → **gray** (low-water regime). Green (Supplant) excluded from paper figures.\n\n')

    f.write('### Figure 3 — Seasonal SWP, SC, firmness by treatment (3 × 3 grid)\n\n')
    f.write('- Rows = seasons (2023, 2024, 2025); columns = SWP (MPa), SC (mol m⁻² s⁻¹), firmness (N). Mean ± SE per treatment × date, with month-only x-axis and panel letters a–i.\n')
    f.write('- Files: `plots/paper/fig3_seasonal_by_treatment.{png,pdf}`.\n\n')

    f.write('### Figure 4 — End-of-season fruit condition\n\n')
    f.write('- Top row: Healthy clusters (%) by treatment, one panel per season. Bottom row: Fruit-damage severity index.\n')
    f.write('- Treatment colors as above; panel letters a–f.\n')
    f.write('- Files: `plots/paper/fig4_fruit_condition.{png,pdf}`.\n\n')

    naming = load('swp_profile_naming.csv')
    f.write('### Figure 5 — SWP profiles\n\n')
    f.write('- **Lines plotted = FCM centroids** (not the mean of member vine-seasons). Legend labels this explicitly as "<name> centroid (n=…)". Members are shown as thin faded lines in the same color behind the bold centroid.\n')
    f.write('- **Week 1 corresponds to the first monthly field measurement of each season** (per `WEEK_MAP` in `pipeline.py`): 2023 week 1 = no measurement, 2 = May 10; 2024 week 1 = May 2; 2025 week 1 = Apr 28.\n')
    f.write('- Profile naming (ascending stress):\n\n')
    if naming is not None:
        f.write(naming.to_markdown(index=False) + '\n\n')
    f.write('- File: `plots/paper/fig5_SWP_profiles.{png,pdf}`.\n\n')

    shape = load('sc_profile_shape.csv')
    f.write('### Figure 6 — SC profiles\n\n')
    f.write('- Same style as Fig 5, SC in mol m⁻² s⁻¹. Lines = FCM centroids, thin lines = member vine-seasons.\n')
    if shape is not None:
        f.write('- Centroid shape descriptors (weeks 5-14):\n\n')
        f.write(shape.to_markdown(index=False) + '\n\n')
        rows = shape.to_dict('records')
        if len(rows) == 3:
            mid = next((r for r in rows if r['profile']=='Deficit–recovery'), None)
            if mid:
                f.write(f'- **Shape in two sentences**: the "Sustained high" centroid starts near {rows[0]["start_wk5"]} and stays above ~0.2 mol m⁻² s⁻¹ with a mild late-season decline, while the "Sustained low" centroid drops from ~{rows[2]["start_wk5"]} at week 5 to ~{rows[2]["end_wk14"]} at week 14 and never recovers. The **middle "Deficit-recovery" centroid is NOT simply intermediate** — it declines earlier than "Sustained low" (minimum at week {mid["trough_wk"]}, peak at week {mid["peak_wk"]}) and then partially recovers, giving it distinct TIMING rather than intermediate MAGNITUDE.\n\n')
    f.write('- File: `plots/paper/fig6_SC_profiles.{png,pdf}`.\n\n')

    f.write('### Figure 7 — Outcomes by SWP profile (4 panels)\n\n')
    f.write('- Boxplots for berry weight (g), end-of-season firmness (N), healthy clusters (%), severity index — ordered Sustained high → Deficit-recovery → Sustained low. Individual points colored by season (2023 black, 2024 blue, 2025 red).\n')
    f.write('- Panel letters a–d; no p-values on panels.\n')
    f.write('- File: `plots/paper/fig7_outcomes_by_SWP_profile.{png,pdf}`.\n\n')
    stats7 = load('fig7_stats.csv')
    if stats7 is not None:
        f.write('#### fig7_stats.csv\n\n')
        f.write(stats7.to_markdown(index=False) + '\n\n')

    f.write('### Figure 8 — Accumulated trunk growth\n\n')
    f.write('- Panel a: daily-mean cumulative TG trajectories by treatment and season (linestyle = season).\n')
    f.write('- Panel b: FCM k=3 centroids of weekly cumulative-TG trajectories (same pipeline as SWP), labelled "Low / Mid / High growth".\n')
    f.write('- File: `plots/paper/fig8_cumulativeTG.{png,pdf}`.\n\n')
    tg_ari_path = os.path.join(OUT, '_fig8_ari_tg_swp.txt')
    if os.path.exists(tg_ari_path):
        with open(tg_ari_path) as _f:
            f.write('- ' + _f.read().strip() + '\n\n')
    tg_stats = load('fig8_tg_outcome_stats.csv')
    if tg_stats is not None:
        f.write('#### TG-cluster outcome tests (Year-adjusted OLS + ANOVA/KW)\n\n')
        f.write(tg_stats.to_markdown(index=False) + '\n\n')
    tg_check = load('tg_data_check.csv')
    if tg_check is not None:
        f.write('#### Data check (not fixed — reported as-is)\n\n')
        f.write(tg_check.to_markdown(index=False) + '\n\n')
        f.write('Negative daily `Trunk growth` values and >5% drops in the cumulative curve are present in every season. The paper figure plots the cumulative sum as-stored; the paper narrative must acknowledge that the signal is not strictly monotone and that no correction was applied.\n\n')

print(f'Written {md}')
