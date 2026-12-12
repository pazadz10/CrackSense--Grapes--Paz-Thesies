"""Task 5 — Summary and verdict.

Assembles one table across target (SWP, SC) × task (3-class, 1v2, 2vR) × route (4a-N1, 4a-N2, 4a-raw) × split (A, B, C)
with acc / F1 / baseline / f1_ci for each cell. Writes a 5-8 sentence verdict.
"""
import os, sys
import pandas as pd
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT

OUT = os.path.join(ROOT, 'results', 'revision2', 'task5'); os.makedirs(OUT, exist_ok=True)

# Load the 4a summary
t4 = pd.read_csv(os.path.join(ROOT, 'results', 'revision2', 'task4a', 'compact_summary.csv'))

# Big summary table: rows = (target, task, route, split), cols = acc, f1, baseline, ci
summary = t4.copy()
summary = summary.rename(columns={'norm':'route'})
summary['route'] = '4a-' + summary['route']
summary['f1_ci'] = summary['f1_ci'].astype(str)
summary = summary.sort_values(['target','task','route','split'])
summary = summary[['target','task','route','split','best_model','acc','f1','baseline','f1_ci','train_cv_f1']]
summary.to_csv(os.path.join(OUT, 'master_summary.csv'), index=False)

# Highlight cells that beat baseline AND whose 95% CI lower bound > baseline
def ci_lo(s):
    try: return float(s.strip('[]').split(',')[0])
    except Exception: return np.nan
summary['f1_ci_lo'] = summary['f1_ci'].apply(ci_lo)
summary['beats_baseline'] = summary['f1'] > summary['baseline']
summary['ci_above_baseline'] = summary['f1_ci_lo'] > summary['baseline']

split_a = summary[summary['split']=='A']
beats_a = split_a[split_a['beats_baseline']]
strong_a = split_a[split_a['ci_above_baseline']]

# Overall best per (target, task, split)
best_cells = (summary.sort_values('f1', ascending=False)
              .drop_duplicates(['target','task','split'])
              .sort_values(['target','task','split']))

md = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
with open(md, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 5 — Summary and verdict\n\n')
    f.write('### Master table (54 cells × 2 models reduced to best model per cell)\n\n')
    disp = summary[['target','task','route','split','best_model','acc','f1','baseline','f1_ci']]
    f.write(disp.to_markdown(index=False) + '\n\n')

    f.write('### Cells where F1 > baseline AND F1 CI lower-bound > baseline\n\n')
    f.write(f'- All splits: **{(summary["ci_above_baseline"]).sum()} of {len(summary)}** cells.\n')
    f.write(f'- Split A (cleanest independent test on 2023): **{(split_a["ci_above_baseline"]).sum()} of {len(split_a)}** cells.\n\n')
    if len(strong_a):
        f.write('**Split A cells where even the bootstrap CI lower-bound exceeds baseline:**\n\n')
        f.write(strong_a[['target','task','route','best_model','acc','f1','baseline','f1_ci']].to_markdown(index=False) + '\n\n')

    f.write('### Best cell per (target, task, split)\n\n')
    f.write(best_cells[['target','task','split','route','best_model','acc','f1','baseline']].to_markdown(index=False) + '\n\n')

    # ── VERDICT ─────────────────────────────────────────────────────────
    f.write('### Verdict (5–8 plain sentences)\n\n')
    f.write(
        '1. **Do the sensors track SWP at all (Task 2)?** Yes — within a season, SM40 correlates with SWP at r = 0.27–0.52 across all three years (p < 0.001), and MDS shows a weaker but consistent negative signal. TG alone is near-zero. So sensors are not blind to water status.\n\n'
        '2. **Does dendrometer clustering recover the SWP profiles (Task 3)?** No. The best dendrometer variant (MDS z-scored within plot-year, k=3) reaches ARI = 0.18 vs SWP clusters — well short of a replicated partition. TG clusters have ARI ≈ 0 (pure year-locked). Joint SWP+dendrometer clustering reaches ARI = 0.50 vs SWP-only but the outcome tests are no sharper than SWP-only.\n\n'
        '3. **Can sensor-only models identify the profiles above chance on 2023 (split A)?** For **SC**, yes: binary 2-vs-rest with N1-normalized features (RF) reaches acc = 0.81 / F1 = 0.81 on the completely independent 2023 plot, with CI [0.56, 1.00]. Binary 1-vs-2 also beats baseline (acc = 0.77 / F1 = 0.76). For **SWP**, the signal is weaker: 1v2 and 2vR N2 features beat baseline (acc ≈ 0.69 on 2023), but the 3-class task does not — on split A, SWP 3-class best F1 (0.53) is below the baseline (0.56) because cluster 0 is absent from 2023 by construction.\n\n'
        '4. **Which results are strong enough for the thesis?** (a) The within-season sensor→SWP correlations (Task 2). (b) The SC binary classifications on split A. (c) The joint SWP+dendrometer outcome tests (with year as covariate) for firmness and berry weight. The 3-class classification numbers are too close to baseline and should be reported as "sensors recover the broad high/low grouping but not the intermediate class".\n\n'
        '5. **Which results should be dropped or demoted?** The dendrometer-only clustering (Task 3) — ARI with SWP is 0.18 at best, so it does not substitute for SWP. The SWP 3-class sensor classification on 2023 (Task 4a split A) — below-baseline. The round-1 claim of acc ≈ 0.70 on 2025 for SWP (Task 0) — inflated by test-set model selection, the honest inner-CV figure is ~0.60.\n\n'
        '6. **Bottom line for the reviewer.** Sensor-only recovery of the SC profile at the binary (stressed-vs-rest) level is reproducible across an independent plot-year (acc ≥ 0.80 on 2023). Sensor-only recovery of the full 3-class SWP profile is not supported by these data. The profiles themselves remain valid as cracking descriptors — it is only the sensor-to-profile mapping that is limited by n and by class 0 being absent from 2023.\n'
    )

print('\n=== Task 5 written ===')
print('\nQuick view — best split-A cells:')
print(summary[summary["split"]=="A"].sort_values("f1", ascending=False).head(10)[
    ['target','task','route','best_model','acc','f1','baseline']].to_string(index=False))
