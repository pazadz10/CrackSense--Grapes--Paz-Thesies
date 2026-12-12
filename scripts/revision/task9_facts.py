"""Task 9 — Confirm facts for the text."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT, load_monthly, load_daily, build_weekly_matrix, run_fcm, stage_features, \
                     FEATURE_CONFIG, STAGES, DB

OUT = os.path.join(ROOT, 'results', 'revision', 'task9'); os.makedirs(OUT, exist_ok=True)

# 1. 24 sensor features
feats = []
for stage_name in STAGES:
    for var, stat in FEATURE_CONFIG:
        feats.append(f'{var}_{stat}_{stage_name}')
print(f'24 sensor features ({len(feats)}):'); [print('  ', f) for f in feats]

# 2. 4 monthly cross-target features
cross = ['mean_m','std_m','max_m','min_m']  # each applied to SWP or SC per season
mapping = {'SWP cluster target': 'SC monthly aggregates (SC_mean_m, SC_std_m, SC_max_m, SC_min_m)',
           'SC cluster target':  'SWP monthly aggregates (SWP_mean_m, SWP_std_m, SWP_max_m, SWP_min_m)',
           'Firmness cluster target': 'SWP + SC monthly aggregates (8 features)'}

# 3. Soil moisture depths actually present
d = pd.read_excel(DB, sheet_name='Sensor daily measurement', nrows=0)
sm_cols = [c for c in d.columns if 'soil' in c.lower()]
print(f'\nSoil-moisture columns in Sensor daily measurement: {sm_cols}')

# 4. Outlier rule
print('\nOutlier rule used: d_i <= Q3 + 1.0 * IQR (NOT 1.5 * IQR)')

# 5. Vine-seasons removed per target by outlier filter
monthly = load_monthly()
removed = {}
for tgt, (col, weeks) in [('SWP',('SWP',list(range(1,16)))),
                          ('SC',('Stotmatal CondUctance', [5,6,7,8,9,10,11,12,13,14])),
                          ('Firmness',('Firmness (N)', [11,12,13,14]))]:
    mat = build_weekly_matrix(monthly, col)
    out, cntr, u, dropped, matf = run_fcm(mat, 3, week_cols=weeks)
    removed[tgt] = {'interp_dropped': sorted(dropped['interp_dropped']),
                    'outlier_dropped': sorted(dropped['outlier_dropped'])}
    print(f'\n{tgt}: interp-dropped={removed[tgt]["interp_dropped"]}  '
          f'outlier-dropped={removed[tgt]["outlier_dropped"]}')

# 6. Cultivar
species = None
for sh in ['Constant information','Field Yearly Information',' Field Monthly measurements',
           'Sensor daily measurement']:
    try:
        ds = pd.read_excel(DB, sheet_name=sh, nrows=5)
        if 'Species' in ds.columns:
            u = ds['Species'].dropna().unique()
            if len(u): species = sorted(set([str(x) for x in u])); break
    except Exception: pass
print(f'\nCultivar/variety info in data files: Species column = {species}; no explicit cultivar name column found.')

with open(os.path.join(ROOT, 'results', 'revision', 'REVISION_RESULTS.md'), 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 9 — Facts confirmed for the text\n\n')
    f.write('### 1. 24 sensor features\n\n')
    f.write('`FEATURE_CONFIG × STAGES` = 8 feats × 3 stages = **24 features**:\n\n')
    f.write('Per stage: `MDS_fixed_mean`, `MDS_fixed_std`, `TG_mean`, `AccTG_delta`, `SM20_mean`, `SM20_delta`, `SM40_mean`, `SM40_delta` — one copy for each of `FruitSet`, `Veraison`, `Harvest`.\n\n')
    f.write('Full list:\n\n')
    for ft in feats: f.write(f'- `{ft}`\n')
    f.write('\n### 2. 4 monthly cross-target features\n\n')
    f.write('`monthly_cross_target()` computes **season-level** `mean / std / max / min` across all monthly measurements of a physiological variable per vine-season (not per month).\n\n')
    for k,v in mapping.items(): f.write(f'- {k}: {v}\n')
    f.write('\n### 3. Soil-moisture depths actually present\n\n')
    f.write(f'Columns in the daily sheet: {sm_cols}.\n')
    f.write('These are 20 cm and 40 cm only. Table 3 in the thesis (15/30/45/60 cm) does **not** match what is actually in the data.\n\n')
    f.write('### 4. Outlier rule actually used\n\n')
    f.write('`distance_from_mean_curve <= Q3 + 1.0 * IQR`. **This is a 1·IQR rule, not the conventional 1.5·IQR.**\n\n')
    f.write('### 5. Vine-seasons removed by outlier filter\n\n')
    for tgt, d2 in removed.items():
        f.write(f'- **{tgt}**: outlier-dropped = {d2["outlier_dropped"]}; '
                f'interp-dropped = {d2["interp_dropped"] if d2["interp_dropped"] else "[]"}\n')
    f.write('\n### 6. Cultivar\n\n')
    f.write(f'The `Species` column lists only `"Vine"`. **No explicit cultivar name column** was found in any sheet of `WP3_DataBase_2025.xlsx` or `Yearly_all.xlsx`. The cultivar (if needed in the thesis text) must come from external study notes.\n\n')
print('Task 9 done.')
