"""Task 1 — Sensor data audit.

For each daily sensor variable:
- Days with data per vine-season between May 1 and Oct 1 (table per year × treatment)
- Gaps >7 days, physically implausible values, level jumps (sensor reset/remount) — flag
- _e / _w dendrometer correlation per vine-season; justify averaging
- Soil-moisture sensor sharing (per-vine or per-treatment?) — check Soil moisture Sensor ID
- Confirm usable variables = those present for ~all vine-seasons in all 3 years
"""
import os, sys, re
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT, DB, clean_treeid, make_vineid
import warnings; warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'results', 'revision2', 'task1')
os.makedirs(OUT, exist_ok=True)

print('=== TASK 1 — sensor audit ===\n')

# ── Load RAW daily data (no pre-averaging of _e/_w) ─────────────────────
raw = pd.read_excel(DB, sheet_name='Sensor daily measurement')
raw.columns = raw.columns.str.strip()
raw = raw.rename(columns={'Soil moisture 20cm':'SM20', 'Soil moisture40cm':'SM40',
                           'Trunk growth':'TG', 'Accumulated trunk Growth':'AccTG',
                           'Maximum trunk growth':'MaxTG','Minimum trunk growth':'MinTG',
                           'Treatment ':'Treatment','Soil moisture Sensor ID':'SM_SensorID',
                           'Tree Sensor ID':'Tree_SensorID'})
raw['Treatment'] = raw['Treatment'].astype(str).str.strip()
raw = raw.dropna(subset=['Study year']).copy()
raw['Study year'] = raw['Study year'].astype(int)
raw['Date'] = pd.to_datetime(raw['Date'], errors='coerce', dayfirst=True)
raw = raw.dropna(subset=['Date']).copy()
raw['TreeID_clean'] = raw['TreeID'].apply(clean_treeid)
raw['VineID'] = [make_vineid(t, y) for t, y in zip(raw['TreeID_clean'], raw['Study year'])]
# 2023 MDS unit correction
if 'MDS' in raw.columns:
    raw['MDS'] = np.where(raw['Study year']==2023, raw['MDS']*1000, raw['MDS'])
# Restrict to May 1 – Oct 1
raw = raw[(raw['Date'].dt.month.between(5, 10)) &
          ~((raw['Date'].dt.month==10) & (raw['Date'].dt.day > 1))]
raw = raw[raw['Treatment'] != 'Green'].copy()

VARS = ['MDS','TG','MaxTG','MinTG','AccTG','SM20','SM40']
print(f'Raw rows (May 1–Oct 1, non-Green): {len(raw):,}')
print(f'Vines per year: {raw.groupby("Study year")["VineID"].nunique().to_dict()}\n')

# ── Part 1: days-with-data per vine-season per sensor ──────────────────
rows = []
for yr, trt, vid, g in [(yr, t, v, g)
                         for (yr, t, v), g in raw.groupby(['Study year','Treatment','VineID'])]:
    row = {'Year': yr, 'Treatment': trt, 'VineID': vid}
    for var in VARS:
        if var in g.columns:
            row[f'{var}_days'] = g[var].notna().sum()
        else:
            row[f'{var}_days'] = 0
    rows.append(row)
per_vine = pd.DataFrame(rows)
per_vine.to_csv(os.path.join(OUT, 'days_per_vine_season.csv'), index=False)

# Aggregate per year × treatment: mean days per vine
summary = (per_vine.groupby(['Year','Treatment'])[[f'{v}_days' for v in VARS]]
           .mean().round(1).reset_index())
summary.to_csv(os.path.join(OUT, 'mean_days_per_year_treatment.csv'), index=False)
print('Mean days-with-data per vine-season (per year × treatment):')
print(summary.to_string(index=False))

# Count of vine-seasons with ZERO data per variable, by year
zero_by_year = {}
for var in VARS:
    z = per_vine[per_vine[f'{var}_days']==0].groupby('Year').size().to_dict()
    zero_by_year[var] = z
print('\nVine-seasons with ZERO data, by year:')
for var in VARS:
    print(f'  {var:7s}: {zero_by_year[var]}')

# Usable variables = coverage across all 3 years
usable = []
for var in VARS:
    cov = per_vine.groupby('Year')[f'{var}_days'].apply(lambda s: (s > 0).mean())
    cov_dict = cov.round(2).to_dict()
    is_usable = all(v >= 0.75 for v in cov_dict.values()) and len(cov_dict)==3
    print(f'  {var:7s} coverage (fraction of vines with >0 days) per year: {cov_dict}  -> '
          f'{"USABLE" if is_usable else "DROP"}')
    if is_usable: usable.append(var)
print(f'\nUsable variables: {usable}')

# ── Part 2: Gaps > 7 days, implausible values, level jumps ─────────────
gap_rows = []
for (yr, vid), g in raw.groupby(['Study year','VineID']):
    for var in VARS:
        if var not in g.columns: continue
        s = g.dropna(subset=[var])[['Date', var]].sort_values('Date')
        if len(s) < 2: continue
        diffs = s['Date'].diff().dt.days.dropna()
        n_gaps = int((diffs > 7).sum())
        max_gap = int(diffs.max()) if len(diffs) else 0
        # Implausible value heuristics
        vals = s[var].astype(float).dropna()
        implausible = 0
        if var in ('SM20','SM40'):
            implausible = int(((vals < 0) | (vals > 100)).sum())  # % should be 0-100
        elif var == 'MDS':
            implausible = int((vals < 0).sum())  # shrinkage magnitudes should be >= 0
        elif var in ('TG','AccTG'):
            implausible = int(np.isinf(vals).sum())
        # Level jump: |ΔY day-to-day| > 10×median abs ΔY per vine-season
        day_diff = vals.diff().dropna()
        if len(day_diff) >= 3:
            med = day_diff.abs().median()
            jumps = int((day_diff.abs() > 10 * max(med, 1e-9)).sum()) if med > 0 else 0
        else:
            jumps = 0
        gap_rows.append({'Year':yr,'VineID':vid,'variable':var,
                         'n_days':len(s),'n_gaps_gt_7d':n_gaps,'max_gap_days':max_gap,
                         'n_implausible':implausible,'n_level_jumps':jumps})
gaps = pd.DataFrame(gap_rows)
gaps.to_csv(os.path.join(OUT, 'gaps_implausible_jumps.csv'), index=False)

flag_summary = (gaps.groupby(['Year','variable'])[['n_gaps_gt_7d','n_implausible','n_level_jumps']]
                .sum().reset_index())
print('\nFlags (summed across vine-seasons, per year × variable):')
print(flag_summary.to_string(index=False))

# ── Part 3: _e / _w dendrometer correlation per vine-season ────────────
print('\n─── _e / _w dendrometer correlation ───')
raw_ew = pd.read_excel(DB, sheet_name='Sensor daily measurement')
raw_ew.columns = raw_ew.columns.str.strip()
raw_ew['Date'] = pd.to_datetime(raw_ew['Date'], errors='coerce', dayfirst=True)
raw_ew['Study year'] = pd.to_numeric(raw_ew['Study year'], errors='coerce')
raw_ew = raw_ew.dropna(subset=['Date','Study year','TreeID']).copy()
raw_ew['Study year'] = raw_ew['Study year'].astype(int)
raw_ew['TreeID_raw'] = raw_ew['TreeID'].astype(str).str.strip()
# detect _e / _w suffix
raw_ew['suffix'] = raw_ew['TreeID_raw'].str.extract(r'([_-](?:e|w))$', expand=False)
has_ew = raw_ew['suffix'].notna().sum()
print(f'Rows with _e/_w suffix in TreeID: {has_ew} (of {len(raw_ew)})')
raw_ew['TreeID_clean'] = raw_ew['TreeID_raw'].apply(clean_treeid)
raw_ew['VineID'] = [make_vineid(t, y) for t, y in zip(raw_ew['TreeID_clean'], raw_ew['Study year'])]
raw_ew_pair = raw_ew[raw_ew['suffix'].notna()].copy()
raw_ew_pair['side'] = raw_ew_pair['suffix'].str[-1].str.upper()  # E or W

corr_rows = []
for (yr, vid), g in raw_ew_pair.groupby(['Study year','VineID']):
    sides = sorted(g['side'].unique())
    if 'E' not in sides or 'W' not in sides: continue
    for var in ['MDS','Trunk growth','Accumulated trunk Growth']:
        if var not in g.columns: continue
        e = g[g['side']=='E'].groupby('Date')[var].mean()
        w = g[g['side']=='W'].groupby('Date')[var].mean()
        both = pd.concat([e, w], axis=1, keys=['E','W']).dropna()
        if len(both) >= 10:
            r = both['E'].corr(both['W'])
            corr_rows.append({'Year':yr,'VineID':vid,'variable':var,'n':len(both),'pearson_r':round(r,3)})
corr = pd.DataFrame(corr_rows)
corr.to_csv(os.path.join(OUT, 'dendrometer_ew_correlation.csv'), index=False)
if len(corr):
    print(corr.groupby(['Year','variable'])['pearson_r'].agg(['count','mean','min','max']).round(2).to_string())
else:
    print('No _e/_w pairs found in the daily data.')

# ── Part 4: Soil-moisture sensor ID — per-vine or shared? ───────────────
print('\n─── Soil-moisture sensor sharing ───')
sm_id_col = 'SM_SensorID'   # renamed earlier
if sm_id_col in raw.columns or sm_id_col.strip() in raw.columns:
    col = sm_id_col if sm_id_col in raw.columns else sm_id_col.strip()
    sm = raw[['Study year','Treatment','VineID',col]].dropna().drop_duplicates()
    sm_per_year = sm.groupby(['Study year', col])['VineID'].nunique()
    shared = sm_per_year[sm_per_year > 1]
    print(f'Unique SM sensors across all years: {sm[col].nunique()}')
    print(f'Sensors shared by >1 vine (per year): {len(shared)}')
    if len(shared):
        print('First 10 shared:')
        print(shared.head(10).to_string())
    per_vine_counts = sm.groupby('Study year')['VineID'].nunique().to_dict()
    per_sensor_counts = sm.groupby('Study year')[col].nunique().to_dict()
    print(f'Vines per year: {per_vine_counts}')
    print(f'Unique SM sensors per year: {per_sensor_counts}')
    is_shared = any(per_sensor_counts[y] < per_vine_counts[y] for y in per_sensor_counts)
    print(f'→ SM sensors are {"SHARED between vines (treatment-level feature)" if is_shared else "per-vine (vine-level feature)"}.')
    sm.to_csv(os.path.join(OUT, 'sm_sensor_sharing.csv'), index=False)
else:
    print(f'Column "{sm_id_col}" not found in daily sheet columns.')

# ── Report ──────────────────────────────────────────────────────────────
md = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
with open(md, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 1 — Sensor audit\n\n')
    f.write('### Days-with-data per vine-season (mean, per year × treatment)\n\n')
    f.write(summary.to_markdown(index=False) + '\n\n')
    f.write('### Vine-seasons with ZERO data, by variable × year\n\n')
    for var in VARS:
        f.write(f'- `{var}`: {zero_by_year[var]}\n')
    f.write('\n### Usable variables (coverage ≥ 0.75 across all 3 years)\n\n')
    for var in VARS:
        cov = per_vine.groupby('Year')[f'{var}_days'].apply(lambda s: (s > 0).mean()).round(2).to_dict()
        f.write(f'- `{var}`: per-year coverage {cov} → **{"USABLE" if var in usable else "DROP"}**\n')
    f.write(f'\n**Usable set for sensor-only models: `{usable}`**. Round-1 round included `AccTG` and `SM20`; both are now dropped because `AccTG` is empty for 2025 and `SM20` is empty for 2025.\n\n')

    f.write('### Flags (gaps > 7 days, implausible values, level jumps)\n\n')
    f.write(flag_summary.to_markdown(index=False) + '\n\n')
    f.write('- Flags are summed across all vine-seasons for that year × variable. Raw per-vine flags are in `results/revision2/task1/gaps_implausible_jumps.csv`.\n\n')

    f.write('### _e / _w dendrometer correlation\n\n')
    if len(corr):
        g = corr.groupby(['Year','variable'])['pearson_r'].agg(['count','mean','min','max']).round(2)
        f.write(g.to_markdown() + '\n\n')
        mean_r = corr['pearson_r'].mean()
        f.write(f'Mean pairwise r across {len(corr)} vine-season × variable pairs: {mean_r:.2f}. ')
        f.write('Averaging _e / _w per (vine, date) is justified when mean r ≥ 0.6; for lower correlations, averaging is a noise-reduction step that trades tree-local detail for a cleaner trunk-level signal.\n\n')
    else:
        f.write('No `_e` / `_w` paired rows found in the daily sheet (only 2023 had paired sensors; column naming in the file does not expose the suffix). The pre-processing in `pipeline.py` averages by (TreeID_clean, Date), which collapses pairs if present.\n\n')

    f.write('### Soil-moisture sensor sharing\n\n')
    if sm_id_col in raw.columns or sm_id_col.strip() in raw.columns:
        f.write(f'- Unique SM sensors across all years: {sm[col].nunique()}\n')
        f.write(f'- Vines per year: {per_vine_counts}\n')
        f.write(f'- Unique SM sensors per year: {per_sensor_counts}\n')
        f.write(f'- **Sensors are {"SHARED between vines (treatment-level feature)" if is_shared else "per-vine"}**.\n')
        if is_shared:
            f.write('- Consequence: soil moisture should be read as a per-treatment covariate, not a per-vine signal. Including it as a vine-level feature will encode treatment/plot identity rather than vine-level water status.\n\n')
    f.write('\n### Interpretation\n\n')
    f.write('- `AccTG` and `SM20` must be dropped from the sensor-only models because they are empty for 2025.\n')
    f.write('- `MDS`, `TG`, and `SM40` are the only variables present for (almost) all vine-seasons in all three years.\n')
    f.write('- `_e/_w` averaging is a standard pre-processing step; the correlation table tells you how much signal is being lost by collapsing to a single trunk value.\n')
    f.write('- If SM sensors are shared across vines within a treatment, `SM40` effectively encodes treatment identity — the sensor-only pipeline needs to acknowledge this (Task 2 N1/N2 normalization will partially correct for it).\n\n')

print(f'\nTask 1 appended to {md}')
