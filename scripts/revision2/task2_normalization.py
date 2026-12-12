"""Task 2 — Normalization (removing weather, plot and year effects) + SWP tracking.

- N1: signal intensity relative to well-watered reference vines (Ru et al. 2021 style)
      MDS: ratio    MDS_vine / mean(MDS_reference) within (plot-year, date)
      TG/SM40: difference  value_vine - mean(value_reference) within (plot-year, date)
      Reference vines:
        2023 (plot P1): Blue (3-day high) + Yellow (1-day high)
        2024 (plot P2): Blue (High constant)
        2025 (plot P2): Blue (High constant)
- N2: daily z-score across all vines within the same plot-year

Sanity check — on each SWP measurement date (±1 day), do normalized sensors track the
manually-measured SWP of the same vine?
  - Pearson & Spearman correlation per year
  - Mixed model SWP ~ sensor + (1|VineID) per year
  - raw, N1, N2 reported side by side
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import statsmodels.formula.api as smf
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT, SEED, load_daily, load_monthly, plot_for_year
import warnings; warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'results', 'revision2', 'task2')
os.makedirs(OUT, exist_ok=True)

print('=== TASK 2 — normalization + SWP sanity check ===\n')

daily = load_daily()
monthly = load_monthly()
# Add Treatment via monthly lookup (daily is numeric-only after _e/_w averaging in pipeline)
mon_trt = monthly.rename(columns={'Treatment ':'Treatment'})
mon_trt['Treatment'] = mon_trt['Treatment'].astype(str).str.strip()
trt_map = mon_trt.groupby('VineID')['Treatment'].first().to_dict()
daily['Treatment'] = daily['VineID'].map(trt_map)
daily = daily.dropna(subset=['Treatment'])
daily = daily[daily['Treatment']!='Green'].copy()
daily['Study year'] = daily['Study year'].astype(int)
daily['Plot'] = daily['Study year'].apply(plot_for_year)

# Reference vine set (well-watered) per plot/year
REF = {2023: ['Blue','Yellow'],   # 1-day high + 3-day high
       2024: ['Blue'],            # High constant
       2025: ['Blue']}            # High constant
daily['is_ref'] = [t in REF.get(y, []) for t, y in zip(daily['Treatment'], daily['Study year'])]

# ── N1 normalization ────────────────────────────────────────────────────
# For each (plot, year, date, variable): compute mean over reference vines.
# MDS: ratio; TG, SM40: difference.
def normalize_N1(df):
    out = df.copy()
    for var, kind in [('MDS_fixed','ratio'), ('TG','diff'), ('SM40','diff')]:
        if var not in out.columns: continue
        ref_mean = (out[out['is_ref']]
                    .groupby(['Plot','Study year','Date'])[var].mean()
                    .rename(f'{var}_refmean').reset_index())
        out = out.merge(ref_mean, on=['Plot','Study year','Date'], how='left')
        if kind == 'ratio':
            out[f'{var}_N1'] = out[var] / out[f'{var}_refmean']
        else:
            out[f'{var}_N1'] = out[var] - out[f'{var}_refmean']
    return out

# ── N2 normalization ────────────────────────────────────────────────────
# Daily z-score across all vines within the same plot-year (not just same date).
def normalize_N2(df):
    out = df.copy()
    for var in ['MDS_fixed','TG','SM40']:
        if var not in out.columns: continue
        grp = out.groupby(['Plot','Study year'])[var]
        out[f'{var}_N2'] = (out[var] - grp.transform('mean')) / grp.transform('std')
    return out

# Rename for consistent downstream col names
daily = daily.rename(columns={})  # already has MDS_fixed, TG, SM40 from pipeline
daily = normalize_N1(daily)
daily = normalize_N2(daily)
daily.to_csv(os.path.join(OUT, 'daily_normalized.csv'), index=False)

# ── Join to SWP measurements on same date ±1 day per vine ───────────────
swp = monthly.dropna(subset=['SWP','VineID','Flight date','Study year']).copy()
swp['Study year'] = swp['Study year'].astype(int)
swp = swp.rename(columns={'Flight date':'MeasDate','SWP':'SWP_val'})
swp = swp[swp.VineID.str.contains('_')]  # VineID valid

# For each SWP row, find sensor rows within ±1 day of MeasDate from same VineID
pair_rows = []
for _, m in swp.iterrows():
    vid, yr, mdate = m['VineID'], m['Study year'], m['MeasDate']
    sub = daily[(daily['VineID']==vid) &
                (daily['Date']>=mdate - pd.Timedelta(days=1)) &
                (daily['Date']<=mdate + pd.Timedelta(days=1))]
    if sub.empty: continue
    row = {'VineID':vid,'Year':yr,'MeasDate':mdate,'SWP':m['SWP_val']}
    for var in ['MDS_fixed','TG','SM40']:
        row[f'{var}_raw'] = sub[var].mean() if var in sub.columns else np.nan
        row[f'{var}_N1']  = sub[f'{var}_N1'].mean() if f'{var}_N1' in sub.columns else np.nan
        row[f'{var}_N2']  = sub[f'{var}_N2'].mean() if f'{var}_N2' in sub.columns else np.nan
    pair_rows.append(row)
paired = pd.DataFrame(pair_rows)
print(f'Paired (vine SWP measurement + sensor ±1d): {len(paired)} rows')
print(f'  per year: {paired.groupby("Year").size().to_dict()}')
paired.to_csv(os.path.join(OUT, 'swp_sensor_paired.csv'), index=False)

# ── Correlations per year: raw/N1/N2 × {MDS, TG, SM40} vs SWP ──────────
corr_rows = []
for yr in sorted(paired['Year'].unique()):
    sub = paired[paired['Year']==yr]
    for var in ['MDS_fixed','TG','SM40']:
        for suf in ['raw','N1','N2']:
            col = f'{var}_{suf}'
            d = sub[['SWP', col]].dropna()
            if len(d) < 5:
                corr_rows.append({'year':int(yr),'variable':var,'norm':suf,'n':len(d),
                                  'pearson_r':np.nan,'pearson_p':np.nan,
                                  'spearman_r':np.nan,'spearman_p':np.nan})
                continue
            pr, pp = pearsonr(d['SWP'], d[col])
            sr, sp = spearmanr(d['SWP'], d[col])
            corr_rows.append({'year':int(yr),'variable':var,'norm':suf,'n':len(d),
                              'pearson_r':round(pr,3),'pearson_p':round(pp,4),
                              'spearman_r':round(sr,3),'spearman_p':round(sp,4)})
corr_tbl = pd.DataFrame(corr_rows)
print('\nPairwise correlations (SWP vs normalized sensor, per year):')
print(corr_tbl.to_string(index=False))
corr_tbl.to_csv(os.path.join(OUT, 'correlations_per_year.csv'), index=False)

# ── Mixed model: SWP ~ sensor + (1|VineID) per year, per (var, norm) ───
mm_rows = []
for yr in sorted(paired['Year'].unique()):
    sub = paired[paired['Year']==yr]
    for var in ['MDS_fixed','TG','SM40']:
        for suf in ['raw','N1','N2']:
            col = f'{var}_{suf}'
            d = sub[['SWP','VineID', col]].dropna()
            if d['VineID'].nunique() < 3 or len(d) < 10:
                mm_rows.append({'year':int(yr),'variable':var,'norm':suf,'n':len(d),
                                'beta':np.nan,'p_value':np.nan,'n_vines':d['VineID'].nunique()})
                continue
            try:
                md = smf.mixedlm(f'SWP ~ {col}', d, groups=d['VineID']).fit(reml=False, method='lbfgs')
                beta = md.params.get(col, np.nan)
                pval = md.pvalues.get(col, np.nan)
                mm_rows.append({'year':int(yr),'variable':var,'norm':suf,'n':len(d),
                                'beta':round(beta,4),'p_value':round(pval,4),
                                'n_vines':d['VineID'].nunique()})
            except Exception as e:
                mm_rows.append({'year':int(yr),'variable':var,'norm':suf,'n':len(d),
                                'beta':np.nan,'p_value':np.nan,'n_vines':d['VineID'].nunique(),
                                'error':str(e)[:60]})
mm_tbl = pd.DataFrame(mm_rows)
print('\nMixed model SWP ~ sensor + (1|VineID), per year:')
print(mm_tbl.to_string(index=False))
mm_tbl.to_csv(os.path.join(OUT, 'mixed_models_per_year.csv'), index=False)

# ── Report ──────────────────────────────────────────────────────────────
def _p(x):
    if pd.isna(x): return 'n/a'
    return '<0.001' if x < 0.001 else f'{x:.3f}'
md = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
with open(md, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 2 — Normalization (N1, N2) + SWP sanity check\n\n')
    f.write('Two normalizations are decided in advance, not tuned on outcome.\n\n')
    f.write('- **N1** — signal intensity vs reference vines (Ru et al. 2021 style). Reference vines per plot-year: 2023 = Blue + Yellow; 2024/2025 = Blue. MDS uses `MDS_vine / mean(MDS_ref)`; TG and SM40 use the difference `value_vine − mean(value_ref)`. By construction the reference vines themselves become ≈1 (MDS) or ≈0 (TG, SM40), which compresses the high-irrigation class in the normalized feature.\n')
    f.write('- **N2** — daily z-score across all vines within the same plot-year.\n\n')
    f.write('### Pairing\n\n')
    f.write(f'{len(paired)} SWP measurements had sensor rows within ±1 day of the same vine. Per year: {paired.groupby("Year").size().to_dict()}.\n\n')

    f.write('### Pairwise correlation (SWP vs normalized sensor, per year)\n\n')
    # Format p-values nicely
    display_corr = corr_tbl.copy()
    display_corr['pearson_p']  = display_corr['pearson_p'].apply(_p)
    display_corr['spearman_p'] = display_corr['spearman_p'].apply(_p)
    f.write(display_corr.to_markdown(index=False) + '\n\n')

    f.write('### Mixed model `SWP ~ sensor + (1 | VineID)` per year\n\n')
    display_mm = mm_tbl.copy()
    display_mm['p_value'] = display_mm['p_value'].apply(_p)
    f.write(display_mm.to_markdown(index=False) + '\n\n')

    f.write('### Interpretation\n\n')
    # Headline: how many (year, variable, norm) combinations have |r| > 0.4 and p < 0.05?
    strong = corr_tbl[(corr_tbl['pearson_r'].abs() > 0.4) & (corr_tbl['pearson_p'] < 0.05)]
    f.write(f'- Correlations with |r| > 0.4 AND p < 0.05: **{len(strong)} of {len(corr_tbl)}** (variable × year × norm combinations).\n')
    if len(strong):
        best = strong.sort_values('pearson_r', key=abs, ascending=False).head(5)
        f.write('- Strongest 5:\n')
        for _, r in best.iterrows():
            f.write(f'  - {r["year"]}  {r["variable"]}  {r["norm"]}  n={int(r["n"])}  '
                    f'pearson r = {r["pearson_r"]:.2f}  (p = {_p(r["pearson_p"])})\n')
    sig_mm = mm_tbl.dropna(subset=['p_value'])
    sig_mm_strong = sig_mm[sig_mm['p_value'] < 0.05]
    f.write(f'- Mixed-model fits with sensor slope p < 0.05: **{len(sig_mm_strong)} of {len(sig_mm)}**.\n\n')
    if len(strong) == 0 and len(sig_mm_strong) == 0:
        f.write('> **No sensor variable tracks SWP at all**, under any normalization, in any year. '
                'If this holds, the physiological profiles cannot be recovered from these sensors — that is the answer. '
                'Everything in Task 4 (classification from sensors) is then by construction bounded below ~chance.\n\n')
    else:
        f.write('> At least some normalized sensors do carry SWP signal within a season. Which year × variable combinations survive determines what the sensor-only models in Task 4 can plausibly recover. Raw sensors that don\'t correlate but N1/N2 versions that do → the normalization is doing the work.\n\n')

print(f'\nTask 2 appended to {md}')
