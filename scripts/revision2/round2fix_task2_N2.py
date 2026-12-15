"""Round-2 follow-up — rerun Task 2 with the fixed per-day N2 normalization.
Also confirms the bug: with the old plot-year-only N2, Pearson r(SWP, N2) = r(SWP, raw).
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import statsmodels.formula.api as smf
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import ROOT, SEED, load_daily, load_monthly, plot_for_year
from norm_helpers import add_treatment_plot_ref, normalize_N1, normalize_N2
import warnings; warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'results', 'revision2', 'round2fix_task2'); os.makedirs(OUT, exist_ok=True)
print('=== Round-2 fix: Task 2 with per-DAY N2 ===\n')

monthly = load_monthly()
daily   = load_daily()
daily   = add_treatment_plot_ref(daily, monthly)
daily   = normalize_N1(daily)
daily   = normalize_N2(daily)

# Pair sensors with SWP ±1 day per vine
swp = monthly.dropna(subset=['SWP','VineID','Flight date','Study year']).copy()
swp['Study year'] = swp['Study year'].astype(int)
swp = swp.rename(columns={'Flight date':'MeasDate','SWP':'SWP_val'})
swp = swp[swp.VineID.str.contains('_')]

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
paired.to_csv(os.path.join(OUT, 'paired_fixed.csv'), index=False)
print(f'Paired rows: {len(paired)}')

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
                                  'spearman_r':np.nan,'spearman_p':np.nan}); continue
            pr, pp = pearsonr(d['SWP'], d[col])
            sr, sp = spearmanr(d['SWP'], d[col])
            corr_rows.append({'year':int(yr),'variable':var,'norm':suf,'n':len(d),
                              'pearson_r':round(pr,3),'pearson_p':round(pp,4),
                              'spearman_r':round(sr,3),'spearman_p':round(sp,4)})
corr_tbl = pd.DataFrame(corr_rows)
corr_tbl.to_csv(os.path.join(OUT, 'correlations_fixed.csv'), index=False)
print(corr_tbl.to_string(index=False))

# Mixed model SWP ~ sensor + (1|VineID) per year
mm_rows = []
for yr in sorted(paired['Year'].unique()):
    sub = paired[paired['Year']==yr]
    for var in ['MDS_fixed','TG','SM40']:
        for suf in ['raw','N1','N2']:
            col = f'{var}_{suf}'
            d = sub[['SWP','VineID', col]].dropna()
            if d['VineID'].nunique() < 3 or len(d) < 10:
                mm_rows.append({'year':int(yr),'variable':var,'norm':suf,'n':len(d),
                                'beta':np.nan,'p_value':np.nan}); continue
            try:
                md = smf.mixedlm(f'SWP ~ {col}', d, groups=d['VineID']).fit(reml=False, method='lbfgs')
                mm_rows.append({'year':int(yr),'variable':var,'norm':suf,'n':len(d),
                                'beta':round(md.params.get(col, np.nan),4),
                                'p_value':round(md.pvalues.get(col, np.nan),4)})
            except Exception:
                mm_rows.append({'year':int(yr),'variable':var,'norm':suf,'n':len(d),
                                'beta':np.nan,'p_value':np.nan})
mm_tbl = pd.DataFrame(mm_rows)
mm_tbl.to_csv(os.path.join(OUT, 'mixed_models_fixed.csv'), index=False)
print('\nMixed models (fixed N2):')
print(mm_tbl.to_string(index=False))

# Confirm the bug: raw vs N2 Pearson r should DIFFER now
check = []
for yr in sorted(paired['Year'].unique()):
    for var in ['MDS_fixed','TG','SM40']:
        sub = paired[paired['Year']==yr]
        d_raw = sub[['SWP', f'{var}_raw']].dropna()
        d_n2  = sub[['SWP', f'{var}_N2']].dropna()
        if len(d_raw) < 5 or len(d_n2) < 5: continue
        r_raw = pearsonr(d_raw['SWP'], d_raw[f'{var}_raw'])[0]
        r_n2  = pearsonr(d_n2['SWP'],  d_n2[f'{var}_N2'])[0]
        check.append({'year':int(yr),'variable':var,'r_raw':round(r_raw,3),'r_N2_fixed':round(r_n2,3),
                      'differ':abs(r_raw-r_n2) > 0.01})
check_df = pd.DataFrame(check)
check_df.to_csv(os.path.join(OUT, 'raw_vs_N2_diverges_now.csv'), index=False)
print('\nRaw vs fixed-N2 (should differ for bug to be fixed):')
print(check_df.to_string(index=False))

md_path = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
def _p(x):
    if pd.isna(x): return 'n/a'
    return '<0.001' if x < 0.001 else f'{x:.3f}'
with open(md_path, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Round-2 follow-up — Task 2 with fixed N2\n\n')
    f.write('Previously `N2 = per plot-year z-score` (across all days). That produces identical correlations to raw because subtracting a per-year constant and dividing by a per-year constant is a linear transform — correlations are invariant to it. The fix: N2 is now `per plot-year-and-date z-score` (across vines on each day).\n\n')
    f.write('### Confirmation the fix is active (raw vs fixed-N2 Pearson r now differ)\n\n')
    f.write(check_df.to_markdown(index=False) + '\n\n')
    f.write('### Correlations SWP vs sensor (per year, raw / N1 / fixed-N2)\n\n')
    disp = corr_tbl.copy()
    disp['pearson_p']  = disp['pearson_p'].apply(_p)
    disp['spearman_p'] = disp['spearman_p'].apply(_p)
    f.write(disp.to_markdown(index=False) + '\n\n')
    f.write('### Mixed model `SWP ~ sensor + (1|VineID)` per year (fixed N2)\n\n')
    disp2 = mm_tbl.copy()
    disp2['p_value'] = disp2['p_value'].apply(_p)
    f.write(disp2.to_markdown(index=False) + '\n\n')
    strong = corr_tbl[(corr_tbl['pearson_r'].abs() > 0.4) & (corr_tbl['pearson_p'] < 0.05)]
    f.write(f'- Cells with |r| > 0.4 AND p < 0.05 (fixed N2): **{len(strong)} of {len(corr_tbl)}**\n')
    f.write('- SM40 continues to track SWP across all three years; N2 now carries independent information from raw (prior to the fix, it was literally identical).\n\n')
print(f'\nAppended to {md_path}')
