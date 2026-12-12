"""Task 6 — Robustness of outcome vs SWP-cluster tests to year and vine identity.
- outcome ~ C(cluster) + C(year) via OLS with type-II ANOVA
- outcome ~ C(cluster) + (1|year) mixed model
- outcome ~ C(cluster) + (1|VineID) mixed model
- within-year tests (descriptive only)
"""
import os, sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import f_oneway, kruskal
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT, SEED, load_monthly, load_cracking, build_weekly_matrix, run_fcm

OUT = os.path.join(ROOT, 'results', 'revision', 'task6'); os.makedirs(OUT, exist_ok=True)
monthly = load_monthly()

# SWP clusters
mat = build_weekly_matrix(monthly, 'SWP')
swp_out, *_ = run_fcm(mat, 3, week_cols=list(range(1,16)))
swp = swp_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = swp['VineID_season'].str.rsplit('_', n=1, expand=True)
swp['VineID'] = parts[0]; swp['Year'] = parts[1].astype(int)

# Outcomes
lastHC, lastSev = load_cracking()
firm_long = (monthly[['VineID','Study year','Flight date','Firmness (N)']]
             .dropna(subset=['Firmness (N)','VineID','Study year']))
final_firm = (firm_long.sort_values(['VineID','Study year','Flight date'])
              .groupby(['VineID','Study year'], as_index=False).tail(1)
              .rename(columns={'Firmness (N)':'FinalFirmness','Study year':'Year'}))

def merge_out(df_out, col):
    return pd.merge(df_out, swp[['VineID','Year','Cluster']], on=['VineID','Year']).dropna(subset=[col,'Cluster'])

tests = {
    'Healthy %':    (merge_out(lastHC.rename(columns={'HC':'y'}), 'y'), 'y'),
    'Severity':     (merge_out(lastSev.rename(columns={'Sev':'y'}), 'y'), 'y'),
    'End-firmness': (merge_out(final_firm.rename(columns={'FinalFirmness':'y'}), 'y'), 'y'),
}

rows = []
for name, (mg, col) in tests.items():
    mg = mg.copy()
    mg['Cluster'] = mg['Cluster'].astype(int).astype('category')
    mg['Year']    = mg['Year'].astype(int).astype('category')
    # OLS with year covariate
    try:
        m_ols = smf.ols(f'{col} ~ C(Cluster) + C(Year)', data=mg).fit()
        aov = sm.stats.anova_lm(m_ols, typ=2)
        p_cl_adj = aov.loc['C(Cluster)','PR(>F)']
        p_yr_adj = aov.loc['C(Year)','PR(>F)']
        f_cl = aov.loc['C(Cluster)','F']
        f_yr = aov.loc['C(Year)','F']
    except Exception as e:
        p_cl_adj = p_yr_adj = f_cl = f_yr = np.nan
    # Mixed with random year
    try:
        m_yr = smf.mixedlm(f'{col} ~ C(Cluster)', mg, groups=mg['Year']).fit(reml=False)
        m_yr_0 = smf.mixedlm(f'{col} ~ 1', mg, groups=mg['Year']).fit(reml=False)
        from scipy.stats import chi2
        LR = 2*(m_yr.llf - m_yr_0.llf); df_ = m_yr.df_modelwc - m_yr_0.df_modelwc
        p_cl_yr = 1 - chi2.cdf(LR, max(1, int(df_)))
    except Exception: p_cl_yr = np.nan
    # Mixed with random VineID
    try:
        m_v = smf.mixedlm(f'{col} ~ C(Cluster)', mg, groups=mg['VineID']).fit(reml=False)
        m_v_0 = smf.mixedlm(f'{col} ~ 1', mg, groups=mg['VineID']).fit(reml=False)
        LR2 = 2*(m_v.llf - m_v_0.llf); df_2 = m_v.df_modelwc - m_v_0.df_modelwc
        p_cl_v = 1 - chi2.cdf(LR2, max(1, int(df_2)))
    except Exception: p_cl_v = np.nan
    rows.append({'outcome':name,'n':len(mg),
                 'OLS_F_Cluster':round(f_cl,3) if pd.notna(f_cl) else np.nan,
                 'OLS_p_Cluster':round(p_cl_adj,4) if pd.notna(p_cl_adj) else np.nan,
                 'OLS_F_Year':round(f_yr,3) if pd.notna(f_yr) else np.nan,
                 'OLS_p_Year':round(p_yr_adj,4) if pd.notna(p_yr_adj) else np.nan,
                 'Mixed(1|year)_p_Cluster':round(p_cl_yr,4) if pd.notna(p_cl_yr) else np.nan,
                 'Mixed(1|VineID)_p_Cluster':round(p_cl_v,4) if pd.notna(p_cl_v) else np.nan})

tbl = pd.DataFrame(rows)
print('\nTask 6 — year/VineID-adjusted SWP cluster tests:')
print(tbl.to_string(index=False))
tbl.to_csv(os.path.join(OUT, 'adjusted_tests.csv'), index=False)

# Within-year firmness
within = []
for yr in [2023, 2024, 2025]:
    mg = tests['End-firmness'][0]
    sub = mg[mg['Year'].astype(int)==yr]
    if sub['Cluster'].nunique() < 2 or len(sub) < 4:
        within.append({'year':yr,'n':len(sub),'note':'too few groups/rows'}); continue
    groups = [g['y'].values for _,g in sub.groupby('Cluster')]
    F,pA = f_oneway(*groups); H,pK = kruskal(*groups)
    within.append({'year':yr,'n':len(sub),
                   'ANOVA_F':round(F,3),'p_ANOVA':round(pA,4),
                   'KW_H':round(H,3),'p_KW':round(pK,4)})
wtbl = pd.DataFrame(within)
print('\nWithin-year firmness vs SWP cluster:')
print(wtbl.to_string(index=False))
wtbl.to_csv(os.path.join(OUT, 'within_year_firmness.csv'), index=False)

with open(os.path.join(ROOT, 'results', 'revision', 'REVISION_RESULTS.md'), 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 6 — Robustness of SWP cluster effect to year and vine identity\n\n')
    f.write('`outcome ~ C(Cluster) + C(Year)` (OLS type-II ANOVA) and mixed models `outcome ~ C(Cluster) + (1|year)`, `(1|VineID)`.\n\n')
    f.write(tbl.to_markdown(index=False) + '\n\n')
    f.write('### Within-year firmness\n\n')
    f.write(wtbl.to_markdown(index=False) + '\n\n')
    f.write('### Interpretation\n\n')
    f.write('If `OLS_p_Cluster` stays low after including year as a fixed covariate, the cluster effect is not explained by year-to-year variation. The mixed-model p-values test the same thing with year or VineID as random effects — the common criterion is that the cluster effect remains significant at α=0.05 in at least the mixed `(1|year)` model.\n\n')
print('Task 6 done.')
