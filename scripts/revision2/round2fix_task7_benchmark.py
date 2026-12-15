"""Round-2 follow-up — Task 7: variance benchmark.

For each outcome in {firmness, berry weight, healthy %, severity}, compare how much
variance is explained (adjusted R², AIC, with C(Year) covariate) by:
  (a) SWP profile (categorical, k=3)
  (b) seasonal mean SWP
  (c) late-season mean SWP (weeks 11-15)
  (d) cumulative inverse SWP (CIΨstem, Kushwaha et al. 2026 §2.2)
  (e) irrigation treatment (categorical)
  (f) MDS-N2 profile (categorical, k=3)
"""
import os, sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import skfuzzy as fuzz
from numpy.linalg import norm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import ROOT, SEED, load_monthly, load_daily, load_cracking, load_yearly_info, \
                      build_weekly_matrix, run_fcm
from norm_helpers import add_treatment_plot_ref, normalize_N2
import warnings; warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'results', 'revision2', 'round2fix_task7'); os.makedirs(OUT, exist_ok=True)
print('=== Round-2 fix: Task 7 benchmark ===\n')

monthly = load_monthly()
daily   = load_daily()
daily   = add_treatment_plot_ref(daily, monthly)

# ── (a) SWP profile ─────────────────────────────────────────────────────
swp_out, *_ = run_fcm(build_weekly_matrix(monthly, 'SWP'), 3, week_cols=list(range(1,16)))
swp_prof = swp_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season','Cluster':'SWP_Profile'})
parts = swp_prof['VineID_season'].str.rsplit('_', n=1, expand=True)
swp_prof['VineID'] = parts[0]; swp_prof['Year'] = parts[1].astype(int)

# ── (b) seasonal mean SWP, (c) late-season mean SWP, (d) CIΨstem ───────
mnt = monthly.rename(columns={'Flight date':'Date','SWP':'SWP_val'})
mnt = mnt.dropna(subset=['SWP_val','VineID','Study year','Date']).copy()
mnt['Study year'] = mnt['Study year'].astype(int)

def _week_of_season(date):
    y = date.year
    return (date - pd.Timestamp(f'{y}-05-01')).days // 7 + 1
mnt['SeasWeek'] = mnt['Date'].apply(_week_of_season)
mnt['Y'] = mnt['Study year']

season_mean = (mnt.groupby(['VineID','Y'])['SWP_val'].mean().reset_index()
               .rename(columns={'Y':'Year','SWP_val':'SWP_season_mean'}))
late_mean = (mnt[mnt['SeasWeek'].between(11,15)].groupby(['VineID','Y'])['SWP_val'].mean().reset_index()
             .rename(columns={'Y':'Year','SWP_val':'SWP_late_mean'}))

# CIΨstem = cumulative sum of |negative SWP × days between measurements|
# Approx per Kushwaha 2026: integrate (-SWP) with respect to day-of-year.
ci_rows = []
for (vid, yr), g in mnt.groupby(['VineID','Y']):
    g = g.sort_values('Date')
    if len(g) < 2:
        ci_rows.append({'VineID':vid,'Year':int(yr),'CI_Psi_stem':np.nan}); continue
    # trapezoidal integration of (-SWP) over days from first to last measurement
    days = (g['Date'] - g['Date'].iloc[0]).dt.days.values.astype(float)
    y = -g['SWP_val'].values  # positive when stressed (more negative SWP)
    integ = np.trapz(y, days)
    ci_rows.append({'VineID':vid,'Year':int(yr),'CI_Psi_stem':float(integ)})
ci_df = pd.DataFrame(ci_rows)

# ── (e) irrigation treatment ───────────────────────────────────────────
mon_trt = monthly.rename(columns={'Treatment ':'Treatment'})
mon_trt['Treatment'] = mon_trt['Treatment'].astype(str).str.strip()
trt_map = mon_trt.groupby(['VineID','Study year'])['Treatment'].first().reset_index().rename(
    columns={'Study year':'Year'})

# ── (f) MDS-N2 profile ─────────────────────────────────────────────────
daily = normalize_N2(daily, vars_=('MDS_fixed',))  # per-day z-score fix
# Weekly matrix of MDS-N2
d = daily[['VineID','Study year','Date','MDS_fixed_N2']].dropna(subset=['MDS_fixed_N2']).copy()
d['Study year'] = d['Study year'].astype(int)
d['WeekOfYear'] = (d['Date'].dt.dayofyear // 7) + 1
first = d.groupby('Study year')['WeekOfYear'].min().to_dict()
d['Week'] = d['WeekOfYear'] - d['Study year'].map(first) + 1
d['_ts'] = d['VineID']+'_'+d['Study year'].astype(str)
w = d.groupby(['_ts','Week'])['MDS_fixed_N2'].mean().reset_index()
mat = w.pivot(index='_ts', columns='Week', values='MDS_fixed_N2').reindex(columns=list(range(1,16)))
mat = mat[~mat.index.astype(str).str.contains('Green', case=False)]
mat_i = mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
mc = mat_i.mean(axis=0); dd = mat_i.apply(lambda r: norm(r.values-mc.values), axis=1)
Q1,Q3 = dd.quantile(.25), dd.quantile(.75); IQR = Q3-Q1
mat_f = mat_i[dd <= Q3+IQR]
cntr, u, *_ = fuzz.cluster.cmeans(mat_f.T.values, c=3, m=2, error=0.005, maxiter=1000, init=None, seed=SEED)
lbl = np.argmax(u.T, axis=1)
mds_prof = pd.DataFrame({'MDS_N2_Profile':lbl}, index=mat_f.index)
mds_prof.index.name = 'VineID_season'
mds_prof = mds_prof.reset_index()
parts = mds_prof['VineID_season'].str.rsplit('_', n=1, expand=True)
mds_prof['VineID'] = parts[0]; mds_prof['Year'] = parts[1].astype(int)
print(f'MDS-N2 profile: n = {len(mds_prof)}')

# ── Outcomes ───────────────────────────────────────────────────────────
lastHC, lastSev = load_cracking()
firm_long = (monthly[['VineID','Study year','Flight date','Firmness (N)']]
             .dropna(subset=['Firmness (N)','VineID','Study year']))
final_firm = (firm_long.sort_values(['VineID','Study year','Flight date'])
              .groupby(['VineID','Study year'], as_index=False).tail(1)
              .rename(columns={'Firmness (N)':'Firmness','Study year':'Year'}))
yld = load_yearly_info()[['VineID','Year','TotalWeight','BerryWeight','ClustersPerVine']]

# One merged data frame at vine-season level
base = season_mean.merge(late_mean, on=['VineID','Year'], how='outer')
base = base.merge(ci_df, on=['VineID','Year'], how='outer')
base = base.merge(trt_map, on=['VineID','Year'], how='left')
base = base.merge(swp_prof[['VineID','Year','SWP_Profile']], on=['VineID','Year'], how='left')
base = base.merge(mds_prof[['VineID','Year','MDS_N2_Profile']], on=['VineID','Year'], how='left')
base = base.merge(final_firm[['VineID','Year','Firmness']], on=['VineID','Year'], how='left')
base = base.merge(yld, on=['VineID','Year'], how='left')
base = base.merge(lastHC.rename(columns={'HC':'HealthyPct'}), on=['VineID','Year'], how='left')
base = base.merge(lastSev.rename(columns={'Sev':'Severity'}), on=['VineID','Year'], how='left')
base = base[base['Treatment']!='Green']
base.to_csv(os.path.join(OUT, 'merged_vine_season.csv'), index=False)
print(f'Merged vine-season table: {len(base)} rows')

PREDICTORS = {
    '(a) SWP_profile':   ('C(SWP_Profile)',   ['SWP_Profile']),
    '(b) SWP_season_mean': ('SWP_season_mean', ['SWP_season_mean']),
    '(c) SWP_late_mean':   ('SWP_late_mean',   ['SWP_late_mean']),
    '(d) CI_Psi_stem':     ('CI_Psi_stem',     ['CI_Psi_stem']),
    '(e) Treatment':       ('C(Treatment)',    ['Treatment']),
    '(f) MDS_N2_profile':  ('C(MDS_N2_Profile)', ['MDS_N2_Profile']),
}
OUTCOMES = ['Firmness','BerryWeight','HealthyPct','Severity']

rows = []
for outcome in OUTCOMES:
    # Baseline: Year-only model
    try:
        m0 = smf.ols(f'{outcome} ~ C(Year)', data=base.dropna(subset=[outcome, 'Year'])).fit()
        base_r2 = m0.rsquared_adj; base_aic = m0.aic; base_n = int(m0.nobs)
    except Exception:
        base_r2 = base_aic = base_n = np.nan
    rows.append({'outcome':outcome,'predictor':'Year only (baseline)','n':base_n,
                 'adj_R2':round(base_r2,3),'AIC':round(base_aic,2),'delta_R2':0,'delta_AIC':0})
    for pname, (term, needed) in PREDICTORS.items():
        sub = base.dropna(subset=[outcome, 'Year'] + needed)
        if len(sub) < 10:
            rows.append({'outcome':outcome,'predictor':pname,'n':len(sub),
                         'adj_R2':np.nan,'AIC':np.nan,'delta_R2':np.nan,'delta_AIC':np.nan})
            continue
        try:
            m = smf.ols(f'{outcome} ~ {term} + C(Year)', data=sub).fit()
            rows.append({'outcome':outcome,'predictor':pname,'n':int(m.nobs),
                         'adj_R2':round(m.rsquared_adj,3),'AIC':round(m.aic,2),
                         'delta_R2':round(m.rsquared_adj - base_r2,3),
                         'delta_AIC':round(m.aic - base_aic,2)})
        except Exception as e:
            rows.append({'outcome':outcome,'predictor':pname,'n':len(sub),
                         'adj_R2':np.nan,'AIC':np.nan,'delta_R2':np.nan,'delta_AIC':np.nan,
                         'error':str(e)[:60]})
tbl = pd.DataFrame(rows)
tbl.to_csv(os.path.join(OUT, 'benchmark_adj_R2_AIC.csv'), index=False)
print('\nAdj-R² / AIC benchmark:')
print(tbl.to_string(index=False))

md = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
with open(md, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Round-2 follow-up — Task 7: variance benchmark (what do profiles add?)\n\n')
    f.write('For each outcome, `y ~ predictor + C(Year)` (OLS). Adjusted R² and AIC are reported; baseline is `y ~ C(Year)` alone. ΔR² and ΔAIC compare each predictor to baseline (positive ΔR² = improvement, negative ΔAIC = improvement).\n\n')
    f.write('Predictors: (a) SWP profile (k=3 categorical), (b) seasonal mean SWP, (c) late-season mean SWP (weeks 11–15), (d) cumulative inverse SWP (CIΨstem, Kushwaha et al. 2026 §2.2 — trapezoidal integration of −SWP over days), (e) irrigation treatment (categorical), (f) MDS-N2 profile (k=3 categorical).\n\n')
    f.write(tbl.to_markdown(index=False) + '\n\n')
    f.write('### Interpretation\n\n')
    for outcome in OUTCOMES:
        sub = tbl[(tbl['outcome']==outcome) & (tbl['predictor']!='Year only (baseline)')].dropna(subset=['adj_R2'])
        if len(sub)==0: continue
        best_r2 = sub.sort_values('adj_R2', ascending=False).iloc[0]
        f.write(f'- **{outcome}**: best predictor by adj R² = `{best_r2["predictor"]}` (adj R² = {best_r2["adj_R2"]:.3f}, ΔR² = {best_r2["delta_R2"]:+.3f}, ΔAIC = {best_r2["delta_AIC"]:+.2f}).\n')
    f.write('\n')

print(f'\nAppended to {md}')
