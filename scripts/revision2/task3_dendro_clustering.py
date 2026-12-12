"""Task 3 — Dendrometer (TG / MDS) clustering on all vines, + joint SWP+dendro clustering.

- Build weekly trajectories (weeks 1-15) for TG and MDS, with N1 (vs reference vines)
  and N2 (plot-year z-score) normalizations.
- Cluster with FCM m=2, k=3 (comparable to SWP). Also report CH / FPC / Xie-Beni for k=2..6.
- For each solution: ARI vs SWP clusters, ARI vs SC clusters, contingency tables,
  outcome tests (healthy %, severity, end-firmness, berry weight, total yield, clusters/vine)
  with C(Year) as covariate.
- Joint clustering: z-score SWP weekly + dendrometer weekly, concatenate, FCM k=3.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from numpy.linalg import norm
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score
import statsmodels.api as sm
import statsmodels.formula.api as smf
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import (ROOT, SEED, load_monthly, load_daily, load_cracking, load_yearly_info,
                      build_weekly_matrix, run_fcm, plot_for_year)
import warnings; warnings.filterwarnings('ignore')

OUT_R = os.path.join(ROOT, 'results', 'revision2', 'task3'); os.makedirs(OUT_R, exist_ok=True)
OUT_P = os.path.join(ROOT, 'plots', 'revision2'); os.makedirs(OUT_P, exist_ok=True)

print('=== TASK 3 — dendrometer clustering ===\n')

monthly = load_monthly()
daily   = load_daily()

# Add treatment + plot + is_ref
mon_trt = monthly.rename(columns={'Treatment ':'Treatment'})
mon_trt['Treatment'] = mon_trt['Treatment'].astype(str).str.strip()
trt_map = mon_trt.groupby('VineID')['Treatment'].first().to_dict()
daily['Treatment'] = daily['VineID'].map(trt_map)
daily = daily.dropna(subset=['Treatment'])
daily = daily[daily['Treatment']!='Green'].copy()
daily['Study year'] = daily['Study year'].astype(int)
daily['Plot'] = daily['Study year'].apply(plot_for_year)
REF = {2023:['Blue','Yellow'], 2024:['Blue'], 2025:['Blue']}
daily['is_ref'] = [t in REF.get(y, []) for t, y in zip(daily['Treatment'], daily['Study year'])]

# N1 and N2 for TG and MDS (SM40 not used for clustering here — dendrometer only)
for var, kind in [('MDS_fixed','ratio'), ('TG','diff')]:
    ref = (daily[daily['is_ref']].groupby(['Plot','Study year','Date'])[var].mean()
           .rename(f'{var}_refmean').reset_index())
    daily = daily.merge(ref, on=['Plot','Study year','Date'], how='left')
    if kind == 'ratio':
        daily[f'{var}_N1'] = daily[var] / daily[f'{var}_refmean']
    else:
        daily[f'{var}_N1'] = daily[var] - daily[f'{var}_refmean']
    grp = daily.groupby(['Plot','Study year'])[var]
    daily[f'{var}_N2'] = (daily[var] - grp.transform('mean')) / grp.transform('std')

# ── Weekly matrix (weeks 1-15) aligned to each season's first-data week ─
def build_weekly_dendro(daily, col):
    d = daily[['VineID','Study year','Date', col]].dropna(subset=[col]).copy()
    d['WeekOfYear'] = (d['Date'].dt.dayofyear // 7) + 1
    first = d.groupby('Study year')['WeekOfYear'].min().to_dict()
    d['Week'] = d['WeekOfYear'] - d['Study year'].map(first) + 1
    d['_ts'] = d['VineID']+'_'+d['Study year'].astype(int).astype(str)
    w = d.groupby(['_ts','Week'])[col].mean().reset_index()
    mat = w.pivot(index='_ts', columns='Week', values=col).reindex(columns=list(range(1,16)))
    return mat.sort_index()

VARIANTS = ['MDS_fixed','MDS_fixed_N1','MDS_fixed_N2','TG','TG_N1','TG_N2']
matrices = {v: build_weekly_dendro(daily, v) for v in VARIANTS}
print('Raw matrix shapes (vine-seasons × 15 weeks):')
for v, m in matrices.items(): print(f'  {v:14s} {m.shape}')

# ── k selection indices for each variant ───────────────────────────────
def xie_beni(X, cntr, u, m=2.0):
    k = u.shape[0]; n = u.shape[1]
    num = 0.0
    for i in range(k):
        diffs = X - cntr[i]
        num += np.sum((u[i]**m) * np.sum(diffs*diffs, axis=1))
    sep = np.inf
    for i in range(k):
        for j in range(i+1, k):
            dij = np.sum((cntr[i]-cntr[j])**2)
            if dij < sep: sep = dij
    return num / (n * sep) if sep > 0 else np.nan

def indices(mat_filt):
    X = mat_filt.values
    rows = []
    for k in range(2, min(7, len(X))):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X)
        ch = calinski_harabasz_score(X, km.labels_)
        cntr, u, *_, fpc = fuzz.cluster.cmeans(mat_filt.T.values, c=k, m=2, error=0.005,
                                                maxiter=1000, init=None, seed=SEED)
        xb = xie_beni(X, cntr, u)
        rows.append({'k':k,'CH':round(ch,2),'FPC':round(fpc,3),'XB':round(xb,3)})
    return pd.DataFrame(rows)

def prep_filt(mat):
    m = mat[~mat.index.astype(str).str.contains('Green', case=False)]
    m = m.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
    mc = m.mean(axis=0); d = m.apply(lambda r: norm(r.values-mc.values), axis=1)
    Q1,Q3 = d.quantile(.25), d.quantile(.75); IQR = Q3-Q1
    return m[d <= Q3+IQR]

def cluster_k3(mat):
    mf = prep_filt(mat)
    cntr, u, *_ = fuzz.cluster.cmeans(mf.T.values, c=3, m=2, error=0.005,
                                       maxiter=1000, init=None, seed=SEED)
    out = pd.DataFrame({'Cluster': np.argmax(u.T, axis=1)}, index=mf.index)
    return out, cntr, mf

# Build all k=3 cluster assignments + k-selection tables
k_tables = {}
cluster_results = {}
for v in VARIANTS:
    mat = matrices[v]
    mf = prep_filt(mat)
    if len(mf) < 10:
        print(f'  [{v}] too few rows after filtering ({len(mf)}), skipping'); continue
    k_tables[v] = indices(mf)
    out, cntr, _ = cluster_k3(mat)
    out = out.reset_index().rename(columns={'_ts':'VineID_season'})
    parts = out['VineID_season'].str.rsplit('_', n=1, expand=True)
    out['VineID'] = parts[0]; out['Year'] = parts[1].astype(int)
    cluster_results[v] = out
    out.to_csv(os.path.join(OUT_R, f'clusters_k3_{v}.csv'), index=False)
    print(f'  [{v}] n={len(out)} clustered')

# SWP and SC reference clusters
swp_out, *_ = run_fcm(build_weekly_matrix(monthly,'SWP'), 3, week_cols=list(range(1,16)))
swp_df = swp_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season','Cluster':'SWP'})
sc_out,  *_ = run_fcm(build_weekly_matrix(monthly,'Stotmatal CondUctance'), 3,
                      week_cols=[5,6,7,8,9,10,11,12,13,14])
sc_df = sc_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season','Cluster':'SC'})

# ── ARI, contingency ───────────────────────────────────────────────────
ari_rows = []
for v, out in cluster_results.items():
    merged_s = pd.merge(out[['VineID_season','Cluster']].rename(columns={'Cluster':'Dendro'}),
                        swp_df, on='VineID_season', how='inner')
    merged_c = pd.merge(out[['VineID_season','Cluster']].rename(columns={'Cluster':'Dendro'}),
                        sc_df,  on='VineID_season', how='inner')
    ari_s = adjusted_rand_score(merged_s['Dendro'], merged_s['SWP']) if len(merged_s) else np.nan
    ari_c = adjusted_rand_score(merged_c['Dendro'], merged_c['SC'])  if len(merged_c) else np.nan
    ari_rows.append({'variant':v,'n_vs_SWP':len(merged_s),'ARI_vs_SWP':round(ari_s,3),
                     'n_vs_SC':len(merged_c),'ARI_vs_SC':round(ari_c,3)})
ari_tbl = pd.DataFrame(ari_rows)
print('\nARI vs SWP and SC (k=3 dendrometer clusters):')
print(ari_tbl.to_string(index=False))
ari_tbl.to_csv(os.path.join(OUT_R, 'ari_vs_swp_sc.csv'), index=False)

# Contingency table: best dendrometer variant vs SWP
best_v = ari_tbl.sort_values('ARI_vs_SWP', ascending=False).iloc[0]['variant']
best_merge = pd.merge(cluster_results[best_v][['VineID_season','Cluster']].rename(columns={'Cluster':'Dendro'}),
                      swp_df, on='VineID_season', how='inner')
best_cont = pd.crosstab(best_merge['Dendro'], best_merge['SWP'])
print(f'\nContingency table for best variant ({best_v}) vs SWP:')
print(best_cont.to_string())
best_cont.to_csv(os.path.join(OUT_R, 'contingency_best_vs_SWP.csv'))

# Treatment × Year contingency for best variant
cr_best = cluster_results[best_v].copy()
cr_best['Treatment'] = cr_best['VineID'].map(trt_map)
cont_ty = pd.crosstab([cr_best['Year'], cr_best['Treatment']], cr_best['Cluster'], margins=True)
cont_ty.to_csv(os.path.join(OUT_R, 'contingency_treatment_year_best.csv'))

# ── Outcome tests with C(Year) as covariate ────────────────────────────
lastHC, lastSev = load_cracking()
firm_long = (monthly[['VineID','Study year','Flight date','Firmness (N)']]
             .dropna(subset=['Firmness (N)','VineID','Study year']))
final_firm = (firm_long.sort_values(['VineID','Study year','Flight date'])
              .groupby(['VineID','Study year'], as_index=False).tail(1)
              .rename(columns={'Firmness (N)':'FinalFirmness','Study year':'Year'}))
yld = load_yearly_info()[['VineID','Year','TotalWeight','BerryWeight','ClustersPerVine']]

def outcome_test(cluster_df, base, col, label, variant):
    mg = pd.merge(base, cluster_df, on=['VineID','Year']).dropna(subset=[col,'Cluster'])
    if mg['Cluster'].nunique() < 2 or len(mg) < 10:
        return {'variant':variant,'outcome':label,'n':len(mg),'p_cluster_adj':np.nan}
    mg['Cluster'] = mg['Cluster'].astype(int).astype('category')
    mg['Year']    = mg['Year'].astype(int).astype('category')
    try:
        m = smf.ols(f'{col} ~ C(Cluster) + C(Year)', data=mg).fit()
        aov = sm.stats.anova_lm(m, typ=2)
        return {'variant':variant,'outcome':label,'n':len(mg),
                'p_cluster_adj':round(aov.loc['C(Cluster)','PR(>F)'],4),
                'p_year_adj':round(aov.loc['C(Year)','PR(>F)'],4)}
    except Exception:
        return {'variant':variant,'outcome':label,'n':len(mg),'p_cluster_adj':np.nan}

outcome_rows = []
for v, out in cluster_results.items():
    cdf = out[['VineID','Year','Cluster']]
    outcome_rows.append(outcome_test(cdf, lastHC.rename(columns={'HC':'y'}),  'y','Healthy %', v))
    outcome_rows.append(outcome_test(cdf, lastSev.rename(columns={'Sev':'y'}),'y','Severity',   v))
    outcome_rows.append(outcome_test(cdf, final_firm.rename(columns={'FinalFirmness':'y'}),'y','End-firmness',v))
    outcome_rows.append(outcome_test(cdf, yld.rename(columns={'BerryWeight':'y'}),  'y','Berry Weight',v))
    outcome_rows.append(outcome_test(cdf, yld.rename(columns={'TotalWeight':'y'}),  'y','Total Weight',v))
    outcome_rows.append(outcome_test(cdf, yld.rename(columns={'ClustersPerVine':'y'}),'y','Clusters/vine',v))
out_tbl = pd.DataFrame(outcome_rows)
print('\nOutcome tests (cluster effect adjusted for year):')
print(out_tbl.to_string(index=False))
out_tbl.to_csv(os.path.join(OUT_R, 'outcome_tests.csv'), index=False)

# k-indices table (concat all variants)
all_idx = pd.concat([t.assign(variant=v) for v, t in k_tables.items()], ignore_index=True)
all_idx.to_csv(os.path.join(OUT_R, 'k_indices_all_variants.csv'), index=False)

# ── Joint SWP+dendrometer clustering (z-scored, concat, FCM k=3) ───────
# Use SWP weekly (1-15) + best dendrometer variant weekly (1-15)
print('\n─── Joint SWP + dendrometer (best variant) clustering ───')
swp_mat = build_weekly_matrix(monthly, 'SWP')
dendro_mat = matrices[best_v]
common = swp_mat.index.intersection(dendro_mat.index)
swp_mat = swp_mat.loc[common]; dendro_mat = dendro_mat.loc[common]
swp_mat = swp_mat[~swp_mat.index.astype(str).str.contains('Green', case=False)]
dendro_mat = dendro_mat.loc[swp_mat.index]
swp_i = swp_mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both')
den_i = dendro_mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both')
kept = swp_i.dropna().index.intersection(den_i.dropna().index)
swp_i = swp_i.loc[kept]; den_i = den_i.loc[kept]
def zm(m):
    mu = m.values.mean(); sd = m.values.std(ddof=1)
    return (m - mu)/sd if sd>0 else m
combined = pd.concat([zm(swp_i).add_suffix('_SWP'), zm(den_i).add_suffix('_D')], axis=1)
mc = combined.mean(axis=0); dd = combined.apply(lambda r: norm(r.values-mc.values), axis=1)
Q1,Q3 = dd.quantile(.25), dd.quantile(.75); IQR = Q3-Q1
matc = combined[dd <= Q3+IQR]
cntr, u, *_ = fuzz.cluster.cmeans(matc.T.values, c=3, m=2, error=0.005, maxiter=1000, init=None, seed=SEED)
joint_lbl = pd.DataFrame({'Cluster':np.argmax(u.T, axis=1)}, index=matc.index)
joint_df = joint_lbl.reset_index().rename(columns={'_ts':'VineID_season'})
parts = joint_df['VineID_season'].str.rsplit('_', n=1, expand=True)
joint_df['VineID'] = parts[0]; joint_df['Year'] = parts[1].astype(int)
joint_df.to_csv(os.path.join(OUT_R, 'joint_SWP_dendro_k3.csv'), index=False)

mrg_sw = pd.merge(joint_df[['VineID_season','Cluster']].rename(columns={'Cluster':'Joint'}),
                  swp_df, on='VineID_season', how='inner')
ari_joint_swp = adjusted_rand_score(mrg_sw['Joint'], mrg_sw['SWP'])
print(f'Joint vs SWP-only: n={len(mrg_sw)}, ARI={ari_joint_swp:.3f}')

joint_out_rows = []
for base, col, lbl in [(lastHC.rename(columns={'HC':'y'}),'y','Healthy %'),
                       (lastSev.rename(columns={'Sev':'y'}),'y','Severity'),
                       (final_firm.rename(columns={'FinalFirmness':'y'}),'y','End-firmness'),
                       (yld.rename(columns={'BerryWeight':'y'}),'y','Berry Weight')]:
    joint_out_rows.append(outcome_test(joint_df[['VineID','Year','Cluster']], base, col, lbl, 'JOINT'))
joint_out_tbl = pd.DataFrame(joint_out_rows)
print('Joint cluster outcomes:'); print(joint_out_tbl.to_string(index=False))
joint_out_tbl.to_csv(os.path.join(OUT_R, 'joint_outcomes.csv'), index=False)

# ── Markdown ───────────────────────────────────────────────────────────
def _p(x):
    if pd.isna(x): return 'n/a'
    return '<0.001' if x < 0.001 else f'{x:.3f}'

md = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
with open(md, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 3 — Dendrometer clustering (MDS, TG) + joint SWP+dendrometer\n\n')
    f.write('Weekly trajectories (weeks 1–15) built with the same WEEK_MAP logic as SWP, '
            'averaged from daily values. Six variants: `{MDS, TG} × {raw, N1, N2}`.\n\n')
    f.write('### n per variant (after Green removal, interpolation limit 2, IQR outlier filter)\n\n')
    n_rows = []
    for v, out in cluster_results.items():
        n_rows.append({'variant':v,'n':len(out)})
    f.write(pd.DataFrame(n_rows).to_markdown(index=False) + '\n\n')
    f.write('### k-selection indices (k=2..6) per variant\n\n')
    f.write(all_idx.pivot_table(index=['variant','k'], values=['CH','FPC','XB']).round(3).to_markdown() + '\n\n')
    f.write('### ARI of k=3 dendrometer clusters vs SWP and SC clusters\n\n')
    f.write(ari_tbl.to_markdown(index=False) + '\n\n')
    f.write(f'**Best variant** (highest ARI vs SWP): `{best_v}` (ARI = {ari_tbl.loc[ari_tbl["variant"]==best_v,"ARI_vs_SWP"].iloc[0]}).\n\n')
    f.write(f'### Contingency: `{best_v}` clusters × SWP clusters\n\n')
    f.write(best_cont.to_markdown() + '\n\n')
    f.write('### Outcome tests (cluster effect adjusted for year, OLS type-II ANOVA)\n\n')
    disp = out_tbl.copy()
    disp['p_cluster_adj'] = disp['p_cluster_adj'].apply(_p)
    if 'p_year_adj' in disp.columns:
        disp['p_year_adj'] = disp['p_year_adj'].apply(_p)
    f.write(disp.to_markdown(index=False) + '\n\n')
    f.write('### Joint SWP + dendrometer (best variant) clustering, k=3\n\n')
    f.write(f'- Overlap n = {len(mrg_sw)}; **ARI vs SWP-only = {ari_joint_swp:.3f}**.\n\n')
    jdisp = joint_out_tbl.copy()
    jdisp['p_cluster_adj'] = jdisp['p_cluster_adj'].apply(_p)
    if 'p_year_adj' in jdisp.columns:
        jdisp['p_year_adj'] = jdisp['p_year_adj'].apply(_p)
    f.write(jdisp.to_markdown(index=False) + '\n\n')
    f.write('### Interpretation\n\n')
    f.write('If the best dendrometer ARI vs SWP is low (< 0.2), dendrometer clustering captures a different phenotype — including it in the profiling does not reproduce the SWP groups. If the joint clustering ARI is close to 1 and outcome p-values are no sharper than SWP-only, the dendrometer channel adds no information beyond SWP. All year-adjusted p-values should be read with `n` in mind — n < 40 means wide CIs.\n\n')

print(f'\nTask 3 appended to {md}')
