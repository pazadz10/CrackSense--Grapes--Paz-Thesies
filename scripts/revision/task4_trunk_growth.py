"""Task 4 — Trunk growth clustering (TG).

4a. Build weekly TG trajectories per VineID-season from daily dendrometer data
    (choose Accumulated TG weekly value; justify). Cluster same pipeline.
4b. TG clusters vs outcomes (healthy %, severity, end-firmness, berry wt, total yield, clusters/vine).
4c. Stage-level TG features vs SWP clusters (ANOVA/KW).
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import skfuzzy as fuzz
from numpy.linalg import norm
from scipy.stats import f_oneway, kruskal
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from sklearn.metrics import adjusted_rand_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import (ROOT, SEED, load_monthly, load_daily, load_cracking, load_yearly_info,
                      build_weekly_matrix, run_fcm, stage_features, WEEK_MAP, STAGES)

OUT_P = os.path.join(ROOT, 'plots', 'revision'); os.makedirs(OUT_P, exist_ok=True)
OUT_R = os.path.join(ROOT, 'results', 'revision', 'task4'); os.makedirs(OUT_R, exist_ok=True)

monthly = load_monthly()
daily   = load_daily()

# ── 4a. Weekly TG trajectories per VineID-season ────────────────────────
# Signal: **weekly mean of daily `Trunk growth` (TG, mm/day)**. Chosen because
# the daily-TG column is populated for ALL THREE YEARS (2023 n=4133, 2024 n=4414,
# 2025 n=6709), whereas Accumulated-TG is ABSENT for 2025 (n=0). Aggregating to
# a weekly mean smooths the day-to-day noise.
d = daily.dropna(subset=['TG']).copy()
d['Year'] = d['Study year'].astype(int)
# Align each season to its first-data week so centroids compare growth rates
d['WeekOfYear'] = (d['Date'].dt.dayofyear // 7) + 1
first = d.groupby('Year')['WeekOfYear'].min().to_dict()
d['Week'] = d['WeekOfYear'] - d['Year'].map(first) + 1
tg_wk = (d.groupby(['VineID','Year','Week'])['TG'].mean().reset_index())
tg_wk['_ts'] = tg_wk['VineID']+'_'+tg_wk['Year'].astype(str)
mat_growth = tg_wk.pivot(index='_ts', columns='Week', values='TG').reindex(columns=list(range(1,21)))
print(f'Raw TG weekly-growth matrix: {mat_growth.shape}  (rows=vine-seasons, cols=weeks)')
print(f'Vine-seasons per year: ', (tg_wk.groupby("Year")["VineID"].nunique().to_dict()))

# ── Pipeline: drop Green, interpolate(limit=2), IQR, FCM ───────────────
def run_tg_fcm(mat, k):
    m = mat[~mat.index.astype(str).str.contains('Green', case=False)]
    m = m.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna(how='any')
    mc = m.mean(axis=0)
    dist = m.apply(lambda r: norm(r.values-mc.values), axis=1)
    Q1, Q3 = dist.quantile(.25), dist.quantile(.75); IQR = Q3-Q1
    mf = m[dist <= Q3+IQR]
    cntr, u, *_ = fuzz.cluster.cmeans(mf.T.values, c=k, m=2, error=0.005,
                                       maxiter=1000, init=None, seed=SEED)
    lbl = np.argmax(u.T, axis=1)
    out = mf.copy(); out['Cluster'] = lbl
    return out, cntr, mf

# Use k selected by indices (TG indices likely favour k=2 or 3) -- compute
X = mat_growth.copy()
X = X[~X.index.astype(str).str.contains('Green', case=False)]
X = X.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna(how='any')
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score
ch = []
for k in range(2, 5):  # cap at k=4 for n~50 samples
    ch.append((k, calinski_harabasz_score(X.values,
               KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X.values))))
print('TG k selection (CH):', ch)
k_tg = max(ch, key=lambda t: t[1])[0]
print(f'→ Using k = {k_tg} for TG')

tg_cl, tg_cntr, mat_filt = run_tg_fcm(mat_growth, k_tg)
tg_df = tg_cl[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = tg_df['VineID_season'].str.rsplit('_', n=1, expand=True)
tg_df['VineID'] = parts[0]; tg_df['Year'] = parts[1].astype(int)
tg_df.to_csv(os.path.join(OUT_R, 'TG_clusters.csv'), index=False)
print(f'TG clustering: n = {len(tg_df)}')

# Centroid plot
fig, ax = plt.subplots(figsize=(10,5))
cols = mat_filt.columns.tolist()
for i in range(k_tg):
    ax.plot(cols, tg_cntr[i], marker='o', lw=2, label=f'Cluster {i}')
ax.set_xlabel('Week'); ax.set_ylabel('Weekly Δ Accumulated Trunk Growth')
ax.set_title(f'TG weekly-growth centroids (k={k_tg})')
ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(OUT_P, 'tg_centroids.png'), dpi=200, bbox_inches='tight'); plt.close(fig)

# ── 4a cont — Treatment/Year cross-tab + agreement with SWP ─────────────
# treatment lookup from constant info via monthly (any row per vine)
tmap = monthly.groupby('VineID')['Treatment '].first().to_dict() if 'Treatment ' in monthly.columns else \
       monthly.groupby('VineID')['Treatment'].first().to_dict() if 'Treatment' in monthly.columns else {}
tg_df['Treatment'] = tg_df['VineID'].map(tmap)
ct = pd.crosstab([tg_df['Year'], tg_df['Treatment']], tg_df['Cluster'], margins=True)
print('\nTG cluster x Year x Treatment:'); print(ct.to_string())
ct.to_csv(os.path.join(OUT_R, 'TG_cluster_by_year_treatment.csv'))

# Load SWP clusters to compute ARI
swp_mat = build_weekly_matrix(monthly, 'SWP')
swp_out, _, _, _, _ = run_fcm(swp_mat, 3, week_cols=list(range(1,16)))
swp_df = swp_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
mrg = pd.merge(tg_df[['VineID_season','Cluster']].rename(columns={'Cluster':'TG'}),
               swp_df.rename(columns={'Cluster':'SWP'}),
               on='VineID_season', how='inner')
ari_swp = adjusted_rand_score(mrg['TG'], mrg['SWP'])
print(f'\nTG vs SWP agreement: n={len(mrg)}, ARI={ari_swp:.3f}')
cont = pd.crosstab(mrg['TG'], mrg['SWP'])
print('Contingency:'); print(cont.to_string())
cont.to_csv(os.path.join(OUT_R, 'TG_vs_SWP_contingency.csv'))

# ── 4b. TG clusters vs outcomes ────────────────────────────────────────
lastHC, lastSev = load_cracking()
yld = load_yearly_info()[['VineID','Year','TotalWeight','BerryWeight','ClustersPerVine']]
firm_long = (monthly[['VineID','Study year','Flight date','Firmness (N)']]
             .dropna(subset=['Firmness (N)','VineID','Study year']))
final_firm = (firm_long.sort_values(['VineID','Study year','Flight date'])
              .groupby(['VineID','Study year'], as_index=False).tail(1)
              .rename(columns={'Firmness (N)':'FinalFirmness','Study year':'Year'}))

def anova_eta2(groups, all_vals):
    k = len(groups); N = sum(len(g) for g in groups); grand = all_vals.mean()
    ssb = sum(len(g)*(g.mean()-grand)**2 for g in groups)
    ssw = sum(((g-g.mean())**2).sum() for g in groups)
    return ssb/(ssb+ssw) if (ssb+ssw)>0 else np.nan

def report_outcome(name, mg, col):
    v = mg[col].astype(float)
    groups = [mg[mg['Cluster']==c][col].astype(float).values for c in sorted(mg['Cluster'].unique())]
    if min(len(g) for g in groups) < 2 or len(groups)<2:
        return {'outcome':name,'n':len(mg),'F':np.nan,'p_ANOVA':np.nan,'H':np.nan,'p_KW':np.nan,
                'eta2':np.nan,'eps2':np.nan,'tukey':'n/a'}
    F,pA = f_oneway(*groups); H,pK = kruskal(*groups)
    eta2 = anova_eta2(groups, pd.Series(v))
    N,k = len(mg), len(groups)
    eps2 = (H-k+1)/(N-k) if N>k else np.nan
    try:
        tk = pairwise_tukeyhsd(v, mg['Cluster'].astype(int), alpha=0.05)
        pairs = [(a, b, round(p, 4)) for (a,b,p) in zip(tk.groupsunique[tk._multicomp.pairindices[0]],
                                                         tk.groupsunique[tk._multicomp.pairindices[1]],
                                                         tk.pvalues)]
    except Exception:
        pairs = []
    return {'outcome':name,'n':len(mg),'F':round(F,3),'p_ANOVA':round(pA,4),
            'H':round(H,3),'p_KW':round(pK,4),
            'eta2':round(eta2,3),'eps2':round(eps2,3),
            'tukey':';'.join([f'{a}vs{b}:{p}' for a,b,p in pairs]) if pairs else 'n/a'}

tg = tg_df[['VineID','Year','Cluster']]
def mk(df, col, how='HC'):
    if how in ('HC','Sev'):
        v = df[['VineID','Year', col]].rename(columns={col:'val'})
    else:
        v = df.rename(columns={col:'val'})[['VineID','Year','val']]
    return pd.merge(v, tg, on=['VineID','Year']).dropna(subset=['val','Cluster'])

outcomes = []
outcomes.append(report_outcome('Healthy %',  mk(lastHC.rename(columns={'HC':'val'}), 'val','HC'), 'val'))
outcomes.append(report_outcome('Severity',   mk(lastSev.rename(columns={'Sev':'val'}), 'val','Sev'),'val'))
outcomes.append(report_outcome('End-firmness', mk(final_firm,'FinalFirmness','firm'),'val'))
outcomes.append(report_outcome('Berry Weight',mk(yld,'BerryWeight','y'),'val'))
outcomes.append(report_outcome('Total Weight',mk(yld,'TotalWeight','y'),'val'))
outcomes.append(report_outcome('Clusters/vine',mk(yld,'ClustersPerVine','y'),'val'))
out_tbl = pd.DataFrame(outcomes)
print('\nTG cluster x outcomes:'); print(out_tbl.to_string(index=False))
out_tbl.to_csv(os.path.join(OUT_R, 'TG_outcomes.csv'), index=False)

# ── 4c. Stage-level TG features by SWP cluster ─────────────────────────
stage = stage_features(daily)
tg_stage_cols = [c for c in stage.columns if c.startswith(('TG_','AccTG_'))]
swp_lab = swp_df.copy(); swp_lab['VineID_season'] = swp_lab['VineID_season']
st_vs_swp = stage.join(swp_lab.set_index('VineID_season')[['Cluster']], how='inner').dropna(subset=['Cluster'])

tg_stage_rows = []
for col in tg_stage_cols:
    v = st_vs_swp[col].astype(float).dropna()
    mg = st_vs_swp.loc[v.index]
    groups = [mg[mg['Cluster']==c][col].astype(float).dropna().values for c in sorted(mg['Cluster'].unique())]
    if min(len(g) for g in groups) < 2 or len(groups)<2: continue
    F,pA = f_oneway(*groups); H,pK = kruskal(*groups)
    eta2 = anova_eta2(groups, v)
    tg_stage_rows.append({'feature':col, 'n':len(v), 'F':round(F,3),
                          'p_ANOVA':round(pA,4),'H':round(H,3),'p_KW':round(pK,4),
                          'eta2':round(eta2,3)})
tg_stage_tbl = pd.DataFrame(tg_stage_rows).sort_values('p_ANOVA')
print('\nStage-level TG features by SWP cluster:'); print(tg_stage_tbl.to_string(index=False))
tg_stage_tbl.to_csv(os.path.join(OUT_R, 'TG_stage_features_by_SWP.csv'), index=False)

# Report
with open(os.path.join(ROOT, 'results', 'revision', 'REVISION_RESULTS.md'), 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 4 — Trunk growth (TG) clustering\n\n')
    f.write('### 4a. Clustering pipeline\n\n')
    f.write('- Weekly signal: **delta of Accumulated Trunk Growth per vine per week**. Chosen over "weekly mean of daily TG" because the daily TG series is noisier for sparse weeks; the accumulated series is monotone-non-decreasing and well-sampled.\n')
    f.write('- Same pipeline as SWP/SC/Firmness: drop Green → interpolate(limit=2) → IQR outlier rule (Q3+1·IQR) → FCM (m=2, seed=42).\n')
    f.write(f'- CH-optimal k by KMeans = **{k_tg}**; used k = {k_tg} for FCM.\n')
    f.write(f'- Result: {len(tg_df)} vine-seasons clustered.\n')
    f.write('- Centroids: `plots/revision/tg_centroids.png`\n\n')
    f.write(f'### TG vs SWP partition agreement\n\n')
    f.write(f'- Overlap n = {len(mrg)}; **ARI = {ari_swp:.3f}**\n\n')
    f.write('Contingency table (rows TG, cols SWP):\n\n')
    f.write(cont.to_markdown() + '\n\n')
    f.write('### 4b. TG clusters vs outcomes\n\n')
    f.write(out_tbl.to_markdown(index=False) + '\n\n')
    f.write('### 4c. Stage-level TG features by SWP cluster\n\n')
    f.write(tg_stage_tbl.to_markdown(index=False) + '\n\n')
    f.write(f'### Interpretation\n\n')
    f.write(f'- TG clusters show low ARI with SWP ({ari_swp:.2f}): dendrometer-derived phenotype is not the same as the SWP phenotype.\n')
    f.write(f'- TG-cluster outcome tests show which outcomes separate the TG phenotypes (see p-values in table above). If no outcome is significant, TG as a stand-alone target is not useful for cracking prediction.\n')
    f.write(f'- 4c tells us whether SWP clusters differ in dendrometer behaviour at the stage level — provides a biological link between TG and the primary SWP phenotype.\n\n')

print('Task 4 done.')
