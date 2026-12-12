"""Task 7 — Combined SWP+SC clustering (optional).
Z-score each variable (per variable, across all vine-seasons), concatenate
weeks 5-14 of SWP and SC per vine-season, run FCM k=2..4, report indices and
agreement with SWP-only clusters (ARI), plus outcome tests."""
import os, sys
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from numpy.linalg import norm
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score
from sklearn.cluster import KMeans
from scipy.stats import f_oneway, kruskal
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT, SEED, load_monthly, build_weekly_matrix, run_fcm, load_cracking

OUT = os.path.join(ROOT, 'results', 'revision', 'task7'); os.makedirs(OUT, exist_ok=True)
monthly = load_monthly()

WEEKS = [5,6,7,8,9,10,11,12,13,14]
mat_swp = build_weekly_matrix(monthly, 'SWP')[WEEKS]
mat_sc  = build_weekly_matrix(monthly, 'Stotmatal CondUctance')[WEEKS]

# Keep only vine-seasons present in both
common = mat_swp.index.intersection(mat_sc.index)
mat_swp = mat_swp.loc[common]; mat_sc = mat_sc.loc[common]
mat_swp = mat_swp[~mat_swp.index.astype(str).str.contains('Green', case=False)]
mat_sc  = mat_sc.loc[mat_swp.index]
# Interpolate and drop
mat_swp = mat_swp.interpolate(method='linear', axis=1, limit=2, limit_direction='both')
mat_sc  = mat_sc .interpolate(method='linear', axis=1, limit=2, limit_direction='both')
kept = mat_swp.dropna().index.intersection(mat_sc.dropna().index)
mat_swp = mat_swp.loc[kept]; mat_sc = mat_sc.loc[kept]
# Z-score each variable (across vine-seasons × weeks)
def zscore_mat(m):
    mu = m.values.mean(); sd = m.values.std(ddof=1)
    return (m - mu)/sd if sd>0 else m
zSWP = zscore_mat(mat_swp); zSC = zscore_mat(mat_sc)
combined = pd.concat([zSWP.add_suffix('_SWP'), zSC.add_suffix('_SC')], axis=1)
# IQR filter
mc = combined.mean(axis=0)
d = combined.apply(lambda r: norm(r.values-mc.values), axis=1)
Q1,Q3 = d.quantile(.25), d.quantile(.75); IQR = Q3-Q1
mat = combined[d <= Q3+IQR]
print(f'Combined matrix: {mat.shape}')

# Indices for k=2..4
rows = []
for k in range(2, 5):
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(mat.values)
    ch = calinski_harabasz_score(mat.values, km.labels_)
    _, u, _, _, _, _, fpc = fuzz.cluster.cmeans(mat.T.values, c=k, m=2, error=0.005,
                                                 maxiter=1000, init=None, seed=SEED)
    rows.append({'k':k, 'CH':round(ch,2), 'FPC':round(fpc,3)})
idx = pd.DataFrame(rows)
print('Indices:'); print(idx.to_string(index=False))
k_pick = int(idx.loc[idx['CH'].idxmax(),'k'])

# Fit FCM with chosen k
cntr, u, *_ = fuzz.cluster.cmeans(mat.T.values, c=k_pick, m=2, error=0.005,
                                   maxiter=1000, init=None, seed=SEED)
lbl = np.argmax(u.T, axis=1)
comb_df = pd.DataFrame({'Cluster':lbl}, index=mat.index).reset_index().rename(columns={'_ts':'VineID_season'})
parts = comb_df['VineID_season'].str.rsplit('_', n=1, expand=True)
comb_df['VineID'] = parts[0]; comb_df['Year'] = parts[1].astype(int)

# SWP-only clusters for ARI
swp_out, *_ = run_fcm(build_weekly_matrix(monthly, 'SWP'), 3, week_cols=list(range(1,16)))
swp_df = swp_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season','Cluster':'SWP'})
mrg = pd.merge(comb_df[['VineID_season','Cluster']].rename(columns={'Cluster':'SWPSC'}),
               swp_df, on='VineID_season', how='inner')
ari = adjusted_rand_score(mrg['SWPSC'], mrg['SWP'])
print(f'ARI vs SWP-only: {ari:.3f}  (n={len(mrg)}, k={k_pick})')

# Outcome tests on combined clusters
lastHC, lastSev = load_cracking()
firm_long = (monthly[['VineID','Study year','Flight date','Firmness (N)']]
             .dropna(subset=['Firmness (N)','VineID','Study year']))
final_firm = (firm_long.sort_values(['VineID','Study year','Flight date'])
              .groupby(['VineID','Study year'], as_index=False).tail(1)
              .rename(columns={'Firmness (N)':'FinalFirmness','Study year':'Year'}))

def test_outcome(mg, col):
    groups = [g[col].values for _,g in mg.groupby('Cluster')]
    if min(len(g) for g in groups)<2 or len(groups)<2: return None
    F,pA = f_oneway(*groups); H,pK = kruskal(*groups)
    return (round(F,3), round(pA,4), round(H,3), round(pK,4), len(mg))

out_rows = []
for name, df, col in [('Healthy %', lastHC.rename(columns={'HC':'y'}),'y'),
                      ('Severity',  lastSev.rename(columns={'Sev':'y'}),'y'),
                      ('End-firmness', final_firm.rename(columns={'FinalFirmness':'y'}),'y')]:
    mg = pd.merge(df, comb_df[['VineID','Year','Cluster']], on=['VineID','Year']).dropna(subset=[col,'Cluster'])
    r = test_outcome(mg, col)
    if r: out_rows.append({'outcome':name,'n':r[4],'F':r[0],'p_ANOVA':r[1],'H':r[2],'p_KW':r[3]})

out_tbl = pd.DataFrame(out_rows)
print('Outcomes:'); print(out_tbl.to_string(index=False))

idx.to_csv(os.path.join(OUT, 'combined_indices.csv'), index=False)
out_tbl.to_csv(os.path.join(OUT, 'combined_outcomes.csv'), index=False)
pd.DataFrame({'ari_vs_SWP':[ari],'n_overlap':[len(mrg)],'k_combined':[k_pick]}).to_csv(
    os.path.join(OUT, 'combined_summary.csv'), index=False)

with open(os.path.join(ROOT, 'results', 'revision', 'REVISION_RESULTS.md'), 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 7 — Combined SWP+SC clustering\n\n')
    f.write(f'Z-scored weeks 5–14 of SWP + weeks 5–14 of SC per vine-season, concatenated to a 20-column feature vector. FCM (m=2, seed=42) over k=2..4.\n\n')
    f.write(idx.to_markdown(index=False) + '\n\n')
    f.write(f'- Chosen k = {k_pick} (max CH).\n')
    f.write(f'- **ARI vs SWP-only clusters = {ari:.3f}** (n = {len(mrg)}).\n\n')
    f.write('### Outcome tests\n\n')
    f.write(out_tbl.to_markdown(index=False) + '\n\n')
    f.write('### Interpretation\n\n')
    f.write('If the ARI vs SWP-only is close to 1 and the outcome p-values are no stronger than SWP-only (see Task 0/4), the combined clustering adds nothing. A low ARI with similar outcome signal suggests that either frame captures the stress phenotype — not that the combination is needed.\n\n')
print('Task 7 done.')
