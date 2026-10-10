"""Regenerate all cluster plots from clustering_allyears.ipynb and save to plots/clustering_allyears/.

Includes:
- CH index vs k for SWP / SC / Firmness (highlighting chosen k)
- FCM cluster centroid plot per target
- Mean +/- SE per cluster curves per target
- Cluster x cracking (HealthyClusters%, SeverityIndex) boxplots for SWP k=3, SC k=3, Firmness k=3
- NEW: Cluster x Firmness-value boxplots for SWP k=3 and SC k=3
  (same treatment as cracking, but using end-of-season firmness measurement per tree-season)

Skips SWP k=2 / k=4 plots per user request.
"""

import os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from numpy.linalg import norm
import skfuzzy as fuzz
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score
from scipy.stats import f_oneway, kruskal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB   = os.path.join(ROOT, "data", "WP3_DataBase_2025.xlsx")
YALL = os.path.join(ROOT, "data", "Yearly_all.xlsx")
OUT  = os.path.join(ROOT, "plots", "clustering")
os.makedirs(OUT, exist_ok=True)

# ── Helpers copied from clustering_allyears.ipynb ────────────────────────
def parse_mixed_date(s):
    if pd.isnull(s) or str(s).strip() in ('', 'nan', 'NaT'):
        return pd.NaT
    parts = str(s).strip().split('.')
    if len(parts) != 3:
        return pd.to_datetime(s, errors='coerce')
    day, month, year = parts
    if len(year) == 2: year = '20' + year
    try:
        return pd.to_datetime(f"{int(day):02d}.{int(month):02d}.{year}", format='%d.%m.%Y')
    except Exception:
        return pd.NaT

def clean_treeid(t):
    if pd.isnull(t): return None
    c = str(t).strip().lower().replace(' ', '')
    c = re.sub(r'[_-](e|w)$', '', c)
    return c.capitalize()

WEEK_MAP = {
    '2023-05-10':2,'2023-05-24':3,'2023-05-31':4,'2023-06-11':5,'2023-06-19':6,
    '2023-07-05':7,'2023-07-16':8,'2023-07-26':9,'2023-08-06':10,'2023-08-17':11,
    '2023-08-27':12,'2023-09-07':13,'2023-09-26':14,
    '2024-05-02':1,'2024-05-15':2,'2024-05-26':3,'2024-06-06':4,'2024-06-17':5,
    '2024-06-25':6,'2024-07-08':7,'2024-07-18':8,'2024-07-28':9,'2024-08-08':10,
    '2024-08-20':11,'2024-08-26':12,'2024-09-05':13,'2024-09-15':14,'2024-09-30':15,
    '2025-04-28':1,'2025-05-08':2,'2025-05-19':3,'2025-05-29':4,'2025-06-22':6,
    '2025-07-02':7,'2025-07-14':8,'2025-07-23':9,'2025-08-05':10,'2025-08-17':11,
    '2025-08-26':12,'2025-09-07':13,'2025-09-16':14,'2025-09-29':15,
}

def build_weekly_matrix(monthly_raw, value_col):
    df = monthly_raw.copy()
    df['TreeID_season'] = df['TreeID_clean'].astype(str) + '_' + df['Study year'].astype(int).astype(str)
    df['Week'] = df['Flight date'].dt.strftime('%Y-%m-%d').map(WEEK_MAP).astype('Int64')
    weekly = df.groupby(['TreeID_season','Week'], as_index=False)[value_col].mean()
    mat = weekly.pivot(index='TreeID_season', columns='Week', values=value_col)
    return mat.reindex(columns=list(range(1,16))).sort_index()

# ── Load monthly ─────────────────────────────────────────────────────────
monthly_raw = pd.read_excel(DB, sheet_name=" Field Monthly measurements")
monthly_raw.columns = monthly_raw.columns.str.strip()
monthly_raw['TreeID_clean'] = monthly_raw['TreeID'].apply(clean_treeid)
monthly_raw['Flight date']  = monthly_raw['Flight date'].apply(parse_mixed_date)

# ── Core clustering pipeline that also produces plots ────────────────────
def prep_matrix(matrix, exclude_green=True):
    mat = matrix.copy()
    if exclude_green:
        mat = mat[~mat.index.astype(str).str.startswith('Green')]
    mat = mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
    mean_curve = mat.mean(axis=0)
    d = mat.apply(lambda r: norm(r.values - mean_curve.values), axis=1)
    Q1, Q3 = d.quantile(.25), d.quantile(.75); IQR = Q3-Q1
    return mat[d <= Q3 + IQR]

def ch_curve(mat_filtered, label, chosen_k, fname):
    X = mat_filtered.values
    max_k = min(11, len(X))
    ks = list(range(2, max_k))
    scores = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        scores.append(calinski_harabasz_score(X, km.fit_predict(X)))
    best_k = ks[int(np.argmax(scores))]
    plt.figure(figsize=(7,4))
    plt.plot(ks, scores, marker='o', color='steelblue')
    plt.axvline(chosen_k, color='red', ls='--', lw=1.5,
                label=f'Chosen k = {chosen_k}')
    plt.axvline(best_k, color='green', ls=':', lw=1.5,
                label=f'CH-optimal k = {best_k}')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Calinski-Harabasz score')
    plt.title(f'{label} - CH index vs k   (chosen k={chosen_k}, CH-optimal k={best_k})')
    plt.grid(True, alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=200, bbox_inches='tight')
    plt.close()
    print('saved', fname, f' chosen={chosen_k}  CH-optimal={best_k}')
    return best_k

def fit_fcm(mat_filtered, n_clusters):
    cntr, u, *_ = fuzz.cluster.cmeans(mat_filtered.T.values, c=n_clusters, m=2,
                                       error=0.005, maxiter=1000, init=None, seed=42)
    labels = np.argmax(u.T, axis=1)
    out = mat_filtered.copy()
    out['Cluster'] = labels
    return out, cntr

def centroid_plot(cntr, cols, label, k, fname):
    plt.figure(figsize=(10,5))
    for i in range(cntr.shape[0]):
        plt.plot(cols, cntr[i], lw=2, marker='o', label=f'Cluster {i}')
    plt.xlabel('Week'); plt.ylabel(label)
    plt.title(f'{label} - FCM cluster centroids (k={k}, all years)')
    plt.grid(True, alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=200, bbox_inches='tight'); plt.close()
    print('saved', fname)

def mean_se_plot(clustered, value_label, k, fname):
    data_cols = [c for c in clustered.columns if isinstance(c,(int,np.integer))]
    melted = (clustered.reset_index()
              .melt(id_vars=['TreeID_season','Cluster'], value_vars=data_cols,
                    var_name='Week', value_name=value_label))
    melted['Week'] = melted['Week'].astype(int)
    summary = (melted.groupby(['Cluster','Week'])
               .agg(mean=(value_label,'mean'),
                    se=(value_label, lambda x: x.std(ddof=1)/np.sqrt(len(x))))
               .reset_index())
    plt.figure(figsize=(10,5))
    sns.set(style='whitegrid')
    for c in sorted(summary['Cluster'].unique()):
        d = summary[summary['Cluster']==c]
        plt.plot(d['Week'], d['mean'], lw=2, marker='o', label=f'Cluster {c}')
        plt.fill_between(d['Week'], d['mean']-d['se'], d['mean']+d['se'], alpha=.2)
    plt.xlabel('Week'); plt.ylabel(f'Mean {value_label} ± SE')
    plt.title(f'{value_label} - mean seasonal curves per cluster (k={k}, all years)')
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=200, bbox_inches='tight'); plt.close()
    print('saved', fname)

# ── Build SWP, SC, Firmness clusterings ──────────────────────────────────
# SWP
swp_matrix = build_weekly_matrix(monthly_raw, 'SWP')
swp_filt   = prep_matrix(swp_matrix)
ch_curve(swp_filt, 'SWP', chosen_k=3, fname='ch_index_SWP.png')
swp_cl, swp_cntr = fit_fcm(swp_filt, 3)
centroid_plot(swp_cntr, swp_filt.columns.tolist(), 'SWP (MPa)', 3, 'centroids_SWP_k3.png')
mean_se_plot(swp_cl, 'SWP (MPa)', 3, 'mean_se_SWP_k3.png')

# SC — restrict to weeks 5-14 as in notebook
sc_matrix = build_weekly_matrix(monthly_raw, 'Stotmatal CondUctance')
sc_matrix_mid = sc_matrix[[5,6,7,8,9,10,11,12,13,14]]
sc_filt = prep_matrix(sc_matrix_mid)
ch_curve(sc_filt, 'Stomatal Conductance', chosen_k=3, fname='ch_index_SC.png')
sc_cl, sc_cntr = fit_fcm(sc_filt, 3)
centroid_plot(sc_cntr, sc_filt.columns.tolist(), 'Stomatal Conductance', 3, 'centroids_SC_k3.png')
mean_se_plot(sc_cl, 'Stomatal Conductance', 3, 'mean_se_SC_k3.png')

# Firmness — restrict to weeks 11-14 as in notebook
firm_matrix = build_weekly_matrix(monthly_raw, 'Firmness (N)')
firm_matrix_late = firm_matrix[[11,12,13,14]]
firm_filt = prep_matrix(firm_matrix_late)
ch_curve(firm_filt, 'Firmness', chosen_k=3, fname='ch_index_Firmness.png')
firm_cl, firm_cntr = fit_fcm(firm_filt, 3)
centroid_plot(firm_cntr, firm_filt.columns.tolist(), 'Firmness (N)', 3, 'centroids_Firmness_k3.png')
mean_se_plot(firm_cl, 'Firmness (N)', 3, 'mean_se_Firmness_k3.png')

# ── Cracking merge (same 'last non-null per tree' logic as notebook) ─────
def melt_cracking(df, year, val_col):
    df = df.copy(); df.columns = df.columns.astype(str).str.strip()
    df = df.rename(columns={'TreeID':'TreeID_raw'})
    df = df.drop(columns=[c for c in df.columns if 'year of planting' in c.lower()], errors='ignore')
    id_vars = [c for c in df.columns if c.lower() in ('treeid_raw','treatment')]
    value_vars = [c for c in df.columns if c not in id_vars]
    m = df.melt(id_vars=id_vars, value_vars=value_vars, var_name='Date', value_name=val_col)
    m['Date'] = pd.to_datetime(m['Date'], dayfirst=True, errors='coerce')
    m['TreeID_norm'] = (m['TreeID_raw'].astype(str).str.strip().str.lower()
                        .str.replace(r'[_\-](e|w)$', '', regex=True))
    m['Study year'] = year
    return m

hc_long = pd.concat([melt_cracking(pd.read_excel(YALL, s), y, 'HealthyClusters')
                     for s, y in [('HC_2023',2023),('HC_2024',2024),('HC_2025',2025)]], ignore_index=True)
sev_long = pd.concat([melt_cracking(pd.read_excel(YALL, s), y, 'SeverityIndex')
                      for s, y in [('Sev_2023',2023),('Sev_2024',2024),('Sev_2025',2025)]], ignore_index=True)

latest_hc  = (hc_long.dropna(subset=['HealthyClusters']).sort_values(['TreeID_norm','Date'])
              .groupby(['TreeID_norm','Study year'], as_index=False).tail(1)
              .rename(columns={'HealthyClusters':'FinalHealthyClusters'}))
latest_sev = (sev_long.dropna(subset=['SeverityIndex']).sort_values(['TreeID_norm','Date'])
              .groupby(['TreeID_norm','Study year'], as_index=False).tail(1)
              .rename(columns={'SeverityIndex':'FinalSeverityIndex'}))

# ── End-of-season Firmness per tree (last non-null monthly measurement) ──
firm_long = (monthly_raw[['TreeID_clean','Study year','Flight date','Firmness (N)']]
             .dropna(subset=['Firmness (N)','TreeID_clean','Study year']).copy())
firm_long['Study year'] = firm_long['Study year'].astype(int)
firm_long['TreeID_norm'] = firm_long['TreeID_clean'].astype(str).str.lower()
final_firm = (firm_long.sort_values(['TreeID_norm','Study year','Flight date'])
              .groupby(['TreeID_norm','Study year'], as_index=False).tail(1)
              .rename(columns={'Firmness (N)':'FinalFirmness'})[['TreeID_norm','Study year','FinalFirmness']])
print(f'End-of-season firmness records: {len(final_firm)}')

# ── Boxplot helper: cluster x outcome  ───────────────────────────────────
def outcome_boxplot(clustered, base_df, val_col, metric_label, framework, fname):
    d = clustered.reset_index()[['TreeID_season','Cluster']].copy()
    parts = d['TreeID_season'].str.rsplit('_', n=1, expand=True)
    d['TreeID_norm'] = parts[0].str.lower()
    d['Study year']  = parts[1].astype(int)
    merged = pd.merge(base_df, d[['TreeID_norm','Study year','Cluster']],
                      on=['TreeID_norm','Study year'], how='inner').dropna(subset=[val_col])
    n = len(merged)
    if n < 4:
        print(f'skip {fname}: n={n}'); return
    groups = [g[val_col].values for _, g in merged.groupby('Cluster')]
    f, p_a = f_oneway(*groups); h, p_k = kruskal(*groups)
    plt.figure(figsize=(8,5))
    sns.boxplot(data=merged, x='Cluster', y=val_col, palette='Set2',
                order=sorted(merged['Cluster'].unique()))
    sns.stripplot(data=merged, x='Cluster', y=val_col,
                  order=sorted(merged['Cluster'].unique()),
                  color='black', size=3, alpha=.5, jitter=.2)
    plt.title(f'{framework}  x  {metric_label}\n'
              f'n={n}   ANOVA p={p_a:.4f}   KW p={p_k:.4f}')
    plt.xlabel(f'{framework} Cluster'); plt.ylabel(metric_label)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=200, bbox_inches='tight'); plt.close()
    print('saved', fname, f' n={n} p_ANOVA={p_a:.4f}')

# Cluster x cracking (SWP k=3, SC k=3, Firmness k=3)
for cl, lbl, tag in [(swp_cl,'SWP (k=3)','SWP_k3'),
                     (sc_cl,'SC (k=3)','SC_k3'),
                     (firm_cl,'Firmness (k=3)','Firmness_k3')]:
    outcome_boxplot(cl, latest_hc,  'FinalHealthyClusters', 'Healthy Clusters (%)',
                    lbl, f'crack_healthy_{tag}.png')
    outcome_boxplot(cl, latest_sev, 'FinalSeverityIndex',   'Severity Index',
                    lbl, f'crack_severity_{tag}.png')

# NEW: Cluster x Firmness (SWP k=3, SC k=3)
for cl, lbl, tag in [(swp_cl,'SWP (k=3)','SWP_k3'),
                     (sc_cl,'SC (k=3)','SC_k3')]:
    outcome_boxplot(cl, final_firm, 'FinalFirmness', 'End-of-season Firmness (N)',
                    lbl, f'firmness_by_{tag}.png')

print('\nAll done. Output folder:', OUT)
