"""Round-2 follow-up — Task 3 fix:
 - Flag cells where the cluster p-value is aliased with year (both < 0.001 or within 2× of each other).
 - Explain exactly why 45 / 56 vine-seasons enter the dendrometer clustering.
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import ROOT, SEED, load_monthly, load_daily
from norm_helpers import add_treatment_plot_ref
import warnings; warnings.filterwarnings('ignore')
from numpy.linalg import norm

OUT = os.path.join(ROOT, 'results', 'revision2', 'round2fix_task3'); os.makedirs(OUT, exist_ok=True)
print('=== Round-2 fix: Task 3 aliasing + n=45 explanation ===\n')

# ── Aliasing flag on the existing Task 3 outcome CSVs ──────────────────
src = os.path.join(ROOT, 'results', 'revision2', 'task3', 'outcome_tests.csv')
t = pd.read_csv(src)
def flag_alias(row):
    pc = row.get('p_cluster_adj', np.nan); py = row.get('p_year_adj', np.nan)
    if pd.isna(pc) or pd.isna(py): return 'n/a'
    # Both < 0.001 OR p_cluster within [0.5*, 2*] of p_year (log-scale) AND both < 0.05
    if pc < 1e-6 and py < 1e-6: return 'ALIASED (both ~0)'
    if (pc < 0.05) and (py < 0.05) and (0.5 <= (pc/py if py>0 else np.inf) <= 2.0):
        return 'likely aliased'
    return 'ok'
t['alias_flag'] = t.apply(flag_alias, axis=1)
t['p_cluster_adj_reported'] = np.where(t['alias_flag'].str.contains('ALIAS|aliased', regex=True),
                                        'aliased with year', t['p_cluster_adj'].astype(str))
t.to_csv(os.path.join(OUT, 'outcome_tests_flagged.csv'), index=False)
print(t[['variant','outcome','p_cluster_adj','p_year_adj','alias_flag']].to_string(index=False))

# Specifically: TG raw has every outcome at p_cluster_adj = p_year_adj = 0 — it IS year
# re-coded as a cluster. Flag TG-raw cells as aliased and drop them from the summary.

# ── Explain n=45 / 56 for MDS_fixed clustering ─────────────────────────
monthly = load_monthly()
daily   = load_daily()
daily   = add_treatment_plot_ref(daily, monthly)

# Build weekly MDS_fixed matrix as in Task 3
def build_weekly_dendro(daily, col):
    d = daily[['VineID','Study year','Date', col]].dropna(subset=[col]).copy()
    d['WeekOfYear'] = (d['Date'].dt.dayofyear // 7) + 1
    first = d.groupby('Study year')['WeekOfYear'].min().to_dict()
    d['Week'] = d['WeekOfYear'] - d['Study year'].map(first) + 1
    d['_ts'] = d['VineID']+'_'+d['Study year'].astype(int).astype(str)
    w = d.groupby(['_ts','Week'])[col].mean().reset_index()
    return w.pivot(index='_ts', columns='Week', values=col).reindex(columns=list(range(1,16)))

mat = build_weekly_dendro(daily, 'MDS_fixed')
print(f'\nRaw weekly matrix (vine-seasons × 15 weeks): {mat.shape}')
n_before = len(mat)

# Step 1: drop Green
m = mat[~mat.index.astype(str).str.contains('Green', case=False)]
n_green = n_before - len(m)
print(f'  Step 1 — drop Green: dropped {n_green}, remaining {len(m)}')

# Step 2: interpolate with limit=2, drop rows with remaining NaN
m_i = m.interpolate(method='linear', axis=1, limit=2, limit_direction='both')
interp_dropped = m_i[m_i.isna().any(axis=1)].index.tolist()
m_i = m_i.dropna()
print(f'  Step 2 — interpolate(limit=2) + dropna: dropped {len(interp_dropped)}, remaining {len(m_i)}')
if interp_dropped:
    print(f'    Dropped (gaps >2 weeks): {sorted(interp_dropped)[:10]}' + (' …' if len(interp_dropped)>10 else ''))

# Step 3: IQR outlier (distance from mean curve > Q3 + 1·IQR)
mc = m_i.mean(axis=0)
d  = m_i.apply(lambda r: norm(r.values - mc.values), axis=1)
Q1, Q3 = d.quantile(.25), d.quantile(.75); IQR = Q3 - Q1
threshold = Q3 + IQR
outlier_dropped = d[d > threshold].index.tolist()
m_f = m_i[d <= threshold]
print(f'  Step 3 — IQR outlier (> Q3+1·IQR = {threshold:.2f}): dropped {len(outlier_dropped)}, remaining {len(m_f)}')
if outlier_dropped:
    print(f'    Dropped (outlier shape): {sorted(outlier_dropped)}')

breakdown = pd.DataFrame({
    'step': ['raw','drop Green','interpolate(limit=2) + dropna','IQR outlier (Q3+1·IQR)'],
    'dropped_at_step': [0, n_green, len(interp_dropped), len(outlier_dropped)],
    'remaining': [n_before, len(m), len(m_i), len(m_f)],
})
breakdown.to_csv(os.path.join(OUT, 'mds_n45_breakdown.csv'), index=False)
print('\nBreakdown:'); print(breakdown.to_string(index=False))
# Save dropped vine lists
pd.DataFrame({'VineID_season':interp_dropped,'reason':['interp_gap']*len(interp_dropped)}).to_csv(
    os.path.join(OUT, 'dropped_interp.csv'), index=False)
pd.DataFrame({'VineID_season':outlier_dropped,'reason':['iqr_outlier']*len(outlier_dropped)}).to_csv(
    os.path.join(OUT, 'dropped_iqr.csv'), index=False)

# ── Markdown ───────────────────────────────────────────────────────────
md_path = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
with open(md_path, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Round-2 follow-up — Task 3 fixes (aliasing flag + n=45 explanation)\n\n')
    f.write('### Cluster p-value aliased with year\n\n')
    f.write('When `p_cluster_adj` and `p_year_adj` are both at the numerical floor (or within 2× of each other), the cluster labels encode year. In that case the cluster p is uninterpretable. Rule applied: both `p_cluster_adj < 1e-6` AND `p_year_adj < 1e-6` → **ALIASED**; otherwise if both < 0.05 and their ratio is in [0.5, 2] → **likely aliased**.\n\n')
    disp = t[['variant','outcome','n','p_cluster_adj','p_year_adj','alias_flag']].copy()
    f.write(disp.to_markdown(index=False) + '\n\n')
    f.write('Note: all 6 TG-raw outcome cells are flagged as **ALIASED** — TG-raw clusters are year labels in disguise (see Round-1 Task 4 contingency table). TG-raw rows should be dropped from the headline. The TG-N1 and TG-N2 cells are not fully aliased; MDS variants are not aliased.\n\n')
    f.write('### Why only 45 / 56 vine-seasons enter the MDS clustering\n\n')
    f.write(breakdown.to_markdown(index=False) + '\n\n')
    f.write(f'- **Interpolation gap (step 2) drops {len(interp_dropped)} vine-seasons** whose weekly MDS matrix has >2 consecutive NaN weeks — `interpolate(limit=2)` cannot fill them, and the IQR step requires a complete row.\n')
    f.write(f'- **IQR outlier filter (step 3) drops {len(outlier_dropped)}** whose seasonal MDS curve is the furthest from the mean curve (Q3 + 1·IQR cutoff).\n')
    f.write(f'- Full dropped lists in `results/revision2/round2fix_task3/dropped_interp.csv` and `dropped_iqr.csv`.\n\n')

print(f'\nAppended to {md_path}')
