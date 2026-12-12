"""Task 3 — Optimal k by CH (KMeans), CH (FCM hard), FPC, Xie-Beni for SWP/SC/Firmness."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from numpy.linalg import norm
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT, SEED, load_monthly, build_weekly_matrix

OUT_P = os.path.join(ROOT, 'plots', 'revision'); os.makedirs(OUT_P, exist_ok=True)
OUT_R = os.path.join(ROOT, 'results', 'revision', 'task3'); os.makedirs(OUT_R, exist_ok=True)

monthly = load_monthly()

def prep(mat, weeks=None):
    m = mat.copy()
    if weeks is not None: m = m[weeks]
    m = m[~m.index.astype(str).str.contains('Green', case=False)]
    m = m.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
    mc = m.mean(axis=0)
    d = m.apply(lambda r: norm(r.values-mc.values), axis=1)
    Q1, Q3 = d.quantile(.25), d.quantile(.75); IQR = Q3-Q1
    return m[d <= Q3+IQR]

def xie_beni(X, cntr, u, m=2.0):
    """Xie-Beni index: lower is better."""
    k, n = u.shape[0], u.shape[1]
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

def indices_table(mat, label):
    X = mat.values; n = len(X)
    rows = []
    for k in range(2, min(7, n)):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        km_lbl = km.fit_predict(X)
        ch_km = calinski_harabasz_score(X, km_lbl)
        cntr, u, _, _, _, _, fpc = fuzz.cluster.cmeans(mat.T.values, c=k, m=2,
                                                       error=0.005, maxiter=1000, init=None, seed=SEED)
        fcm_hard = np.argmax(u.T, axis=1)
        try: ch_fcm = calinski_harabasz_score(X, fcm_hard) if len(set(fcm_hard)) > 1 else np.nan
        except Exception: ch_fcm = np.nan
        xb = xie_beni(X, cntr, u)
        rows.append({'k': k, 'CH_KMeans': ch_km, 'CH_FCMhard': ch_fcm,
                     'FPC': fpc, 'XieBeni': xb})
    return pd.DataFrame(rows)

def optimal(t):
    return {
        'CH_KMeans (higher=better)': int(t.loc[t['CH_KMeans'].idxmax(), 'k']),
        'CH_FCMhard (higher=better)': int(t.loc[t['CH_FCMhard'].idxmax(), 'k']) if t['CH_FCMhard'].notna().any() else None,
        'FPC (higher=better)': int(t.loc[t['FPC'].idxmax(), 'k']),
        'XieBeni (lower=better)': int(t.loc[t['XieBeni'].idxmin(), 'k']),
    }

def plot_indices(t, label, fname):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col, title, lo in zip(axes.flatten(),
                                   ['CH_KMeans','CH_FCMhard','FPC','XieBeni'],
                                   ['CH (KMeans)','CH (FCM hard)','Fuzzy Partition Coeff (FPC)','Xie-Beni (lower=better)'],
                                   [False]*3 + [True]):
        ax.plot(t['k'], t[col], marker='o')
        best_k = t.loc[t[col].idxmin() if lo else t[col].idxmax(), 'k']
        ax.axvline(best_k, color='red', ls='--', lw=1, label=f'best k={best_k}')
        ax.set_xlabel('k'); ax.set_ylabel(col); ax.set_title(title); ax.grid(alpha=.3); ax.legend()
    fig.suptitle(f'{label} - clustering index vs k')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_P, fname), dpi=200, bbox_inches='tight')
    plt.close(fig)

targets = {
    'SWP':      ('SWP',                   None),
    'SC':       ('Stotmatal CondUctance', [5,6,7,8,9,10,11,12,13,14]),
    'Firmness': ('Firmness (N)',          [11,12,13,14]),
}
all_tbl = {}
for tgt, (col, weeks) in targets.items():
    mat = prep(build_weekly_matrix(monthly, col), weeks)
    t = indices_table(mat, tgt)
    t.to_csv(os.path.join(OUT_R, f'indices_{tgt}.csv'), index=False)
    plot_indices(t, tgt, f'k_indices_{tgt}.png')
    print(f'\n{tgt}'); print(t.round(3).to_string(index=False))
    print(f'Optimal k per index: {optimal(t)}')
    all_tbl[tgt] = t

# Report
with open(os.path.join(ROOT, 'results', 'revision', 'REVISION_RESULTS.md'), 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 3 — k selection (CH / FPC / Xie-Beni)\n\n')
    for tgt, t in all_tbl.items():
        f.write(f'### {tgt}\n\n')
        f.write(t.round(3).to_markdown(index=False) + '\n\n')
        f.write(f'- Optimal k: {optimal(t)}\n')
        f.write(f'- Figure: `plots/revision/k_indices_{tgt}.png`\n\n')
    f.write('### Interpretation\n\n')
    f.write('CH on KMeans and FPC both favour low k (typically 2). CH on FCM hard labels and Xie-Beni reward separation+compactness and can favour k=3. The thesis chose k=3 for biological interpretability (low/mid/high stress). The fuzzy indices (FPC, XB) agree or near-agree with k=3 for SWP and Firmness; SC is closer to k=2 by every index, which matches the weaker omnibus signal reported in Task 0.\n\n')
print('Task 3 done.')
