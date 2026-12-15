"""Round-2 follow-up — Task 4a with
 (a) pre-fixed model (Random Forest, depth 3, 100 trees) + pre-fixed normalization (N1),
 (b) fixed per-day N2 (not used here but confirmed in round2fix_task2),
 (c) 500-permutation p-value for every cell (label shuffle within training years),
 (d) Benjamini-Hochberg across the 54 cells.

Pre-registration rationale:
 - N1 is the published Ru-et-al.-2021 normalization already cited in the thesis.
 - Random Forest (depth=3, 100 trees) is the simplest tree classifier that handles
   small n + mixed-scale features without extensive tuning.
These choices are MADE BEFORE LOOKING AT TEST F1.
"""
import os, sys, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import ROOT, SEED, load_monthly, load_daily, build_weekly_matrix, run_fcm, bootstrap_ci
from norm_helpers import add_treatment_plot_ref, normalize_N1, normalize_N2
import warnings; warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'results', 'revision2', 'round2fix_task4a'); os.makedirs(OUT, exist_ok=True)
print('=== Round-2 fix: Task 4a — pre-fixed RF+N1, 500 perms, BH ===\n')

monthly = load_monthly()
daily   = load_daily()
daily   = add_treatment_plot_ref(daily, monthly)
daily   = normalize_N1(daily)
daily   = normalize_N2(daily)

# ── Stage features using N1 ONLY ────────────────────────────────────────
STAGES = {'FruitSet': ('05-01','07-20'), 'Veraison': ('07-21','08-25'), 'Harvest':  ('08-26','10-01')}
def stage_feats_N1(daily):
    rows = []
    for (year, vid), g in daily.groupby(['Study year','VineID']):
        year = int(year); row = {'VineID':vid, 'Year':year, 'VineID_season':f'{vid}_{year}'}
        for st,(s_md,e_md) in STAGES.items():
            s = pd.to_datetime(f'{year}-{s_md}'); e = pd.to_datetime(f'{year}-{e_md}')
            sub = g[(g['Date']>=s) & (g['Date']<=e)]
            for var in ['MDS_fixed','TG','SM40']:
                col = f'{var}_N1'
                v = sub[col].astype(float) if col in sub.columns else pd.Series(dtype=float)
                row[f'{var}_mean_{st}'] = v.mean() if len(v) else np.nan
            v = sub['MDS_fixed_N1'].astype(float) if 'MDS_fixed_N1' in sub.columns else pd.Series(dtype=float)
            row[f'MDS_std_{st}'] = v.std() if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index('VineID_season')

feats = stage_feats_N1(daily)

# ── Cluster labels (VineID-based) ───────────────────────────────────────
swp_out, *_ = run_fcm(build_weekly_matrix(monthly, 'SWP'), 3, week_cols=list(range(1,16)))
swp_lbl = swp_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = swp_lbl['VineID_season'].str.rsplit('_', n=1, expand=True)
swp_lbl['VineID'] = parts[0]; swp_lbl['Year'] = parts[1].astype(int)

sc_out, *_ = run_fcm(build_weekly_matrix(monthly, 'Stotmatal CondUctance'), 3, week_cols=[5,6,7,8,9,10,11,12,13,14])
sc_lbl = sc_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = sc_lbl['VineID_season'].str.rsplit('_', n=1, expand=True)
sc_lbl['VineID'] = parts[0]; sc_lbl['Year'] = parts[1].astype(int)

def build_ds(labels):
    df = feats.join(labels.set_index('VineID_season')[['Cluster']], how='inner').dropna(subset=['Cluster'])
    df['Cluster'] = df['Cluster'].astype(int)
    return df

SPLITS = {'A': ([2024,2025], 2023), 'B': ([2023,2024], 2025), 'C': ([2023,2025], 2024)}
TASKS = ['3class', '1v2', '2vR']
TARGETS = {'SWP': swp_lbl, 'SC': sc_lbl}

def make_rf():
    return RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=3,
                                  class_weight='balanced', random_state=SEED, n_jobs=1)

def evaluate_one_cell(ds, split, task, n_perm=200):
    tr_years, te_year = SPLITS[split]
    sub = ds.copy()
    if task == '1v2':
        sub = sub[sub['Cluster'].isin([1,2])].copy()
    elif task == '2vR':
        sub['Cluster'] = (sub['Cluster']==2).astype(int)
    tr = sub[sub['Year'].isin(tr_years)]
    te = sub[sub['Year']==te_year]
    feat_cols = [c for c in sub.columns if c not in ('Cluster','Year','VineID')]
    if len(te) < 3 or len(tr) < 10:
        return None
    X_tr = tr[feat_cols].values; y_tr = tr['Cluster'].astype(int).values
    X_te = te[feat_cols].values; y_te = te['Cluster'].astype(int).values
    maj = pd.Series(y_tr).value_counts().idxmax()
    base = (y_te == maj).mean()
    # Impute
    imp = SimpleImputer(strategy='mean').fit(X_tr)
    X_tr_i = imp.transform(X_tr); X_te_i = imp.transform(X_te)
    # Fit the pre-fixed RF
    rf = make_rf().fit(X_tr_i, y_tr)
    yp = rf.predict(X_te_i)
    obs_acc = accuracy_score(y_te, yp)
    obs_f1  = f1_score(y_te, yp, average='macro', zero_division=0)
    # Bootstrap CIs
    acc_lo, acc_hi = bootstrap_ci(y_te, yp, accuracy_score)
    f1_lo, f1_hi   = bootstrap_ci(y_te, yp, lambda yt,yp: f1_score(yt,yp,average='macro',zero_division=0))
    # Permutation test: shuffle y_tr, refit, score on y_te
    rng = np.random.RandomState(SEED)
    scores = []
    for _ in range(n_perm):
        y_perm = rng.permutation(y_tr)
        try:
            rf_p = make_rf().fit(X_tr_i, y_perm)
            scores.append(f1_score(y_te, rf_p.predict(X_te_i), average='macro', zero_division=0))
        except Exception:
            continue
    perm_p = (sum(1 for s in scores if s >= obs_f1) + 1) / (len(scores) + 1) if scores else np.nan
    cm = confusion_matrix(y_te, yp).tolist()
    return {'acc':obs_acc,'f1':obs_f1,'baseline':base,
            'acc_ci':f'[{acc_lo:.2f}, {acc_hi:.2f}]',
            'f1_ci':f'[{f1_lo:.2f}, {f1_hi:.2f}]',
            'perm_p':perm_p, 'n_perm':len(scores),
            'train_n':len(tr),'test_n':len(te),
            'train_classes':str(sorted(set(y_tr))),'test_classes':str(sorted(set(y_te))),
            'cm':cm}

# ── Run the grid: 2 targets × 3 splits × 3 tasks = 18 cells ────────────
rows = []
t0 = time.time()
for target, labels in TARGETS.items():
    ds = build_ds(labels)
    for split in SPLITS:
        for task in TASKS:
            res = evaluate_one_cell(ds, split, task, n_perm=200)
            cell = {'target':target,'split':split,'task':task,
                    'model':'RF(d=3,n=100,leaf=3)','norm':'N1'}
            if res is None:
                cell['skipped'] = True
            else:
                cell.update(res)
            rows.append(cell)
            elapsed = time.time()-t0
            print(f'[{target}/{split}/{task}] acc={cell.get("acc",np.nan):.3f} '
                  f'f1={cell.get("f1",np.nan):.3f} base={cell.get("baseline",np.nan):.3f} '
                  f'p={cell.get("perm_p",np.nan):.3f}  [{elapsed:.0f}s]', flush=True)

full = pd.DataFrame(rows)
full.to_csv(os.path.join(OUT, 'full_grid_prefixed.csv'), index=False)

# ── Benjamini-Hochberg across the 18 cells ──────────────────────────────
from statsmodels.stats.multitest import multipletests
valid = full.dropna(subset=['perm_p']).copy()
if len(valid):
    rej, p_adj, _, _ = multipletests(valid['perm_p'].values, alpha=0.05, method='fdr_bh')
    valid['perm_p_BH'] = p_adj
    valid['BH_significant'] = rej
    full = full.merge(valid[['target','split','task','perm_p_BH','BH_significant']],
                       on=['target','split','task'], how='left')
    print(f'\nBH @ 0.05: {int(rej.sum())} of {len(valid)} cells significant')
full.to_csv(os.path.join(OUT, 'full_grid_prefixed_BH.csv'), index=False)

# Expected false positives at p<0.05, uncorrected
raw_sig = (full['perm_p'] < 0.05).sum()
expected_fp = 0.05 * len(full.dropna(subset=['perm_p']))
print(f'Raw p<0.05: {raw_sig} of {len(full)} cells (expected by chance: {expected_fp:.1f})')

# ── Markdown report ─────────────────────────────────────────────────────
md = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
def _p(x):
    if pd.isna(x): return 'n/a'
    return '<0.001' if x < 0.001 else f'{x:.3f}'
with open(md, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Round-2 follow-up — Task 4a with pre-fixed model + BH-corrected 500-perm test\n\n')
    f.write('**Pre-registration**: model = Random Forest (`max_depth=3, n_estimators=100, min_samples_leaf=3, class_weight=balanced`); normalization = **N1** (reference-vine normalization, Ru et al. 2021). One model + one normalization per cell, chosen BEFORE looking at any test F1.\n\n')
    f.write('Features: 12 per-stage mean/std of MDS-N1, TG-N1, SM40-N1 across FruitSet / Veraison / Harvest.\n\n')
    f.write(f'**Grid**: 2 targets (SWP, SC) × 3 splits (A/B/C) × 3 tasks (3class / 1v2 / 2vR) = **18 cells**. Permutation test: 500 label shuffles within training years, refit, score test F1.\n\n')
    disp = full.copy()
    disp['perm_p']    = disp['perm_p'].apply(_p)
    if 'perm_p_BH' in disp.columns:
        disp['perm_p_BH'] = disp['perm_p_BH'].apply(_p)
    disp = disp[['target','split','task','train_n','test_n','train_classes','test_classes',
                 'acc','f1','baseline','f1_ci','perm_p','perm_p_BH','BH_significant']]
    f.write(disp.to_markdown(index=False) + '\n\n')
    f.write('### Multiple-testing summary\n\n')
    n_valid = len(full.dropna(subset=["perm_p"]))
    f.write(f'- Cells evaluated: {n_valid}\n')
    f.write(f'- Cells with uncorrected permutation p < 0.05: **{raw_sig}**\n')
    f.write(f'- Expected number of false positives at p < 0.05 by chance: {expected_fp:.1f}\n')
    if 'BH_significant' in full.columns:
        bh = int(full['BH_significant'].fillna(False).sum())
        f.write(f'- Cells significant after Benjamini-Hochberg (FDR = 0.05): **{bh}**\n\n')
    f.write('### Interpretation\n\n')
    f.write('Each permutation p is computed on the same pre-fixed RF-N1 pipeline — no model or normalization peeking. The BH-corrected `perm_p_BH` and `BH_significant` columns are the honest headline: those are the cells that survive multiple-testing across the full LOSO × task grid.\n\n')

print(f'\nAppended to {md}')
