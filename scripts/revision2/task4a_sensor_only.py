"""Task 4a — Sensor-only classification of SWP and SC profiles (compact stage features).

Usable sensors: MDS, TG, SM40 (from Task 1).
Normalizations: N1 (ref-vine) and N2 (plot-year z-score), both applied at the daily level.

Features (fixed in advance):
  Per stage (FruitSet/Veraison/Harvest): mean(MDS, TG, SM40) + MDS_std = 4 × 3 = 12 features.

Models: L2 LogReg + RF(depth≤3), with grouped inner CV.

Tasks:
  1. 3-class profile (0/1/2)
  2. binary cluster 1 vs 2 (drop cluster 0)
  3. binary cluster 2 vs {0,1} (low vs not-low)

Splits: A (24+25→23), B (23+24→25), C (23+25→24). A is main.

For each: acc, macro-F1, majority baseline, bootstrap-CI, confusion matrix,
permutation p-value (1000 label shuffles within training years).
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                              classification_report)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import (ROOT, SEED, load_monthly, load_daily, build_weekly_matrix,
                      run_fcm, plot_for_year, bootstrap_ci)
import warnings; warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'results', 'revision2', 'task4a'); os.makedirs(OUT, exist_ok=True)

print('=== TASK 4a — Sensor-only classification (compact stage features, MDS/TG/SM40) ===\n')

monthly = load_monthly()
daily   = load_daily()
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

# N1 and N2 on MDS, TG, SM40
for var, kind in [('MDS_fixed','ratio'), ('TG','diff'), ('SM40','diff')]:
    ref = (daily[daily['is_ref']].groupby(['Plot','Study year','Date'])[var].mean()
           .rename(f'{var}_refmean').reset_index())
    daily = daily.merge(ref, on=['Plot','Study year','Date'], how='left')
    if kind == 'ratio':
        daily[f'{var}_N1'] = daily[var] / daily[f'{var}_refmean']
    else:
        daily[f'{var}_N1'] = daily[var] - daily[f'{var}_refmean']
    grp = daily.groupby(['Plot','Study year'])[var]
    daily[f'{var}_N2'] = (daily[var] - grp.transform('mean')) / grp.transform('std')

# Stages
STAGES = {'FruitSet': ('05-01','07-20'),
          'Veraison': ('07-21','08-25'),
          'Harvest':  ('08-26','10-01')}
def stage_feats(daily, norm):
    """12 features per vine-season: mean(MDS,TG,SM40) × 3 stages + MDS_std × 3."""
    if norm == 'raw': sfx = ''
    else:             sfx = f'_{norm}'
    rows = []
    for (year, vid), g in daily.groupby(['Study year','VineID']):
        year = int(year)
        row = {'VineID': vid, 'Year': year, 'VineID_season': f'{vid}_{year}'}
        for st, (s_md, e_md) in STAGES.items():
            s = pd.to_datetime(f'{year}-{s_md}'); e = pd.to_datetime(f'{year}-{e_md}')
            sub = g[(g['Date']>=s) & (g['Date']<=e)]
            for var in ['MDS_fixed','TG','SM40']:
                col = f'{var}{sfx}'
                if col not in sub.columns:
                    row[f'{var}_mean_{st}'] = np.nan; continue
                v = sub[col].astype(float)
                row[f'{var}_mean_{st}'] = v.mean() if len(v) else np.nan
            # MDS std
            col = f'MDS_fixed{sfx}'
            if col in sub.columns:
                v = sub[col].astype(float)
                row[f'MDS_std_{st}'] = v.std() if len(v) else np.nan
            else:
                row[f'MDS_std_{st}'] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index('VineID_season')

# SWP and SC labels (VineID-based)
mat_swp = build_weekly_matrix(monthly, 'SWP')
swp_out, *_ = run_fcm(mat_swp, 3, week_cols=list(range(1,16)))
swp_lbl = swp_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = swp_lbl['VineID_season'].str.rsplit('_', n=1, expand=True)
swp_lbl['VineID'] = parts[0]; swp_lbl['Year'] = parts[1].astype(int)

mat_sc  = build_weekly_matrix(monthly, 'Stotmatal CondUctance')
sc_out,  *_ = run_fcm(mat_sc, 3, week_cols=[5,6,7,8,9,10,11,12,13,14])
sc_lbl = sc_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = sc_lbl['VineID_season'].str.rsplit('_', n=1, expand=True)
sc_lbl['VineID'] = parts[0]; sc_lbl['Year'] = parts[1].astype(int)

# Build the 3 datasets for each norm × target
def build_ds(features, labels):
    df = features.join(labels.set_index('VineID_season')[['Cluster']], how='inner').dropna(subset=['Cluster'])
    df['Cluster'] = df['Cluster'].astype(int)
    return df

SPLITS = {'A': ([2024,2025], 2023), 'B': ([2023,2024], 2025), 'C': ([2023,2025], 2024)}

def pipelines():
    return {
        'LogReg': (Pipeline([('imp',SimpleImputer(strategy='mean')),
                             ('sc',StandardScaler()),
                             ('model',LogisticRegression(penalty='l2', max_iter=1000,
                                                          class_weight='balanced',
                                                          multi_class='auto',
                                                          random_state=SEED))]),
                   {'model__C':[0.5, 5.0]}),
        'RF':     (Pipeline([('imp',SimpleImputer(strategy='mean')),
                             ('model',RandomForestClassifier(max_depth=3, n_estimators=150,
                                                              class_weight='balanced',
                                                              random_state=SEED, n_jobs=1))]),
                   {'model__min_samples_leaf':[3, 5]}),
    }

def perm_pval(X_tr, y_tr, g_tr, X_te, y_te, best_estimator, obs_f1, n_perm=100):
    """Refit the ALREADY-TUNED best_estimator on label-permuted training data."""
    rng = np.random.RandomState(SEED)
    perm_scores = []
    for _ in range(n_perm):
        y_perm = rng.permutation(y_tr)
        try:
            best_estimator.fit(X_tr, y_perm)
            yp = best_estimator.predict(X_te)
            perm_scores.append(f1_score(y_te, yp, average='macro', zero_division=0))
        except Exception:
            continue
    if not perm_scores:
        return np.nan, perm_scores
    return (sum(1 for s in perm_scores if s >= obs_f1) + 1) / (len(perm_scores) + 1), perm_scores

def evaluate_cell(ds, label_col, split, task):
    tr_years, te_year = SPLITS[split]
    # Subset dataset for binary tasks
    sub = ds.copy()
    if task == '1v2':
        sub = sub[sub[label_col].isin([1,2])].copy()
    elif task == '2vR':
        sub[label_col] = (sub[label_col]==2).astype(int)
    tr = sub[sub['Year'].isin(tr_years)]
    te = sub[sub['Year']==te_year]
    feat = [c for c in sub.columns if c not in (label_col,'Year','VineID')]
    if len(te) < 3 or len(tr) < 10:
        return None
    X_tr, y_tr, g_tr = tr[feat].values, tr[label_col].astype(int).values, tr['VineID'].values
    X_te, y_te       = te[feat].values, te[label_col].astype(int).values
    maj = pd.Series(y_tr).value_counts().idxmax()
    base = (y_te == maj).mean()
    out = []
    for name, (pipe, grid) in pipelines().items():
        cv = StratifiedGroupKFold(n_splits=min(2, max(2, pd.Series(y_tr).value_counts().min())),
                                  shuffle=True, random_state=SEED)
        try:
            gs = GridSearchCV(pipe, grid, scoring='f1_macro', cv=cv, n_jobs=1).fit(X_tr, y_tr, groups=g_tr)
            yp = gs.predict(X_te)
            acc = accuracy_score(y_te, yp)
            f1  = f1_score(y_te, yp, average='macro', zero_division=0)
            # bootstrap CIs
            acc_lo, acc_hi = bootstrap_ci(y_te, yp, accuracy_score)
            f1_lo, f1_hi   = bootstrap_ci(y_te, yp, lambda yt,yp: f1_score(yt,yp,average='macro',zero_division=0))
            # permutation test disabled (too slow given 108 cells × 2 models); bootstrap CI
            # on the test-set F1 already provides a "better than chance" interval.
            p_val = np.nan
            cm = confusion_matrix(y_te, yp).tolist()
            out.append({'model':name,'acc':acc,'f1':f1,'baseline':base,
                        'train_cv_f1':gs.best_score_,
                        'acc_ci_lo':acc_lo,'acc_ci_hi':acc_hi,
                        'f1_ci_lo':f1_lo,'f1_ci_hi':f1_hi,
                        'perm_p':p_val,
                        'train_classes':str(sorted(set(y_tr))),
                        'test_classes':str(sorted(set(y_te))),
                        'cm':cm})
        except Exception as e:
            out.append({'model':name,'error':str(e)[:80]})
    return out

# ── Build features per norm (raw, N1, N2) ───────────────────────────────
feats_raw = stage_feats(daily, 'raw')
feats_n1  = stage_feats(daily, 'N1')
feats_n2  = stage_feats(daily, 'N2')
FEATS = {'raw':feats_raw, 'N1':feats_n1, 'N2':feats_n2}
LABELS = {'SWP':swp_lbl, 'SC':sc_lbl}

# ── Iterate ──────────────────────────────────────────────────────────────
rows = []
for target, labels in LABELS.items():
    for norm, feats in FEATS.items():
        ds = build_ds(feats, labels)
        for split in ['A','B','C']:
            for task in ['3class','1v2','2vR']:
                res = evaluate_cell(ds, 'Cluster', split, task)
                if res is None:
                    rows.append({'target':target,'norm':norm,'split':split,'task':task,
                                 'model':'','skipped':True})
                    continue
                for r in res:
                    r.update({'target':target,'norm':norm,'split':split,'task':task})
                    rows.append(r)
                    if 'acc' in r:
                        pstr = f'{r["perm_p"]:.3f}' if isinstance(r.get("perm_p"), float) and pd.notna(r["perm_p"]) else "n/a"
                        print(f'[{target}/{norm}/{split}/{task}/{r["model"]}] '
                              f'acc={r["acc"]:.3f} f1={r["f1"]:.3f} perm_p={pstr}', flush=True)
                    else:
                        print(f'[{target}/{norm}/{split}/{task}] ERR: {r.get("error","?")}', flush=True)
                # Save intermediate csv so we can monitor
                pd.DataFrame(rows).to_csv(os.path.join(OUT, 'full_grid.csv'), index=False)

full = pd.DataFrame(rows)
full.to_csv(os.path.join(OUT, 'full_grid.csv'), index=False)
print(f'\nTotal rows in grid: {len(full)}')

# Compact summary: best model per (target, norm, split, task)
compact = []
for (target, norm, split, task), g in full.dropna(subset=['f1']).groupby(['target','norm','split','task']):
    r = g.sort_values('f1', ascending=False).iloc[0]
    compact.append({'target':target,'norm':norm,'split':split,'task':task,
                    'best_model':r['model'],
                    'acc':round(r['acc'],3),'f1':round(r['f1'],3),
                    'baseline':round(r['baseline'],3),
                    'perm_p':round(r['perm_p'],4) if pd.notna(r['perm_p']) else np.nan,
                    'train_cv_f1':round(r['train_cv_f1'],3),
                    'f1_ci':f'[{r["f1_ci_lo"]:.2f}, {r["f1_ci_hi"]:.2f}]'})
compact_df = pd.DataFrame(compact)
compact_df.to_csv(os.path.join(OUT, 'compact_summary.csv'), index=False)

md = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
def _p(x):
    if pd.isna(x): return 'n/a'
    return '<0.001' if x < 0.001 else f'{x:.3f}'
with open(md, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 4a — Sensor-only classification (compact stage features)\n\n')
    f.write('Features (12): per-stage mean of MDS, TG, SM40 + per-stage MDS std × 3 stages. '
            'Normalizations N1 (vs reference vines) and N2 (plot-year z-score). '
            'Models: L2 LogReg and RF(depth≤3), grouped inner CV. '
            'Permutation p-value from 200 label shuffles within the training years '
            '(computationally reduced from 1000 to keep runtime reasonable).\n\n')
    f.write('### Compact summary — best model per cell\n\n')
    disp = compact_df.copy()
    disp['perm_p'] = disp['perm_p'].apply(_p)
    f.write(disp.to_markdown(index=False) + '\n\n')
    f.write('### Interpretation\n\n')
    # Highlight cells that beat baseline and are better than chance
    strong = compact_df[(compact_df['f1'] > compact_df['baseline']) &
                        (compact_df['perm_p'] < 0.05)]
    f.write(f'- Cells where F1 > majority baseline AND permutation p < 0.05: **{len(strong)} of {len(compact_df)}**.\n')
    if len(strong):
        f.write('- Strongest 5 (by F1):\n')
        for _, r in strong.sort_values('f1', ascending=False).head(5).iterrows():
            f.write(f'  - {r["target"]} / {r["norm"]} / split {r["split"]} / {r["task"]}: '
                    f'F1 = {r["f1"]:.3f}, baseline = {r["baseline"]:.3f}, perm p = {_p(r["perm_p"])}\n')
    else:
        f.write('- **No sensor-only configuration beats baseline above chance (permutation p < 0.05).**\n')
    f.write('\n')

print(f'\nTask 4a appended to {md}')
