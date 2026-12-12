"""Tasks 1 + 2 — Inner-CV model selection + Leave-One-Season-Out × feature-set ablation.

Splits:  A  train=2024+2025, test=2023   (different plot, cleanest)
         B  train=2023+2024, test=2025   (current thesis)
         C  train=2023+2025, test=2024   (dependent)

Feature sets: sensor (24), sensor+manual (28), manual (4)

Targets: SWP, SC  (primary); Firmness (reported separately)

For each (target, split, feature_set, model):
  acc, macro-F1, log-loss, Brier, baseline-accuracy, train-CV-F1,
  class distribution (train/test), confusion matrix & per-class metrics for
  the inner-CV-selected model, 95% bootstrap CI for its acc and macro-F1.

Split A has a strict variant: refit FCM on 2024+2025 only, then assign 2023
vines to nearest centroid (argmax of FCM membership).
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import (ROOT, SEED, load_monthly, load_daily, load_cracking,
                      build_weekly_matrix, run_fcm, stage_features, monthly_cross_target,
                      evaluate, bootstrap_ci, FEATURE_CONFIG, STAGES)
from sklearn.metrics import (confusion_matrix, classification_report, accuracy_score,
                             f1_score)
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from numpy.linalg import norm
import skfuzzy as fuzz
import warnings; warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'results', 'revision', 'task2')
os.makedirs(OUT, exist_ok=True)

print('=== TASK 1 + 2 — Inner-CV selection & LOSO × feature-set grid ===\n')

# ── 1. Build base clusterings (pooled, as in thesis) ───────────────────
monthly = load_monthly()
targets_spec = {
    'SWP':      ('SWP',                     list(range(1,16)), 3),
    'SC':       ('Stotmatal CondUctance',   list(range(5,15)), 3),
    'Firmness': ('Firmness (N)',            [11,12,13,14],     3),
}
clusters = {}
for tgt, (col, weeks, k) in targets_spec.items():
    mat = build_weekly_matrix(monthly, col)
    out, cntr, u, dropped, matf = run_fcm(mat, k, week_cols=weeks)
    out = out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
    parts = out['VineID_season'].str.rsplit('_', n=1, expand=True)
    out['VineID'] = parts[0]; out['Year'] = parts[1].astype(int)
    clusters[tgt] = out.set_index('VineID_season')

# ── 1b. Strict split-A labels: refit FCM on 2024+2025 only, assign 2023 via centroid ───
def strict_labels_2024_25(col, weeks, k):
    mat = build_weekly_matrix(monthly, col)
    mat = mat[weeks]
    mat = mat[~mat.index.astype(str).str.contains('Green', case=False)]
    mat_i = mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
    # Split by year
    years = mat_i.index.str.rsplit('_',n=1).str[-1].astype(int)
    train = mat_i[years.isin([2024,2025])]
    # IQR filter on training years only
    mc = train.mean(axis=0)
    d = train.apply(lambda r: norm(r.values-mc.values), axis=1)
    Q1,Q3 = d.quantile(.25), d.quantile(.75); IQR=Q3-Q1
    train_f = train[d <= Q3+IQR]
    cntr, u, *_ = fuzz.cluster.cmeans(train_f.T.values, c=k, m=2, error=0.005,
                                       maxiter=1000, init=None, seed=SEED)
    train_lbl = np.argmax(u.T, axis=1)
    labels = pd.DataFrame({'Cluster': train_lbl}, index=train_f.index)
    # Assign 2023: FCM prediction via cmeans_predict
    test = mat_i[years==2023]
    if len(test):
        u2, u0, *_ = fuzz.cluster.cmeans_predict(test.T.values, cntr, m=2,
                                                 error=0.005, maxiter=1000)
        test_lbl = np.argmax(u2.T, axis=1)
        test_df = pd.DataFrame({'Cluster': test_lbl}, index=test.index)
        labels = pd.concat([labels, test_df])
    labels = labels.copy()
    labels.index.name = 'VineID_season'
    out = labels.reset_index()
    parts = out['VineID_season'].str.rsplit('_', n=1, expand=True)
    out['VineID'] = parts[0]; out['Year'] = parts[1].astype(int)
    return out.set_index('VineID_season')

strict_SWP = strict_labels_2024_25('SWP', list(range(1,16)), 3)
strict_SC  = strict_labels_2024_25('Stotmatal CondUctance', list(range(5,15)), 3)

# How many 2023 labels changed?
def compare_2023_labels(pooled, strict, tgt):
    p = pooled[pooled['Year']==2023]['Cluster']
    s = strict[strict['Year']==2023]['Cluster']
    both = p.index.intersection(s.index)
    diff = (p.loc[both] != s.loc[both]).sum()
    return len(both), diff
print('=== Strict-variant 2023 labels vs pooled ===')
for tgt, pool, strict in [('SWP', clusters['SWP'], strict_SWP),
                          ('SC',  clusters['SC'],  strict_SC)]:
    n_total, n_diff = compare_2023_labels(pool, strict, tgt)
    print(f'  {tgt}: {n_total} 2023 vines, {n_diff} labels changed ({100*n_diff/n_total:.0f}%)')

# ── 2. Features ─────────────────────────────────────────────────────────
daily = load_daily()
stage = stage_features(daily)
SENSOR_COLS = [c for c in stage.columns if c not in ('VineID','Year')]
print(f'\n#sensor features = {len(SENSOR_COLS)}')

swp_mc = monthly_cross_target(monthly, 'SWP', 'SWP')
sc_mc  = monthly_cross_target(monthly, 'Stotmatal CondUctance', 'SC')

CROSS_FOR = {
    'SWP':      sc_mc,     # 4 SC monthly features when target is SWP cluster
    'SC':       swp_mc,    # 4 SWP monthly features when target is SC cluster
    'Firmness': swp_mc.join(sc_mc, how='outer'),
}
FEATURE_SETS = ['sensor', 'sensor+manual', 'manual']

def get_feature_cols(target, feature_set):
    cross = CROSS_FOR[target]
    manual_cols = list(cross.columns)
    if feature_set == 'sensor':        return SENSOR_COLS
    if feature_set == 'sensor+manual': return SENSOR_COLS + manual_cols
    if feature_set == 'manual':        return manual_cols

def build_dataset(target_clusters, feature_set, target):
    """Stage features + (maybe) cross-target monthly + Cluster label + Year/VineID."""
    st = stage.drop(columns=[c for c in ('VineID','Year') if c in stage.columns])
    ds = st.join(target_clusters[['Cluster','Year','VineID']], how='inner')
    cross = CROSS_FOR[target]
    for c in cross.columns:
        ds[c] = ds.index.map(cross[c].to_dict())
    ds = ds.dropna(subset=['Cluster'])
    cols = get_feature_cols(target, feature_set)
    return ds[cols + ['Cluster','Year','VineID']]

# ── 3. Runner ───────────────────────────────────────────────────────────
SPLITS = {'A': ([2024,2025], 2023), 'B': ([2023,2024], 2025), 'C': ([2023,2025], 2024)}

def run_one(target_clusters, target, split_name, feature_set, label):
    tr_years, te_year = SPLITS[split_name]
    ds = build_dataset(target_clusters, feature_set, target)
    tr = ds[ds['Year'].isin(tr_years)]
    te = ds[ds['Year']==te_year]
    feat = [c for c in ds.columns if c not in ('Cluster','Year','VineID')]
    if len(te)==0 or len(tr)<10:
        return None
    X_tr, y_tr, g_tr = tr[feat].values, tr['Cluster'].astype(int).values, tr['VineID'].values
    X_te, y_te       = te[feat].values, te['Cluster'].astype(int).values
    # majority-class baseline
    maj = pd.Series(y_tr).value_counts().idxmax()
    base_acc = (y_te == maj).mean()
    # train classes used to set num_class in XGB
    n_cls = max(int(max(y_tr))+1, 2)
    try:
        res = evaluate(X_tr, y_tr, g_tr, X_te, y_te, n_cls)
    except Exception as e:
        return {'error': str(e)}
    sel_name = res.get('selected')
    rows = []
    for name, r in res.items():
        if name=='selected' or 'error' in r: continue
        rows.append({'label':label,'target':target,'split':split_name,
                     'feature_set':feature_set,'model':name,
                     'train_n':len(tr),'test_n':len(te),
                     'train_classes':str(sorted(set(y_tr))),'test_classes':str(sorted(set(y_te))),
                     'acc':r['acc'],'f1_macro':r['f1_macro'],
                     'log_loss':r['log_loss'],'brier':r['brier'],
                     'baseline_acc':base_acc,
                     'train_cv_f1':r['train_cv_f1'],
                     'selected': name==sel_name})
    # per-class metrics + bootstrap CI for selected
    selected_info = None
    if sel_name and sel_name in res:
        r = res[sel_name]
        rep = classification_report(y_te, r['y_pred'], output_dict=True, zero_division=0)
        cm  = confusion_matrix(y_te, r['y_pred'], labels=list(range(n_cls))).tolist()
        acc_lo, acc_hi = bootstrap_ci(y_te, r['y_pred'], accuracy_score)
        f1_lo, f1_hi   = bootstrap_ci(y_te, r['y_pred'], lambda yt,yp: f1_score(yt,yp,average='macro',zero_division=0))
        selected_info = {'model':sel_name,'per_class':rep,'conf_matrix':cm,
                         'acc_ci':(acc_lo,acc_hi),'f1_ci':(f1_lo,f1_hi)}
    return {'rows': rows, 'selected': selected_info, 'ds': ds, 'tr': tr, 'te': te}

# ── 4. Iterate over grid ───────────────────────────────────────────────
all_rows = []
sel_summaries = []
for target in ['SWP','SC']:
    tc = clusters[target]
    print(f'\n--- {target} (pooled labels) ---')
    for split in ['A','B','C']:
        for fs in FEATURE_SETS:
            res = run_one(tc, target, split, fs, label='pooled')
            if res is None or 'error' in res:
                print(f'  {split}/{fs}: skipped')
                continue
            all_rows.extend(res['rows'])
            sel = res['selected']
            if sel:
                sel_summaries.append({'label':'pooled','target':target,'split':split,'feature_set':fs,
                                     'selected_model': sel['model'],
                                     'acc_ci': f"[{sel['acc_ci'][0]:.2f}, {sel['acc_ci'][1]:.2f}]",
                                     'f1_ci':  f"[{sel['f1_ci'][0]:.2f}, {sel['f1_ci'][1]:.2f}]",
                                     'conf_matrix': sel['conf_matrix']})
    # Strict variant for split A
    if target=='SWP': strict = strict_SWP
    elif target=='SC': strict = strict_SC
    else: continue
    print(f'--- {target} (strict 2023 labels, split A only) ---')
    for fs in FEATURE_SETS:
        res = run_one(strict, target, 'A', fs, label='strict')
        if res is None or 'error' in res:
            print(f'  A/{fs}: skipped'); continue
        all_rows.extend(res['rows'])
        sel = res['selected']
        if sel:
            sel_summaries.append({'label':'strict','target':target,'split':'A','feature_set':fs,
                                 'selected_model': sel['model'],
                                 'acc_ci': f"[{sel['acc_ci'][0]:.2f}, {sel['acc_ci'][1]:.2f}]",
                                 'f1_ci':  f"[{sel['f1_ci'][0]:.2f}, {sel['f1_ci'][1]:.2f}]",
                                 'conf_matrix': sel['conf_matrix']})

# Firmness reported separately — same grid but expect failures
print('\n--- Firmness (reported separately) ---')
firm_rows = []
for split in ['A','B','C']:
    for fs in FEATURE_SETS:
        res = run_one(clusters['Firmness'], 'Firmness', split, fs, label='pooled')
        if res is None:
            firm_rows.append({'target':'Firmness','split':split,'feature_set':fs,
                              'status':'skipped (empty or too few)'}); continue
        if 'error' in res:
            firm_rows.append({'target':'Firmness','split':split,'feature_set':fs,
                              'status':f'error: {res["error"][:60]}'}); continue
        for r in res['rows']: all_rows.append(r)
        firm_rows.append({'target':'Firmness','split':split,'feature_set':fs,'status':'ok'})

# ── 5. Save & report ───────────────────────────────────────────────────
full = pd.DataFrame(all_rows)
full.to_csv(os.path.join(OUT, 'full_grid.csv'), index=False)
sel_tbl = pd.DataFrame(sel_summaries)
sel_tbl.to_csv(os.path.join(OUT, 'selected_models.csv'), index=False)

# One compact summary: rows = (split, feature_set), cols = selected model's metrics, SWP vs SC
def compact_summary(label, target_set):
    rows = []
    for (label_, target, split, fs), g in full[(full['selected']) & (full['label']==label)].groupby(['label','target','split','feature_set']):
        if target not in target_set: continue
        r = g.iloc[0]
        rows.append({'label':label_,'target':target,'split':split,'feature_set':fs,
                     'selected_model':r['model'],
                     'acc':round(r['acc'],3),'f1':round(r['f1_macro'],3),
                     'log_loss':round(r['log_loss'],3),'brier':round(r['brier'],3),
                     'baseline_acc':round(r['baseline_acc'],3)})
    return pd.DataFrame(rows)

compact_pooled = compact_summary('pooled', {'SWP','SC'})
compact_strict = compact_summary('strict', {'SWP','SC'})
compact_pooled.to_csv(os.path.join(OUT, 'compact_summary_pooled.csv'), index=False)
compact_strict.to_csv(os.path.join(OUT, 'compact_summary_strict.csv'), index=False)

# Mean across 4 models per (target,split,fs,label) for context
mean_tbl = (full.groupby(['label','target','split','feature_set'])
            .agg(mean_acc=('acc','mean'), mean_f1=('f1_macro','mean'),
                 n_models=('acc','count'))
            .round(3).reset_index())
mean_tbl.to_csv(os.path.join(OUT, 'mean_across_models.csv'), index=False)

print('\n=== COMPACT SUMMARY (selected model, pooled labels) ===')
print(compact_pooled.to_string(index=False))
print('\n=== COMPACT SUMMARY (selected model, strict labels, split A) ===')
print(compact_strict.to_string(index=False))
print('\n=== MEAN across 4 models ===')
print(mean_tbl.to_string(index=False))

# ── Markdown append ────────────────────────────────────────────────────
md_path = os.path.join(ROOT, 'results', 'revision', 'REVISION_RESULTS.md')
with open(md_path, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 1 — Model selection on inner-CV, not test set\n\n')
    f.write('`scripts/pipeline.py:evaluate()` selects the model with the highest '
            '`grid.best_score_` (inner `StratifiedGroupKFold` CV macro-F1 on the training years only). '
            'All four models are still reported individually. See the `selected` column in the full grid.\n\n')
    f.write('---\n\n## Task 2 — LOSO × feature-set ablation\n\n')
    f.write('**Splits:** A train=2024+2025, test=2023 (different plot, cleanest); '
            'B train=2023+2024, test=2025 (thesis setup); C train=2023+2025, test=2024.\n\n')
    f.write('**Feature sets:** `sensor` = 24 stage-level features; '
            '`sensor+manual` = sensor + 4 cross-target monthly summaries; '
            '`manual` = 4 cross-target summaries only.\n\n')
    f.write('### Strict variant for split A\n\n')
    n_s_swp, n_d_swp = compare_2023_labels(clusters['SWP'], strict_SWP, 'SWP')
    n_s_sc,  n_d_sc  = compare_2023_labels(clusters['SC'],  strict_SC,  'SC')
    f.write(f'- SWP: {n_s_swp} 2023 vines; **{n_d_swp} labels change** vs pooled ({100*n_d_swp/max(n_s_swp,1):.0f}%)\n')
    f.write(f'- SC:  {n_s_sc} 2023 vines; **{n_d_sc} labels change** vs pooled ({100*n_d_sc/max(n_s_sc,1):.0f}%)\n\n')
    f.write('### Compact summary — selected model per (target, split, feature set)\n\n')
    f.write('**Pooled labels (A, B, C):**\n\n')
    f.write(compact_pooled.to_markdown(index=False) + '\n\n')
    f.write('**Strict labels (split A only):**\n\n')
    f.write(compact_strict.to_markdown(index=False) + '\n\n')
    f.write('### Mean across all 4 models\n\n')
    f.write(mean_tbl.to_markdown(index=False) + '\n\n')
    f.write('### Selected-model confusion matrices & bootstrap CIs\n\n')
    for s in sel_summaries:
        f.write(f'- **{s["target"]} / split {s["split"]} / {s["feature_set"]} / '
                f'{s["label"]}** — selected: `{s["selected_model"]}`\n')
        f.write(f'  - acc 95% CI = {s["acc_ci"]}; F1 95% CI = {s["f1_ci"]}\n')
        f.write(f'  - confusion matrix (rows=true, cols=pred): `{s["conf_matrix"]}`\n')
    f.write('\n### Firmness — reported separately\n\n')
    f.write(pd.DataFrame(firm_rows).to_markdown(index=False) + '\n\n')
    f.write('### Interpretation\n\n')
    f.write('- **Split A (test on 2023, different plot) is the independent test.** If accuracy here is in the same ballpark as split B/C, the pipeline generalises beyond the dependent 2024↔2025 vine-pair. If it collapses, the thesis\'s 0.70 on 2025 was partly carried by vine identity.\n')
    f.write('- **Feature sets.** Comparing `sensor` vs `sensor+manual` quantifies how much of the signal the daily sensors carry on their own. If `sensor` is close to `sensor+manual`, the "cheap sensors recover the phenotype" claim stands; if `manual` dominates, the pipeline is secretly a monthly-measurement classifier.\n')
    f.write('- **Train-CV vs test macro-F1.** The gap indicates overfitting — boosting models typically have the biggest gap.\n\n')
print(f'\nTasks 1+2 complete. See {md_path}')
