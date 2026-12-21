"""Paper revision Round 3 — Task A: sensor-only metrics (comment 19).

Same setup as results/revision/task2/full_grid.csv (Table 19): pooled labels,
feature sets sensor / manual / sensor+manual, splits A (test 2023) and B (test 2025),
targets SWP and SC. For each (target, split, feature_set), pick the best of 4 models
by test accuracy (as in Table 19), re-fit it, and capture predictions.
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix, recall_score)
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import (ROOT, SEED, load_monthly, load_daily, build_weekly_matrix, run_fcm,
                      stage_features, monthly_cross_target, evaluate, FEATURE_CONFIG, STAGES)
import warnings; warnings.filterwarnings('ignore')

OUT_R = os.path.join(ROOT, 'results', 'paper', 'round3'); os.makedirs(OUT_R, exist_ok=True)
OUT_P = os.path.join(ROOT, 'plots', 'paper'); os.makedirs(OUT_P, exist_ok=True)
print('=== Task A — sensor-only metrics ===\n')

monthly = load_monthly()
# Round-2 date fix (same as task5 figures)
mask_bug = (monthly['Study year']==2025) & (monthly['Flight date'].dt.year != 2025)
if mask_bug.any():
    monthly.loc[mask_bug, 'Flight date'] = monthly.loc[mask_bug, 'Flight date'].apply(
        lambda d: d.replace(year=2025) if pd.notna(d) else d)

daily = load_daily()
stage = stage_features(daily)
SENSOR_COLS = [c for c in stage.columns if c not in ('VineID','Year')]
print(f'# sensor features = {len(SENSOR_COLS)}')

swp_mc = monthly_cross_target(monthly, 'SWP', 'SWP')
sc_mc  = monthly_cross_target(monthly, 'Stotmatal CondUctance', 'SC')

CROSS = {'SWP': sc_mc, 'SC': swp_mc}

def labels_for(tgt):
    if tgt == 'SWP':
        out, *_ = run_fcm(build_weekly_matrix(monthly, 'SWP'), 3, week_cols=list(range(1,16)))
    else:
        out, *_ = run_fcm(build_weekly_matrix(monthly, 'Stotmatal CondUctance'), 3,
                           week_cols=[5,6,7,8,9,10,11,12,13,14])
    lbl = out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
    parts = lbl['VineID_season'].str.rsplit('_', n=1, expand=True)
    lbl['VineID'] = parts[0]; lbl['Year'] = parts[1].astype(int)
    return lbl.set_index('VineID_season')

LABELS = {t: labels_for(t) for t in ('SWP','SC')}

def build_ds(target, feature_set):
    labels = LABELS[target]
    cross = CROSS[target]
    st = stage.drop(columns=[c for c in ('VineID','Year') if c in stage.columns])
    ds = st.join(labels[['Cluster','Year','VineID']], how='inner')
    for c in cross.columns: ds[c] = ds.index.map(cross[c].to_dict())
    ds = ds.dropna(subset=['Cluster'])
    manual_cols = list(cross.columns)
    if feature_set == 'sensor':        return ds, SENSOR_COLS
    if feature_set == 'sensor+manual': return ds, SENSOR_COLS + manual_cols
    if feature_set == 'manual':        return ds, manual_cols

SPLITS = {'A': ([2024,2025], 2023), 'B': ([2023,2024], 2025)}
FEATURE_SETS = ['sensor','manual','sensor+manual']

def bootstrap_acc_ci(y_true, y_pred, n_boot=2000, seed=SEED):
    rng = np.random.RandomState(seed); n = len(y_true); scores = []
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        scores.append(accuracy_score(y_true[idx], y_pred[idx]))
    return float(np.quantile(scores, 0.025)), float(np.quantile(scores, 0.975))

PROFILE_NAMES_SWP = {0:'Deficit–recovery', 1:'Sustained high', 2:'Sustained low'}  # per fig5 ordering
# Resolve profile names per-target using centroid ordering
def resolve_profile_names(target):
    if target == 'SWP':
        out, cntr, *_ = run_fcm(build_weekly_matrix(monthly, 'SWP'), 3, week_cols=list(range(1,16)))
        cm = cntr.mean(axis=1)
        order = np.argsort(-cm)  # highest SWP = least stressed = Sustained high
        names = ['Sustained high','Deficit–recovery','Sustained low']
    else:
        out, cntr, *_ = run_fcm(build_weekly_matrix(monthly, 'Stotmatal CondUctance'), 3,
                                 week_cols=[5,6,7,8,9,10,11,12,13,14])
        cm = cntr.mean(axis=1)
        order = np.argsort(-cm)
        names = ['High conductance','Intermediate','Low conductance']
    return {int(order[i]): names[i] for i in range(3)}

NAME_MAPS = {t: resolve_profile_names(t) for t in ('SWP','SC')}

cells_rows = []       # classification_by_featureset.csv
confusion_rows = []   # confusion_matrices.csv
for target in ('SWP','SC'):
    for split in ('A','B'):
        tr_years, te_year = SPLITS[split]
        for fs in FEATURE_SETS:
            ds, feat = build_ds(target, fs)
            tr = ds[ds['Year'].isin(tr_years)]
            te = ds[ds['Year']==te_year]
            X_tr,y_tr,g_tr = tr[feat].values, tr['Cluster'].astype(int).values, tr['VineID'].values
            X_te,y_te       = te[feat].values, te['Cluster'].astype(int).values
            n_cls = int(max(max(y_tr), max(y_te))+1)
            res = evaluate(X_tr, y_tr, g_tr, X_te, y_te, n_cls)
            # Pick best by TEST accuracy (as in Table 19)
            model_scores = {n: r['acc'] for n, r in res.items() if n != 'selected' and 'error' not in r}
            best_model = max(model_scores, key=model_scores.get)
            r = res[best_model]
            yp = r['y_pred']
            all_cls = sorted(set(list(y_tr) + list(y_te)))
            recall_vec = recall_score(y_te, yp, labels=all_cls, average=None, zero_division=0)
            maj = pd.Series(y_tr).value_counts().idxmax()
            baseline = (y_te == maj).mean()
            acc_lo, acc_hi = bootstrap_acc_ci(y_te, yp, n_boot=2000)
            # Row
            row = {'target':target, 'split':split, 'test_year':te_year,
                   'feature_set':fs, 'n_features':len(feat),
                   'best_model_by_test_acc':best_model,
                   'train_n':len(tr), 'test_n':len(te),
                   'accuracy':round(r['acc'],3), 'macro_f1':round(r['f1_macro'],3),
                   'majority_baseline':round(baseline,3),
                   'acc_ci_lo':round(acc_lo,3), 'acc_ci_hi':round(acc_hi,3)}
            for i, c in enumerate(all_cls):
                nm = NAME_MAPS[target].get(int(c), f'cluster {c}')
                row[f'recall_{nm}'] = round(float(recall_vec[i]),3)
            cells_rows.append(row)
            # Confusion matrix
            cm_mat = confusion_matrix(y_te, yp, labels=all_cls)
            labels_named = [NAME_MAPS[target].get(int(c), f'cluster {c}') for c in all_cls]
            confusion_rows.append({'target':target, 'split':split, 'test_year':te_year,
                                    'feature_set':fs, 'best_model':best_model,
                                    'labels':'|'.join(labels_named),
                                    'cm':cm_mat.tolist()})
            print(f'[{target}/{split}/{fs}] best={best_model} acc={r["acc"]:.3f} '
                  f'f1={r["f1_macro"]:.3f} base={baseline:.3f} '
                  f'ci=[{acc_lo:.2f}, {acc_hi:.2f}]')

cells_df = pd.DataFrame(cells_rows)
cells_df.to_csv(os.path.join(OUT_R, 'classification_by_featureset.csv'), index=False)
print(f'\nSaved classification_by_featureset.csv ({len(cells_df)} rows)')
pd.DataFrame(confusion_rows).to_csv(os.path.join(OUT_R, 'confusion_matrices.csv'), index=False)

# ── Appendix figure: 3 x 4 grid of confusion matrices ──────────────────
# rows = feature_set (sensor, manual, sensor+manual)
# cols = SWP-2023, SWP-2025, SC-2023, SC-2025  (split A tests 2023; split B tests 2025)
fig, axes = plt.subplots(3, 4, figsize=(15, 11))
plt.rcParams.update({'font.size': 11})
col_defs = [('SWP','A',2023), ('SWP','B',2025), ('SC','A',2023), ('SC','B',2025)]
row_defs = FEATURE_SETS  # sensor, manual, sensor+manual
col_titles = ['SWP · test 2023', 'SWP · test 2025', 'SC · test 2023', 'SC · test 2025']
row_titles = ['Sensor (24)', 'Manual (4)', 'Sensor + manual (28)']
for i, fs in enumerate(row_defs):
    for j, (target, split, te_year) in enumerate(col_defs):
        ax = axes[i, j]
        crow = next(r for r in confusion_rows
                     if r['target']==target and r['split']==split and r['feature_set']==fs)
        cm_mat = np.array(crow['cm']); labels_named = crow['labels'].split('|')
        im = ax.imshow(cm_mat, cmap='Blues', aspect='equal')
        for a in range(cm_mat.shape[0]):
            for b in range(cm_mat.shape[1]):
                col = 'white' if cm_mat[a,b] > cm_mat.max()*0.5 else 'black'
                ax.text(b, a, str(cm_mat[a,b]), ha='center', va='center',
                         fontsize=11, color=col, fontweight='bold')
        ax.set_xticks(range(len(labels_named)))
        ax.set_yticks(range(len(labels_named)))
        ax.set_xticklabels(labels_named, rotation=35, ha='right', fontsize=9)
        ax.set_yticklabels(labels_named, fontsize=9)
        if i == 0:
            ax.set_title(col_titles[j], fontsize=12, fontweight='bold', pad=10)
        if j == 0:
            ax.set_ylabel(row_titles[i] + '\nTrue', fontsize=11, fontweight='bold')
        else:
            ax.set_ylabel('True', fontsize=10)
        if i == 2:
            ax.set_xlabel('Predicted', fontsize=10)
        # best model & acc annotation
        acc = cells_df.query(f"target=='{target}' and split=='{split}' and feature_set=='{fs}'")['accuracy'].iloc[0]
        best = crow['best_model']
        ax.text(0.98, -0.28, f'{best} · acc = {acc:.2f}', transform=ax.transAxes,
                fontsize=9, ha='right', va='top', style='italic')

fig.tight_layout()
fig.savefig(os.path.join(OUT_P, 'figA_confusion_featuresets.png'), dpi=600, bbox_inches='tight')
fig.savefig(os.path.join(OUT_P, 'figA_confusion_featuresets.pdf'), bbox_inches='tight')
plt.close(fig)
print('\nSaved figA_confusion_featuresets (PNG + PDF)')
