"""Add log-loss and multiclass Brier to Table 16 using the ORIGINAL notebook pipeline.

Replicates `notebooks/02_cluster_classification.ipynb` Section 5 (`train_years_test_holdout`)
line-for-line for SWP and SC k=3 targets:
  - same feature engineering (FEATURE_CONFIG in bb000007, 24 per-stage sensor features)
  - same cross-target monthly aggregates (bb000007b, 4 features per target)
  - same cluster CSVs (`results/{SWP,SC}_allyears_3clusters.csv`)
  - same preprocessing (MDS 2023 x1000, May-1 to Oct-1, same stage breakpoints)
  - same 4 models + grids + StratifiedGroupKFold inner CV + GridSearchCV
  - trained on {2023, 2024}; tested on 2025

Then computes multiclass log-loss and Brier score from predict_proba, plus a
reference model that always predicts training-set class frequencies.
"""
import os, re, sys
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from xgboost import XGBClassifier

import warnings; warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB   = os.path.join(ROOT, 'data', 'WP3_DataBase_2025.xlsx')
RES  = os.path.join(ROOT, 'results')
OUT  = os.path.join(ROOT, 'results', 'revision3'); os.makedirs(OUT, exist_ok=True)

SWP_K = 3; HOLDOUT_YEAR = 2025; TRAIN_YEARS = [2023, 2024]; TOP_N_FEATURES = None

print('=== Reproducing Table 16 from notebooks/02_cluster_classification.ipynb ===\n')

# ──────────────────────────────────────────────────────────────────────
# Cell bb000004 — load daily sensor + monthly
# ──────────────────────────────────────────────────────────────────────
def clean_treeid_cap(x):
    if pd.isnull(x): return None
    s = str(x).strip().lower().replace(' ', '')
    s = re.sub(r'[_-](e|w)$', '', s)
    return s.capitalize()

def parse_mixed_date(s):
    if pd.isnull(s) or str(s).strip() in ('', 'nan', 'NaT'):
        return pd.NaT
    parts = str(s).strip().split('.')
    if len(parts) != 3:
        return pd.to_datetime(s, errors='coerce')
    d, m, y = parts
    if len(y) == 2: y = '20' + y
    try:
        return pd.to_datetime(f"{int(d):02d}.{int(m):02d}.{y}", format='%d.%m.%Y')
    except Exception:
        return pd.NaT

daily = pd.read_excel(DB, sheet_name='Sensor daily measurement')
daily.columns = daily.columns.str.strip()
daily = daily.dropna(subset=['Study year'])
daily['Date']         = pd.to_datetime(daily['Date'], errors='coerce')
daily['TreeID_clean'] = daily['TreeID'].apply(clean_treeid_cap)
daily['Study year']   = daily['Study year'].astype(int)
daily['MDS_fixed']    = np.where(daily['Study year'] == 2023, daily['MDS'] * 1000, daily['MDS'])

# Growing season (May 1 – Oct 1)
daily = daily[(daily['Date'].dt.month >= 5) &
              ((daily['Date'].dt.month < 10) |
               ((daily['Date'].dt.month == 10) & (daily['Date'].dt.day <= 1)))].copy()

def assign_stage(d):
    m, dd = d.month, d.day
    if (m == 5) or (m == 6) or (m == 7 and dd <= 20):        return 'FruitSet'
    if (m == 7 and dd > 20) or (m == 8 and dd <= 25):        return 'Veraison'
    if (m == 8 and dd > 25) or (m == 9) or (m == 10 and dd <= 1): return 'Harvest'
    return None
daily['Stage'] = daily['Date'].apply(assign_stage)

monthly = pd.read_excel(DB, sheet_name=' Field Monthly measurements')
monthly.columns = monthly.columns.str.strip()
monthly['TreeID_clean'] = monthly['TreeID'].apply(clean_treeid_cap)
monthly['Flight date']  = monthly['Flight date'].apply(parse_mixed_date)
monthly['Study year']   = pd.to_numeric(monthly['Study year'], errors='coerce')
monthly = monthly.dropna(subset=['TreeID_clean', 'Study year'])
monthly['Study year']   = monthly['Study year'].astype(int)

# ──────────────────────────────────────────────────────────────────────
# Cell bb000005 — load cluster labels
# ──────────────────────────────────────────────────────────────────────
swp_clusters = pd.read_csv(os.path.join(RES, 'SWP_allyears_3clusters.csv'), index_col=0)
sc_clusters  = pd.read_csv(os.path.join(RES, 'SC_allyears_3clusters.csv'),  index_col=0)

def cluster_labels(df, label):
    d = df[['Cluster']].reset_index().rename(columns={'index': 'TreeID_season'})
    parts = d['TreeID_season'].str.rsplit('_', n=1, expand=True)
    d['TreeID_clean'] = parts[0]
    d['Study year']   = parts[1].astype(int)
    d = d.rename(columns={'Cluster': f'{label}_cluster'})
    return d[['TreeID_season', 'TreeID_clean', 'Study year', f'{label}_cluster']]

swp_labels = cluster_labels(swp_clusters, 'SWP')
sc_labels  = cluster_labels(sc_clusters,  'SC')

# ──────────────────────────────────────────────────────────────────────
# Cell bb000007 — per-stage sensor features (24 features, exact copy)
# ──────────────────────────────────────────────────────────────────────
FEATURE_CONFIG = {
    'MDS_fixed':                ['mean', 'std'],
    'Trunk growth':             ['mean'],
    'Accumulated trunk Growth': ['delta'],
    'Soil moisture 20cm':       ['mean', 'delta'],
    'Soil moisture40cm':        ['mean', 'delta'],
}
STAGES = ['FruitSet', 'Veraison', 'Harvest']

def build_stage_features(daily):
    rows = []
    for (tree, year), group in daily.dropna(subset=['Stage','TreeID_clean']).groupby(['TreeID_clean','Study year']):
        row = {'TreeID_clean': tree, 'Study year': int(year)}
        for stage in STAGES:
            sub = group[group['Stage'] == stage]
            for sensor, stats in FEATURE_CONFIG.items():
                if sensor not in sub.columns: continue
                vals = sub[sensor].dropna()
                base = f'{sensor}__{stage}'
                if vals.empty:
                    for s in stats: row[f'{base}__{s}'] = np.nan
                    continue
                if 'mean'  in stats: row[f'{base}__mean']  = vals.mean()
                if 'std'   in stats: row[f'{base}__std']   = vals.std()
                if 'max'   in stats: row[f'{base}__max']   = vals.max()
                if 'min'   in stats: row[f'{base}__min']   = vals.min()
                if 'delta' in stats: row[f'{base}__delta'] = vals.iloc[-1] - vals.iloc[0]
        rows.append(row)
    feats = pd.DataFrame(rows)
    feats['TreeID_season'] = feats['TreeID_clean'] + '_' + feats['Study year'].astype(str)
    return feats

stage_feats = build_stage_features(daily)

# ──────────────────────────────────────────────────────────────────────
# Cell bb000007b — monthly cross-target aggregates
# ──────────────────────────────────────────────────────────────────────
MONTHLY_STATS = {'mean_m':'mean','std_m':'std','max_m':'max','min_m':'min'}

def build_monthly_aggregate(monthly, col, prefix):
    df = monthly[['TreeID_clean','Study year',col]].dropna(subset=[col])
    if df.empty:
        return pd.DataFrame(columns=['TreeID_clean','Study year'])
    agg = {f'{prefix}__{k}': (col, v) for k, v in MONTHLY_STATS.items()}
    return df.groupby(['TreeID_clean','Study year']).agg(**agg).reset_index()

swp_monthly  = build_monthly_aggregate(monthly, 'SWP',                   'SWP')
sc_monthly   = build_monthly_aggregate(monthly, 'Stotmatal CondUctance', 'SC')

# ──────────────────────────────────────────────────────────────────────
# Cell bb000008 — merge features with cluster labels
# ──────────────────────────────────────────────────────────────────────
def merge_features_labels(stage_feats, label_df, label_col, extra_dfs=()):
    merged = stage_feats.merge(label_df[['TreeID_clean','Study year',label_col]],
                               on=['TreeID_clean','Study year'], how='inner'
                               ).dropna(subset=[label_col])
    for extra in extra_dfs:
        merged = merged.merge(extra, on=['TreeID_clean','Study year'], how='left')
    return merged

swp_ds = merge_features_labels(stage_feats, swp_labels, 'SWP_cluster', extra_dfs=[sc_monthly])
sc_ds  = merge_features_labels(stage_feats, sc_labels,  'SC_cluster',  extra_dfs=[swp_monthly])

print(f'SWP ds:   n = {len(swp_ds)}  features = {swp_ds.shape[1]-4}')
print(f'SC  ds:   n = {len(sc_ds)}   features = {sc_ds.shape[1]-4}')

# ──────────────────────────────────────────────────────────────────────
# Cell bb000009 — build_pipelines (exact copy)
# ──────────────────────────────────────────────────────────────────────
META_COLS = ['TreeID_clean','Study year','TreeID_season']

def build_pipelines(n_classes):
    if n_classes == 2:
        xgb_kwargs = dict(random_state=42, verbosity=0, eval_metric='logloss',
                          objective='binary:logistic', reg_alpha=0.5, reg_lambda=1.0)
    else:
        xgb_kwargs = dict(random_state=42, verbosity=0, eval_metric='mlogloss',
                          objective='multi:softprob', num_class=n_classes,
                          reg_alpha=0.5, reg_lambda=1.0)
    return {
        'Random Forest': (
            Pipeline([('imputer', SimpleImputer(strategy='mean')),
                      ('model', RandomForestClassifier(random_state=42, class_weight='balanced'))]),
            {'model__n_estimators':[100,200], 'model__max_depth':[2,3,5], 'model__min_samples_leaf':[3,5]}),
        'XGBoost': (
            Pipeline([('imputer', SimpleImputer(strategy='mean')),
                      ('model', XGBClassifier(**xgb_kwargs))]),
            {'model__n_estimators':[100,200], 'model__max_depth':[2,3], 'model__learning_rate':[0.03,0.05]}),
        'Gradient Boosting': (
            Pipeline([('imputer', SimpleImputer(strategy='mean')),
                      ('model', GradientBoostingClassifier(random_state=42))]),
            {'model__n_estimators':[100,200], 'model__max_depth':[2,3],
             'model__learning_rate':[0.03,0.05], 'model__min_samples_leaf':[3,5]}),
        'Logistic Regression': (
            Pipeline([('imputer', SimpleImputer(strategy='mean')),
                      ('scaler',  StandardScaler()),
                      ('model',   LogisticRegression(multi_class='auto', max_iter=2000,
                                                     class_weight='balanced', solver='lbfgs'))]),
            {'model__C':[0.01,0.1,1.0,10.0]}),
    }

def prepare_X(ds, label_col):
    feat = [c for c in ds.columns if c not in META_COLS + [label_col]]
    X = ds[feat].copy()
    all_nan = [c for c in X.columns if X[c].isna().all()]
    if all_nan: X = X.drop(columns=all_nan)
    return X, all_nan

def multiclass_brier(y_true, y_proba, n_classes):
    """Mean over samples of sum over classes of (p_k - y_k)^2."""
    y_onehot = np.zeros((len(y_true), n_classes))
    for i, c in enumerate(y_true): y_onehot[i, c] = 1.0
    return float(np.mean(np.sum((y_proba - y_onehot) ** 2, axis=1)))

# ──────────────────────────────────────────────────────────────────────
# Cell bb000009 — train_years_test_holdout (exact copy, +proba)
# ──────────────────────────────────────────────────────────────────────
def run_task(ds, label_col, task_name, train_years=TRAIN_YEARS, test_year=HOLDOUT_YEAR):
    X_all, _ = prepare_X(ds, label_col)
    y_all    = ds[label_col].astype(int)
    train_mask = ds['Study year'].isin(train_years)
    test_mask  = ds['Study year'] == test_year
    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_test,  y_test  = X_all[test_mask],  y_all[test_mask]
    g_train          = ds.loc[train_mask, 'TreeID_clean']
    n_classes = y_train.nunique()
    all_classes = sorted(pd.concat([y_train, y_test]).unique().tolist())

    print(f'\n── {task_name} (n_train={len(X_train)}, n_test={len(X_test)}) ──')
    print(f'   train class dist: {y_train.value_counts().sort_index().to_dict()}')
    print(f'   test  class dist: {y_test.value_counts().sort_index().to_dict()}')

    n_splits = max(2, min(5, y_train.value_counts().min(), g_train.nunique()))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    rows = []
    for name, (pipeline, params) in build_pipelines(n_classes).items():
        grid = GridSearchCV(pipeline, params, cv=cv, scoring='f1_macro', n_jobs=-1)
        grid.fit(X_train, y_train, groups=g_train)
        y_pred  = grid.predict(X_test)
        y_proba = grid.predict_proba(X_test)
        # Align proba columns to the ordered union of classes (assume classifier saw them all)
        classes_ = list(grid.best_estimator_.named_steps['model'].classes_)
        if classes_ != all_classes:
            # Pad missing columns with zeros
            proba = np.zeros((len(y_test), len(all_classes)))
            for i, c in enumerate(classes_):
                if c in all_classes:
                    proba[:, all_classes.index(c)] = y_proba[:, i]
            y_proba = proba
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average='macro')
        try:
            ll = log_loss(y_test, y_proba, labels=all_classes)
        except ValueError:
            ll = np.nan
        brier = multiclass_brier(y_test.values, y_proba, len(all_classes))
        print(f'   {name:22s}  acc={acc:.3f}  f1={f1:.3f}  log_loss={ll:.3f}  brier={brier:.3f}')
        rows.append({'task':task_name,'model':name,'accuracy':round(acc,3),
                     'macro_f1':round(f1,3),'log_loss':round(ll,3),'brier':round(brier,3)})

    # Reference model: always predict training class frequencies (constant per-sample)
    freq = y_train.value_counts(normalize=True).reindex(all_classes, fill_value=0.0).values
    proba_ref = np.tile(freq, (len(y_test), 1))
    pred_ref  = np.full(len(y_test), all_classes[int(np.argmax(freq))])
    acc_ref = accuracy_score(y_test, pred_ref)
    f1_ref  = f1_score(y_test, pred_ref, average='macro', zero_division=0)
    ll_ref  = log_loss(y_test, proba_ref, labels=all_classes)
    brier_ref = multiclass_brier(y_test.values, proba_ref, len(all_classes))
    print(f'   {"[ref: train frequencies]":22s}  acc={acc_ref:.3f}  f1={f1_ref:.3f}  '
          f'log_loss={ll_ref:.3f}  brier={brier_ref:.3f}')
    rows.append({'task':task_name,'model':'Reference (train class frequencies)',
                 'accuracy':round(acc_ref,3),'macro_f1':round(f1_ref,3),
                 'log_loss':round(ll_ref,3),'brier':round(brier_ref,3)})
    return rows

all_rows = []
all_rows += run_task(swp_ds, 'SWP_cluster', 'SWP k=3')
all_rows += run_task(sc_ds,  'SC_cluster',  'SC k=3')

tbl = pd.DataFrame(all_rows)
tbl.to_csv(os.path.join(OUT, 'table16_error_metrics.csv'), index=False)
print(f'\nSaved {OUT}/table16_error_metrics.csv')
print('\n── FINAL TABLE ──')
print(tbl.to_string(index=False))

# Quick reproduction check vs Table 16 (SWP RF 0.700/0.690, SC XGB 0.700/0.689)
print('\n── Reproduction check vs Table 16 ──')
swp_rf = tbl[(tbl['task']=='SWP k=3') & (tbl['model']=='Random Forest')].iloc[0]
sc_xgb = tbl[(tbl['task']=='SC k=3')  & (tbl['model']=='XGBoost')].iloc[0]
print(f'  SWP k=3 RF    : acc={swp_rf.accuracy} (table: 0.700)  f1={swp_rf.macro_f1} (table: 0.690)  '
      f'=> {"MATCH" if abs(swp_rf.accuracy-0.700)<=0.01 and abs(swp_rf.macro_f1-0.690)<=0.01 else "DIFFER"}')
print(f'  SC  k=3 XGB   : acc={sc_xgb.accuracy} (table: 0.700)  f1={sc_xgb.macro_f1} (table: 0.689)  '
      f'=> {"MATCH" if abs(sc_xgb.accuracy-0.700)<=0.01 and abs(sc_xgb.macro_f1-0.689)<=0.01 else "DIFFER"}')
