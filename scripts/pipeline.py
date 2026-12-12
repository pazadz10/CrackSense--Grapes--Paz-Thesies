"""Shared pipeline module for thesis revision analyses.

- Path resolution (repo-root-relative)
- Data loading (monthly, daily, yearly, cracking)
- VineID = f"{plot}_{TreeID_clean}" with plot=P1 for 2023, P2 for 2024+2025
- Weekly matrix build + FCM clustering (interpolation limit=2, IQR outlier rule Q3+1*IQR)
- Stage-level sensor features + cross-target monthly features
- Classifier grid (RF, XGB, GB, LogReg) with inner StratifiedGroupKFold CV
"""
import os, re
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from numpy.linalg import norm

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, 'data')
DB = os.path.join(DATA_DIR, 'WP3_DataBase_2025.xlsx')
YALL = os.path.join(DATA_DIR, 'Yearly_all.xlsx')

# ── ID normalisation ─────────────────────────────────────────────────────
def clean_treeid(t):
    if pd.isna(t): return None
    c = str(t).strip().lower().replace(' ', '')
    c = re.sub(r'[_-](e|w)$', '', c)
    return c.capitalize()

def plot_for_year(y):
    """2023 was a different physical plot from 2024/2025."""
    return 'P1' if int(y) == 2023 else 'P2'

def make_vineid(treeid_clean, year):
    return f"{plot_for_year(year)}_{treeid_clean}"

# ── Date parsing ─────────────────────────────────────────────────────────
def parse_mixed_date(s):
    if pd.isna(s) or str(s).strip() in ('', 'nan', 'NaT'): return pd.NaT
    parts = str(s).strip().split('.')
    if len(parts) != 3:
        return pd.to_datetime(s, errors='coerce')
    d, mo, y = parts
    if len(y) == 2: y = '20' + y
    try:
        return pd.to_datetime(f'{int(d):02d}.{int(mo):02d}.{y}', format='%d.%m.%Y')
    except Exception:
        return pd.NaT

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

# ── Loaders ──────────────────────────────────────────────────────────────
def load_monthly():
    m = pd.read_excel(DB, sheet_name=' Field Monthly measurements')
    m.columns = m.columns.str.strip()
    m['TreeID_clean'] = m['TreeID'].apply(clean_treeid)
    m['Flight date']  = m['Flight date'].apply(parse_mixed_date)
    m = m.dropna(subset=['TreeID_clean', 'Study year', 'Flight date']).copy()
    m['Study year'] = m['Study year'].astype(int)
    m['VineID'] = [make_vineid(t, y) for t, y in zip(m['TreeID_clean'], m['Study year'])]
    return m

def load_daily():
    d = pd.read_excel(DB, sheet_name='Sensor daily measurement')
    d.columns = d.columns.str.strip()
    d = d.rename(columns={'Soil moisture 20cm':'SM20','Soil moisture40cm':'SM40',
                          'Trunk growth':'TG','Accumulated trunk Growth':'AccTG'})
    d['TreeID_clean'] = d['TreeID'].apply(clean_treeid)
    d['Date'] = pd.to_datetime(d['Date'], errors='coerce', dayfirst=True)
    d = d.dropna(subset=['TreeID_clean','Study year','Date']).copy()
    d['Study year'] = d['Study year'].astype(int)
    # 2023 MDS unit fix (×1000)
    d['MDS_fixed'] = d.apply(lambda r: r['MDS']*1000 if r['Study year']==2023 else r['MDS'], axis=1)
    # Average _e/_w sensor pairs per (TreeID, Date)
    num_cols = d.select_dtypes(include='number').columns.tolist()
    d = (d.groupby(['Study year','TreeID_clean','Date'], as_index=False)[num_cols].mean())
    d['VineID'] = [make_vineid(t, y) for t, y in zip(d['TreeID_clean'], d['Study year'])]
    return d

def load_yearly_info():
    """Read `Field Yearly Information` with dynamic header."""
    raw = pd.read_excel(DB, sheet_name='Field Yearly Information', header=None)
    raw.columns = raw.iloc[0].astype(str).str.strip().tolist()
    raw = raw.iloc[3:].reset_index(drop=True)
    raw = raw.rename(columns={'Study year':'Year','Total Weight':'TotalWeight',
                              'Clusters per vine':'ClustersPerVine',
                              'Weight of berry (final), g':'BerryWeight'})
    raw['Year'] = pd.to_numeric(raw['Year'], errors='coerce')
    raw = raw.dropna(subset=['Year','TreeID']).copy()
    raw['Year'] = raw['Year'].astype(int)
    raw['TreeID_clean'] = raw['TreeID'].apply(clean_treeid)
    for c in ['TotalWeight','ClustersPerVine','BerryWeight']:
        raw[c] = pd.to_numeric(raw[c], errors='coerce')
    raw['VineID'] = [make_vineid(t, y) for t, y in zip(raw['TreeID_clean'], raw['Year'])]
    return raw

def load_cracking():
    """Returns (last_hc, last_sev) — one row per (VineID, year), value = last non-null measurement."""
    def _melt(sh, year, name):
        d = pd.read_excel(YALL, sheet_name=sh)
        d.columns = d.columns.astype(str).str.strip()
        d = d.rename(columns={'TreeID':'TreeID_raw'})
        idv = [c for c in d.columns if c.lower() in ('treeid_raw','treatment')]
        vv  = [c for c in d.columns if c not in idv]
        L = d.melt(id_vars=idv, value_vars=vv, var_name='Date', value_name=name)
        L['Date'] = pd.to_datetime(L['Date'], dayfirst=True, errors='coerce')
        L['TreeID_clean'] = L['TreeID_raw'].apply(clean_treeid)
        L['Year'] = year
        L['VineID'] = [make_vineid(t, y) for t, y in zip(L['TreeID_clean'], L['Year'])]
        return L
    HC = pd.concat([_melt(f'HC_{y}', y, 'HC') for y in [2023,2024,2025]], ignore_index=True)
    SV = pd.concat([_melt(f'Sev_{y}', y, 'Sev') for y in [2023,2024,2025]], ignore_index=True)
    lastHC = (HC.dropna(subset=['HC']).sort_values(['VineID','Date'])
              .groupby(['VineID','Year'], as_index=False).tail(1)[['VineID','Year','HC']])
    lastSev = (SV.dropna(subset=['Sev']).sort_values(['VineID','Date'])
               .groupby(['VineID','Year'], as_index=False).tail(1)[['VineID','Year','Sev']])
    return lastHC, lastSev

# ── Weekly matrix + FCM clustering ───────────────────────────────────────
def build_weekly_matrix(monthly, value_col, id_col='VineID'):
    """Vine-season x Week matrix (weeks 1..15)."""
    df = monthly.copy()
    df['_ts'] = df[id_col].astype(str) + '_' + df['Study year'].astype(int).astype(str)
    df['Week'] = df['Flight date'].dt.strftime('%Y-%m-%d').map(WEEK_MAP).astype('Int64')
    w = df.groupby(['_ts','Week'], as_index=False)[value_col].mean()
    mat = w.pivot(index='_ts', columns='Week', values=value_col).reindex(columns=list(range(1,16)))
    return mat.sort_index()

def iqr_outlier_mask(mat_interp, k=1.0):
    """Returns boolean Series: True = keep. Rule = distance_from_mean_curve <= Q3 + k*IQR."""
    mc = mat_interp.mean(axis=0)
    d = mat_interp.apply(lambda r: norm(r.values - mc.values), axis=1)
    Q1, Q3 = d.quantile(.25), d.quantile(.75)
    IQR = Q3 - Q1
    return d <= Q3 + k*IQR, d

def run_fcm(matrix, n_clusters, week_cols=None, exclude_green=True, seed=SEED):
    """Full pipeline: subset weeks -> drop Green -> interp(limit=2) -> IQR outlier -> FCM.
    Returns (clustered_df, centroids, membership, dropped_ids, filtered_mat)."""
    mat = matrix.copy()
    if week_cols is not None: mat = mat[week_cols]
    if exclude_green:
        mat = mat[~mat.index.astype(str).str.contains('Green', case=False)]
    mat_i = mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
    dropped_interp = set(mat.index) - set(mat_i.index)
    mask, dist = iqr_outlier_mask(mat_i, k=1.0)
    mat_f = mat_i[mask]
    dropped_outlier = set(mat_i.index) - set(mat_f.index)
    cntr, u, *_ = fuzz.cluster.cmeans(mat_f.T.values, c=n_clusters, m=2,
                                       error=0.005, maxiter=1000, init=None, seed=seed)
    out = mat_f.copy()
    out['Cluster'] = np.argmax(u.T, axis=1)
    for k in range(n_clusters):
        out[f'Membership_{k}'] = u.T[:, k]
    return out, cntr, u, {'interp_dropped': dropped_interp, 'outlier_dropped': dropped_outlier}, mat_f

# ── Stage-level sensor features ──────────────────────────────────────────
STAGES = {
    'FruitSet': ('05-01','07-20'),
    'Veraison': ('07-21','08-25'),
    'Harvest':  ('08-26','10-01'),
}
FEATURE_CONFIG = [
    ('MDS_fixed','mean'), ('MDS_fixed','std'),
    ('TG','mean'),
    ('AccTG','delta'),
    ('SM20','mean'), ('SM20','delta'),
    ('SM40','mean'), ('SM40','delta'),
]  # 8 features x 3 stages = 24

def stage_features(daily):
    """Returns DataFrame: index = VineID_year, columns = <var>_<stat>_<stage>."""
    rows = []
    for (year, vid), g in daily.groupby(['Study year','VineID']):
        year = int(year)
        row = {'VineID': vid, 'Year': year}
        for stname, (s_md, e_md) in STAGES.items():
            s = pd.to_datetime(f'{year}-{s_md}'); e = pd.to_datetime(f'{year}-{e_md}')
            sub = g[(g['Date']>=s) & (g['Date']<=e)]
            for col, stat in FEATURE_CONFIG:
                key = f'{col}_{stat}_{stname}'
                if sub.empty or col not in sub.columns:
                    row[key] = np.nan; continue
                v = sub[col].astype(float)
                if stat=='mean':   row[key] = v.mean()
                elif stat=='std':  row[key] = v.std()
                elif stat=='delta':
                    row[key] = (v.dropna().iloc[-1] - v.dropna().iloc[0]) if v.dropna().size>=2 else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    df['VineID_season'] = df['VineID'] + '_' + df['Year'].astype(str)
    return df.set_index('VineID_season')

def monthly_cross_target(monthly, col, prefix):
    """Per-season aggregate (mean/std/max/min) of a monthly measurement column."""
    stats_map = {'mean_m':'mean','std_m':'std','max_m':'max','min_m':'min'}
    df = monthly[['VineID','Study year',col]].dropna(subset=[col]).copy()
    out = (df.groupby(['VineID','Study year'])[col].agg(list(stats_map.values())).reset_index())
    out.columns = ['VineID','Year'] + [f'{prefix}_{k}' for k in stats_map]
    out['VineID_season'] = out['VineID'] + '_' + out['Year'].astype(str)
    return out.set_index('VineID_season').drop(columns=['VineID','Year'])

# ── Classifier grid ─────────────────────────────────────────────────────
def build_classifiers(n_classes):
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    pipe_tree = lambda model: Pipeline([('imp', SimpleImputer()), ('model', model)])
    pipe_lin  = lambda model: Pipeline([('imp', SimpleImputer()), ('sc', StandardScaler()), ('model', model)])
    xgb_obj = 'binary:logistic' if n_classes==2 else 'multi:softprob'
    xgb_kw = {'random_state':SEED,'eval_metric':'mlogloss' if n_classes>2 else 'logloss',
              'use_label_encoder':False,'objective':xgb_obj}
    if n_classes>2: xgb_kw['num_class'] = n_classes
    return {
        'RandomForest':     (pipe_tree(RandomForestClassifier(random_state=SEED, class_weight='balanced')),
                             {'model__n_estimators':[100,200],'model__max_depth':[3,5,None]}),
        'XGBoost':          (pipe_tree(xgb.XGBClassifier(**xgb_kw)),
                             {'model__n_estimators':[100,200],'model__max_depth':[3,5],'model__learning_rate':[0.05,0.1]}),
        'GradientBoosting': (pipe_tree(GradientBoostingClassifier(random_state=SEED)),
                             {'model__n_estimators':[100,200],'model__max_depth':[2,3]}),
        'LogReg':           (pipe_lin(LogisticRegression(max_iter=2000, class_weight='balanced',
                                                          random_state=SEED,
                                                          multi_class='multinomial' if n_classes>2 else 'ovr')),
                             {'model__C':[0.1,1.0,10.0]}),
    }

def evaluate(X_train, y_train, groups_train, X_test, y_test,
             n_classes, select_on='inner_cv_f1'):
    """Train 4 classifiers with StratifiedGroupKFold CV; evaluate on test set.
    Returns dict[model_name] = {acc, f1, logloss, brier, train_cv_f1, model, y_prob}
    plus 'selected': name of model picked (by inner-CV macro-F1, not test F1)."""
    from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
    from sklearn.metrics import (accuracy_score, f1_score, log_loss, brier_score_loss,
                                 confusion_matrix, classification_report)
    cv = StratifiedGroupKFold(n_splits=min(3, max(2, pd.Series(y_train).value_counts().min())),
                              shuffle=True, random_state=SEED)
    results = {}
    for name, (pipe, grid) in build_classifiers(n_classes).items():
        try:
            gs = GridSearchCV(pipe, grid, scoring='f1_macro', cv=cv, n_jobs=1, refit=True)
            gs.fit(X_train, y_train, groups=groups_train)
        except Exception as e:
            results[name] = {'error': str(e)}; continue
        y_pred = gs.predict(X_test)
        try: y_prob = gs.predict_proba(X_test)
        except Exception: y_prob = None
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average='macro', zero_division=0)
        # multiclass brier = mean sum of squared errors across classes
        if y_prob is not None:
            model_labels = list(gs.best_estimator_.classes_)
            try:
                ll = log_loss(y_test, y_prob, labels=model_labels)
            except Exception:
                ll = np.nan
            y_onehot = np.zeros_like(y_prob)
            for i, lab in enumerate(y_test):
                if lab in model_labels:
                    y_onehot[i, model_labels.index(lab)] = 1
                # else: all-zero row => contributes the full Brier mass for unseen class
            brier = float(np.mean(np.sum((y_prob - y_onehot)**2, axis=1)))
        else:
            ll, brier = np.nan, np.nan
        results[name] = {
            'acc': acc, 'f1_macro': f1, 'log_loss': ll, 'brier': brier,
            'train_cv_f1': gs.best_score_, 'best_params': gs.best_params_,
            'y_pred': y_pred, 'y_prob': y_prob, 'model': gs.best_estimator_,
        }
    # select by inner-CV F1 (NOT by test F1)
    valid = {n: r for n, r in results.items() if 'error' not in r}
    if valid:
        results['selected'] = max(valid, key=lambda n: valid[n]['train_cv_f1'])
    return results

def bootstrap_ci(y_true, y_pred, metric, n_boot=1000, seed=SEED):
    """95% CI for a scoring function metric(y_true, y_pred)."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores = []
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(set(y_true[idx])) < 2 and metric.__name__ != 'accuracy_score':
            continue
        try:
            scores.append(metric(y_true[idx], y_pred[idx]))
        except Exception:
            pass
    if not scores: return (np.nan, np.nan)
    return float(np.quantile(scores, .025)), float(np.quantile(scores, .975))
