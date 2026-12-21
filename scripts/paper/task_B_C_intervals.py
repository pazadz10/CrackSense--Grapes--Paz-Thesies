"""Paper revision Round 3 — Task B (uncertainty intervals) + Task C (class distributions)."""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist, f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import (ROOT, SEED, load_monthly, load_daily, load_cracking, load_yearly_info,
                      build_weekly_matrix, run_fcm, stage_features, monthly_cross_target,
                      evaluate)
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
import warnings; warnings.filterwarnings('ignore')

OUT_R = os.path.join(ROOT, 'results', 'paper', 'round3'); os.makedirs(OUT_R, exist_ok=True)
print('=== Task B — uncertainty intervals ===\n')

monthly = load_monthly()
# Round-2 date fix
mask_bug = (monthly['Study year']==2025) & (monthly['Flight date'].dt.year != 2025)
if mask_bug.any():
    monthly.loc[mask_bug, 'Flight date'] = monthly.loc[mask_bug, 'Flight date'].apply(
        lambda d: d.replace(year=2025) if pd.notna(d) else d)

# ── SWP phenotype labels (same ordering as Fig 5) ────────────────────
swp_out, cntr, *_ = run_fcm(build_weekly_matrix(monthly,'SWP'), 3, week_cols=list(range(1,16)))
cm = cntr.mean(axis=1); order = np.argsort(-cm)
PHEN_NAMES = ['Sustained high','Deficit–recovery','Sustained low']
name_map = {int(order[i]): PHEN_NAMES[i] for i in range(3)}
swp_lbl = swp_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = swp_lbl['VineID_season'].str.rsplit('_', n=1, expand=True)
swp_lbl['VineID'] = parts[0]; swp_lbl['Year'] = parts[1].astype(int)
swp_lbl['Profile'] = swp_lbl['Cluster'].map(name_map)

# ── Outcomes ────────────────────────────────────────────────────────
firm_long = (monthly[['VineID','Study year','Flight date','Firmness (N)']]
             .dropna(subset=['Firmness (N)','VineID','Study year']))
final_firm = (firm_long.sort_values(['VineID','Study year','Flight date'])
              .groupby(['VineID','Study year'], as_index=False).tail(1)
              .rename(columns={'Firmness (N)':'Firmness','Study year':'Year'}))
yld = load_yearly_info()[['VineID','Year','TotalWeight','BerryWeight','ClustersPerVine']]
lastHC, lastSev = load_cracking()

OUTCOMES = [
    ('BerryWeight','Berry weight (g)',      yld[['VineID','Year','BerryWeight']]),
    ('Firmness',   'End-of-season firmness (N)', final_firm[['VineID','Year','Firmness']]),
    ('HealthyPct', 'Healthy clusters (%)',  lastHC.rename(columns={'HC':'HealthyPct'})),
    ('Severity',   'Fruit-damage severity index', lastSev.rename(columns={'Sev':'Severity'})),
]

def ci_t(x, alpha=0.05):
    x = np.asarray(x, dtype=float); n = len(x)
    if n < 2: return np.nan, np.nan, np.nan
    m, sd = x.mean(), x.std(ddof=1)
    se = sd / np.sqrt(n)
    h = se * t_dist.ppf(1 - alpha/2, df=n-1)
    return m, m-h, m+h

def eta2(groups):
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g)*(np.mean(g)-grand)**2 for g in groups)
    ssw = sum(((g-np.mean(g))**2).sum() for g in groups)
    return ssb/(ssb+ssw) if (ssb+ssw)>0 else np.nan

def bootstrap_eta2(y, groups_arr, n_boot=2000, seed=SEED):
    rng = np.random.RandomState(seed); n = len(y); scores = []
    y = np.asarray(y, dtype=float); g = np.asarray(groups_arr)
    uniq = np.unique(g)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yb = y[idx]; gb = g[idx]
        parts = [yb[gb==u] for u in uniq if (gb==u).sum() >= 2]
        if len(parts) < 2: continue
        scores.append(eta2(parts))
    return float(np.quantile(scores, 0.025)), float(np.quantile(scores, 0.975))

mean_ci_rows = []
tukey_rows   = []
eta2_rows    = []
for col, label, df in OUTCOMES:
    mg = swp_lbl.merge(df, on=['VineID','Year']).dropna(subset=[col,'Profile'])
    # Per-phenotype mean + 95% CI
    for p in PHEN_NAMES:
        x = mg.loc[mg['Profile']==p, col].astype(float).values
        m, lo, hi = ci_t(x)
        mean_ci_rows.append({'outcome':col,'label':label,'phenotype':p,'n':len(x),
                             'mean':round(float(m),3) if not pd.isna(m) else np.nan,
                             'ci_lo':round(float(lo),3) if not pd.isna(lo) else np.nan,
                             'ci_hi':round(float(hi),3) if not pd.isna(hi) else np.nan})
    # Tukey mean differences with 95% CI
    try:
        tk = pairwise_tukeyhsd(mg[col].astype(float), mg['Profile'].astype(str), alpha=0.05)
        for row in tk.summary().data[1:]:
            tukey_rows.append({'outcome':col,'group1':row[0],'group2':row[1],
                               'meandiff':round(float(row[2]),3),
                               'ci_lo':round(float(row[4]),3),'ci_hi':round(float(row[5]),3),
                               'p_adj':round(float(row[3]),4),'reject':bool(row[6])})
    except Exception as e:
        print(f'Tukey failed for {col}: {e}')
    # η² point estimate + 95% bootstrap CI
    groups = [mg.loc[mg['Profile']==p, col].astype(float).values for p in PHEN_NAMES]
    eta2_point = eta2(groups)
    eta2_lo, eta2_hi = bootstrap_eta2(mg[col].astype(float).values, mg['Profile'].astype(str).values)
    eta2_rows.append({'outcome':col,'label':label,
                      'eta2':round(eta2_point,3),
                      'eta2_ci_lo':round(eta2_lo,3),'eta2_ci_hi':round(eta2_hi,3)})
    print(f'  {label}: η² = {eta2_point:.3f} [{eta2_lo:.2f}, {eta2_hi:.2f}]')

pd.DataFrame(mean_ci_rows).to_csv(os.path.join(OUT_R,'outcome_means_ci.csv'), index=False)
pd.DataFrame(tukey_rows).to_csv(os.path.join(OUT_R,'tukey_mean_diffs.csv'), index=False)
pd.DataFrame(eta2_rows).to_csv(os.path.join(OUT_R,'eta2_bootstrap_ci.csv'), index=False)

# ── Table 16 CI ─────────────────────────────────────────────────────
# Table 16 setup: train on 2023+2024, test on 2025, with the 4 models + 24+4 features,
# using TreeID_clean (notebook pipeline) — follow the exact Table 16 reproduce script.
import re
def clean_treeid_cap(x):
    if pd.isnull(x): return None
    s = str(x).strip().lower().replace(' ', '')
    s = re.sub(r'[_-](e|w)$', '', s)
    return s.capitalize()

def parse_mixed_date(s):
    if pd.isnull(s) or str(s).strip() in ('', 'nan', 'NaT'): return pd.NaT
    parts = str(s).strip().split('.')
    if len(parts) != 3: return pd.to_datetime(s, errors='coerce')
    d, m, y = parts
    if len(y) == 2: y = '20' + y
    try: return pd.to_datetime(f'{int(d):02d}.{int(m):02d}.{y}', format='%d.%m.%Y')
    except Exception: return pd.NaT

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

DB = os.path.join(ROOT, 'data', 'WP3_DataBase_2025.xlsx')
RES = os.path.join(ROOT, 'results')

daily_nb = pd.read_excel(DB, sheet_name='Sensor daily measurement')
daily_nb.columns = daily_nb.columns.str.strip()
daily_nb = daily_nb.dropna(subset=['Study year'])
daily_nb['Date'] = pd.to_datetime(daily_nb['Date'], errors='coerce')
daily_nb['TreeID_clean'] = daily_nb['TreeID'].apply(clean_treeid_cap)
daily_nb['Study year'] = daily_nb['Study year'].astype(int)
daily_nb['MDS_fixed'] = np.where(daily_nb['Study year']==2023, daily_nb['MDS']*1000, daily_nb['MDS'])
daily_nb = daily_nb[(daily_nb['Date'].dt.month>=5) &
                    ((daily_nb['Date'].dt.month<10) |
                     ((daily_nb['Date'].dt.month==10)&(daily_nb['Date'].dt.day<=1)))].copy()
def assign_stage(d):
    m, dd = d.month, d.day
    if (m == 5) or (m == 6) or (m == 7 and dd <= 20): return 'FruitSet'
    if (m == 7 and dd > 20) or (m == 8 and dd <= 25): return 'Veraison'
    if (m == 8 and dd > 25) or (m == 9) or (m == 10 and dd <= 1): return 'Harvest'
    return None
daily_nb['Stage'] = daily_nb['Date'].apply(assign_stage)
monthly_nb = pd.read_excel(DB, sheet_name=' Field Monthly measurements')
monthly_nb.columns = monthly_nb.columns.str.strip()
monthly_nb['TreeID_clean'] = monthly_nb['TreeID'].apply(clean_treeid_cap)
monthly_nb['Flight date']  = monthly_nb['Flight date'].apply(parse_mixed_date)
monthly_nb['Study year']   = pd.to_numeric(monthly_nb['Study year'], errors='coerce').astype('Int64')

FEATURE_CONFIG_NB = {
    'MDS_fixed':['mean','std'], 'Trunk growth':['mean'],
    'Accumulated trunk Growth':['delta'],
    'Soil moisture 20cm':['mean','delta'], 'Soil moisture40cm':['mean','delta'],
}
STAGES_NB = ['FruitSet','Veraison','Harvest']
def build_stage_feats(d):
    rows = []
    for (tree, year), g in d.dropna(subset=['Stage','TreeID_clean']).groupby(['TreeID_clean','Study year']):
        row = {'TreeID_clean':tree, 'Study year':int(year)}
        for st in STAGES_NB:
            sub = g[g['Stage']==st]
            for s, stats in FEATURE_CONFIG_NB.items():
                if s not in sub.columns: continue
                vals = sub[s].dropna(); base = f'{s}__{st}'
                if vals.empty:
                    for ss in stats: row[f'{base}__{ss}'] = np.nan
                    continue
                if 'mean' in stats: row[f'{base}__mean'] = vals.mean()
                if 'std'  in stats: row[f'{base}__std']  = vals.std()
                if 'delta'in stats: row[f'{base}__delta']= vals.iloc[-1] - vals.iloc[0]
        rows.append(row)
    f = pd.DataFrame(rows); f['TreeID_season'] = f['TreeID_clean']+'_'+f['Study year'].astype(str)
    return f
stage_nb = build_stage_feats(daily_nb)

def build_monthly_agg(m, col, prefix):
    df = m[['TreeID_clean','Study year',col]].dropna(subset=[col])
    if df.empty: return pd.DataFrame(columns=['TreeID_clean','Study year'])
    agg = {f'{prefix}__{k}': (col, v) for k, v in
           {'mean_m':'mean','std_m':'std','max_m':'max','min_m':'min'}.items()}
    return df.groupby(['TreeID_clean','Study year']).agg(**agg).reset_index()

swp_mth = build_monthly_agg(monthly_nb, 'SWP', 'SWP')
sc_mth  = build_monthly_agg(monthly_nb, 'Stotmatal CondUctance', 'SC')
swp_cl  = pd.read_csv(os.path.join(RES,'SWP_allyears_3clusters.csv'), index_col=0)
sc_cl   = pd.read_csv(os.path.join(RES,'SC_allyears_3clusters.csv'), index_col=0)

def lbls(df, name):
    d = df[['Cluster']].reset_index().rename(columns={'index':'TreeID_season'})
    p = d['TreeID_season'].str.rsplit('_', n=1, expand=True)
    d['TreeID_clean'] = p[0]; d['Study year'] = p[1].astype(int)
    return d.rename(columns={'Cluster':f'{name}_cluster'})

def merge(stage, lbl, c, extras):
    m = stage.merge(lbl[['TreeID_clean','Study year',c]], on=['TreeID_clean','Study year'],
                     how='inner').dropna(subset=[c])
    for e in extras: m = m.merge(e, on=['TreeID_clean','Study year'], how='left')
    return m
swp_ds = merge(stage_nb, lbls(swp_cl,'SWP'), 'SWP_cluster', [sc_mth])
sc_ds  = merge(stage_nb, lbls(sc_cl,'SC'),   'SC_cluster',  [swp_mth])

def build_pipes(nc):
    xgbk = dict(random_state=42, verbosity=0, eval_metric='logloss' if nc==2 else 'mlogloss',
                objective='binary:logistic' if nc==2 else 'multi:softprob',
                reg_alpha=0.5, reg_lambda=1.0)
    if nc > 2: xgbk['num_class'] = nc
    return {
        'Random Forest':(Pipeline([('imp',SimpleImputer(strategy='mean')),
                                     ('m',RandomForestClassifier(random_state=42, class_weight='balanced'))]),
                         {'m__n_estimators':[100,200],'m__max_depth':[2,3,5],'m__min_samples_leaf':[3,5]}),
        'XGBoost':      (Pipeline([('imp',SimpleImputer(strategy='mean')),
                                     ('m',XGBClassifier(**xgbk))]),
                         {'m__n_estimators':[100,200],'m__max_depth':[2,3],'m__learning_rate':[0.03,0.05]}),
        'Gradient Boosting':(Pipeline([('imp',SimpleImputer(strategy='mean')),
                                         ('m',GradientBoostingClassifier(random_state=42))]),
                             {'m__n_estimators':[100,200],'m__max_depth':[2,3],
                              'm__learning_rate':[0.03,0.05],'m__min_samples_leaf':[3,5]}),
        'Logistic Regression':(Pipeline([('imp',SimpleImputer(strategy='mean')),
                                           ('sc',StandardScaler()),
                                           ('m',LogisticRegression(multi_class='auto',max_iter=2000,
                                                                     class_weight='balanced',solver='lbfgs'))]),
                               {'m__C':[0.01,0.1,1.0,10.0]}),
    }

META = ['TreeID_clean','Study year','TreeID_season']
def table16_run(ds, label_col):
    feat = [c for c in ds.columns if c not in META+[label_col]]
    X = ds[feat]
    y = ds[label_col].astype(int)
    mask_tr = ds['Study year'].isin([2023,2024])
    mask_te = ds['Study year']==2025
    X_tr, y_tr, g_tr = X[mask_tr], y[mask_tr], ds.loc[mask_tr,'TreeID_clean']
    X_te, y_te       = X[mask_te], y[mask_te]
    nc = y_tr.nunique()
    nsp = max(2, min(5, y_tr.value_counts().min(), g_tr.nunique()))
    cv = StratifiedGroupKFold(n_splits=nsp, shuffle=True, random_state=42)
    res = {}
    for name, (pipe, g) in build_pipes(nc).items():
        grid = GridSearchCV(pipe, g, cv=cv, scoring='f1_macro', n_jobs=-1)
        grid.fit(X_tr, y_tr, groups=g_tr)
        yp = grid.predict(X_te)
        res[name] = {'y_pred':yp, 'y_test':y_te.values,
                     'acc':accuracy_score(y_te, yp),
                     'f1':f1_score(y_te, yp, average='macro')}
    return res

def bci(y_true, y_pred, metric, n_boot=2000, seed=SEED):
    rng = np.random.RandomState(seed); n = len(y_true); scores = []
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        try: scores.append(metric(y_true[idx], y_pred[idx]))
        except Exception: pass
    return float(np.quantile(scores, 0.025)), float(np.quantile(scores, 0.975))

print('\n--- Table 16 CIs ---')
t16_rows = []
for tgt, ds, lc in [('SWP', swp_ds, 'SWP_cluster'), ('SC', sc_ds, 'SC_cluster')]:
    res = table16_run(ds, lc)
    for name, r in res.items():
        acc_lo, acc_hi = bci(r['y_test'], r['y_pred'], accuracy_score)
        f1_lo, f1_hi   = bci(r['y_test'], r['y_pred'],
                             lambda y, p: f1_score(y, p, average='macro', zero_division=0))
        t16_rows.append({'target':tgt,'model':name,
                         'acc':round(r['acc'],3),
                         'acc_ci_lo':round(acc_lo,3),'acc_ci_hi':round(acc_hi,3),
                         'macro_f1':round(r['f1'],3),
                         'f1_ci_lo':round(f1_lo,3),'f1_ci_hi':round(f1_hi,3)})
        print(f'  [{tgt} {name}] acc={r["acc"]:.3f} [{acc_lo:.2f}, {acc_hi:.2f}]  '
              f'f1={r["f1"]:.3f} [{f1_lo:.2f}, {f1_hi:.2f}]')
pd.DataFrame(t16_rows).to_csv(os.path.join(OUT_R,'table16_ci.csv'), index=False)

# ===========================================================================
# Task C — class distributions
# ===========================================================================
print('\n=== Task C — class distributions ===\n')

def class_counts(labels, mask, name, target):
    sub = labels[mask]
    cnt = sub.groupby('Profile').size().reindex(PHEN_NAMES, fill_value=0).to_dict()
    cnt = {k:int(v) for k,v in cnt.items()}
    cnt.update({'subset':name,'target':target,'n_total':int(mask.sum())})
    return cnt

# SWP + SC labels (same ordering)
sc_out, sc_cntr, *_ = run_fcm(build_weekly_matrix(monthly,'Stotmatal CondUctance'), 3,
                               week_cols=[5,6,7,8,9,10,11,12,13,14])
cm_sc = sc_cntr.mean(axis=1); order_sc = np.argsort(-cm_sc)
SC_NAMES = ['High conductance','Intermediate','Low conductance']
sc_lbl = sc_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = sc_lbl['VineID_season'].str.rsplit('_', n=1, expand=True)
sc_lbl['VineID'] = parts[0]; sc_lbl['Year'] = parts[1].astype(int)
sc_lbl['Profile'] = sc_lbl['Cluster'].map({int(order_sc[i]):SC_NAMES[i] for i in range(3)})

rows = []
for tgt, lbl, names in [('SWP', swp_lbl, PHEN_NAMES), ('SC', sc_lbl, SC_NAMES)]:
    # 2023–2024 training subset
    tr_mask = lbl['Year'].isin([2023,2024])
    # Hold-out within training: 80/20 tree-grouped (same as Fig 16 setup)
    from sklearn.model_selection import GroupShuffleSplit
    tr_only = lbl[tr_mask]
    if len(tr_only):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        tr_idx, ho_idx = next(gss.split(tr_only, tr_only['Cluster'], groups=tr_only['VineID']))
        ho_mask = pd.Series(False, index=lbl.index)
        ho_mask.loc[tr_only.index[ho_idx]] = True
        tr_train_mask = pd.Series(False, index=lbl.index)
        tr_train_mask.loc[tr_only.index[tr_idx]] = True
    # 2025 test
    te_mask = lbl['Year']==2025
    # Split A (test 2023)
    A_tr_mask = lbl['Year'].isin([2024,2025])
    A_te_mask = lbl['Year']==2023
    # Replace Profile with proper names
    lbl_use = lbl.copy()
    lbl_use['Profile'] = lbl_use['Cluster'].map(
        {int(order_sc[i]):SC_NAMES[i] for i in range(3)} if tgt=='SC'
        else {int(order[i]):PHEN_NAMES[i] for i in range(3)})
    def _cnt(mask, nm):
        sub = lbl_use[mask]
        c = sub.groupby('Profile').size().reindex(names, fill_value=0).to_dict()
        c = {k:int(v) for k,v in c.items()}
        c.update({'target':tgt,'subset':nm,'n_total':int(mask.sum())})
        return c
    rows.append(_cnt(tr_mask,          'Training (2023+2024)'))
    rows.append(_cnt(tr_train_mask,    'Training — 80/20 train portion'))
    rows.append(_cnt(ho_mask,          'Training — 80/20 hold-out portion'))
    rows.append(_cnt(te_mask,          '2025 test'))
    rows.append(_cnt(A_tr_mask,        'Split A — training (2024+2025)'))
    rows.append(_cnt(A_te_mask,        'Split A — test (2023)'))

class_tbl = pd.DataFrame(rows)
# Reorder columns
ordered_cols = ['target','subset','n_total'] + PHEN_NAMES + SC_NAMES
class_tbl = class_tbl.reindex(columns=[c for c in ordered_cols if c in class_tbl.columns])
class_tbl.to_csv(os.path.join(OUT_R,'class_distribution.csv'), index=False)
print(class_tbl.to_string(index=False))
print('\nDone Tasks B + C')
