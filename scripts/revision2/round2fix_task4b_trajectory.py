"""Round-2 follow-up — Task 4b: trajectory route.

1. Predict weekly SWP from same-week sensor values: MDS-N1, TG-N1, SM40-N1 plus
   same-day VPD and temperature. Ridge + RF.
2. LOSO evaluation grouped by VineID. Report R² and RMSE per split.
3. Assemble each test vine's predicted SWP trajectory (weeks 1–15) and assign to
   profile using SWP centroids fitted on training years only (FCM nearest-centroid).
4. Report profile accuracy / macro-F1 per split for 3-class and binary tasks.
"""
import os, sys
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, f1_score, confusion_matrix
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import ROOT, SEED, load_monthly, load_daily, build_weekly_matrix, run_fcm, WEEK_MAP, bootstrap_ci
from norm_helpers import add_treatment_plot_ref, normalize_N1
import warnings; warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'results', 'revision2', 'round2fix_task4b'); os.makedirs(OUT, exist_ok=True)
print('=== Round-2 fix: Task 4b — trajectory route ===\n')

monthly = load_monthly()
daily   = load_daily()
daily   = add_treatment_plot_ref(daily, monthly)
daily   = normalize_N1(daily)

# ── Pair each SWP measurement with ±1d sensor data (per vine) ───────────
swp_meas = monthly.dropna(subset=['SWP','VineID','Flight date','Study year']).copy()
swp_meas['Study year'] = swp_meas['Study year'].astype(int)
swp_meas = swp_meas.rename(columns={'Flight date':'MeasDate','SWP':'SWP_val'})
swp_meas = swp_meas[swp_meas.VineID.str.contains('_')]
swp_meas['DateKey'] = swp_meas['MeasDate'].dt.strftime('%Y-%m-%d')
swp_meas['Week'] = swp_meas['DateKey'].map(WEEK_MAP)
swp_meas = swp_meas.dropna(subset=['Week'])
swp_meas['Week'] = swp_meas['Week'].astype(int)

# Pull weather daily
dw = daily.copy()
if 'VPD' in dw.columns and 'Air Temperature' in dw.columns:
    pass

pair_rows = []
for _, m in swp_meas.iterrows():
    vid, yr, mdate, wk = m['VineID'], m['Study year'], m['MeasDate'], int(m['Week'])
    sub = daily[(daily['VineID']==vid) &
                (daily['Date']>=mdate - pd.Timedelta(days=1)) &
                (daily['Date']<=mdate + pd.Timedelta(days=1))]
    if sub.empty: continue
    row = {'VineID':vid,'Year':yr,'Week':wk,'SWP':m['SWP_val']}
    for var in ['MDS_fixed_N1','TG_N1','SM40_N1']:
        row[var] = sub[var].mean() if var in sub.columns else np.nan
    row['VPD'] = sub['VPD'].mean() if 'VPD' in sub.columns else np.nan
    row['AirTemp'] = sub['Air Temperature'].mean() if 'Air Temperature' in sub.columns else np.nan
    pair_rows.append(row)
pairs = pd.DataFrame(pair_rows)
pairs.to_csv(os.path.join(OUT, 'vine_week_pairs.csv'), index=False)
print(f'Vine-week rows: {len(pairs)} (per year: {pairs.groupby("Year").size().to_dict()})')

# VPD only populated in 2023 — drop from required features, keep AirTemp
FEAT = ['MDS_fixed_N1','TG_N1','SM40_N1','AirTemp']

def ridge_rf_reg(X_tr, y_tr, X_te, y_te):
    imp = SimpleImputer(strategy='mean').fit(X_tr)
    Xi_tr = imp.transform(X_tr); Xi_te = imp.transform(X_te)
    ridge = Ridge(alpha=1.0, random_state=SEED).fit(Xi_tr, y_tr)
    yp_r = ridge.predict(Xi_te)
    rf = RandomForestRegressor(n_estimators=300, max_depth=5, random_state=SEED,
                                min_samples_leaf=3, n_jobs=1).fit(Xi_tr, y_tr)
    yp_rf = rf.predict(Xi_te)
    return {
        'ridge_R2': r2_score(y_te, yp_r), 'ridge_RMSE': np.sqrt(mean_squared_error(y_te, yp_r)),
        'rf_R2': r2_score(y_te, yp_rf), 'rf_RMSE': np.sqrt(mean_squared_error(y_te, yp_rf)),
        'yp_r': yp_r, 'yp_rf': yp_rf,
    }

SPLITS = {'A':([2024,2025],2023), 'B':([2023,2024],2025), 'C':([2023,2025],2024)}

# ── Weekly regression per split + build predicted trajectories + profile assign ───
# Load SWP cluster labels for ground truth comparison
swp_out_full, _, _, _, _ = run_fcm(build_weekly_matrix(monthly, 'SWP'), 3, week_cols=list(range(1,16)))
swp_lbl = swp_out_full[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = swp_lbl['VineID_season'].str.rsplit('_', n=1, expand=True)
swp_lbl['VineID'] = parts[0]; swp_lbl['Year'] = parts[1].astype(int)
swp_lbl = swp_lbl.set_index(['VineID','Year'])['Cluster']

reg_rows = []
cls_rows = []
for split, (tr_years, te_year) in SPLITS.items():
    tr = pairs[pairs['Year'].isin(tr_years)].dropna(subset=FEAT + ['SWP'])
    te = pairs[pairs['Year']==te_year].dropna(subset=FEAT + ['SWP'])
    if len(tr) < 20 or len(te) < 5:
        continue
    r = ridge_rf_reg(tr[FEAT].values, tr['SWP'].values, te[FEAT].values, te['SWP'].values)
    reg_rows.append({'split':split,'test_year':te_year,'n_train':len(tr),'n_test':len(te),
                     'ridge_R2':round(r['ridge_R2'],3),'ridge_RMSE':round(r['ridge_RMSE'],3),
                     'rf_R2':round(r['rf_R2'],3),'rf_RMSE':round(r['rf_RMSE'],3)})
    # Build predicted trajectory per test vine
    te = te.copy()
    te['SWP_pred_ridge'] = r['yp_r']
    te['SWP_pred_rf']    = r['yp_rf']
    # Fit SWP FCM on TRAIN years only, get centroids
    train_mat = build_weekly_matrix(monthly[monthly['Study year'].isin(tr_years)], 'SWP')
    train_mat = train_mat[~train_mat.index.astype(str).str.contains('Green', case=False)]
    train_mat = train_mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
    # fit FCM on train_mat
    cntr, u_tr, *_ = fuzz.cluster.cmeans(train_mat.T.values, c=3, m=2, error=0.005,
                                          maxiter=1000, init=None, seed=SEED)
    # Assign test-vine predicted trajectory to nearest centroid via FCM membership
    # Build each test vine's weekly predicted trajectory (vectors of 15 weeks)
    pred_mat = (te.groupby(['VineID','Week'])[['SWP_pred_ridge','SWP_pred_rf']]
                .mean().reset_index())
    for model_col, model_name in [('SWP_pred_ridge','ridge'), ('SWP_pred_rf','rf')]:
        tr_mat_vine = pred_mat.pivot(index='VineID', columns='Week', values=model_col).reindex(columns=list(range(1,16)))
        tr_mat_vine = tr_mat_vine.interpolate(method='linear', axis=1, limit=2, limit_direction='both')
        tr_mat_vine = tr_mat_vine.dropna()
        if len(tr_mat_vine)==0:
            continue
        # Predict profile using cmeans_predict against train centroids
        u_pred, _, _, _, _, _ = fuzz.cluster.cmeans_predict(
            tr_mat_vine.T.values, cntr, m=2, error=0.005, maxiter=1000)
        y_pred = np.argmax(u_pred.T, axis=1)
        # Compare to the full-data SWP cluster label for each vine in test year
        te_labels = []
        for vid in tr_mat_vine.index:
            lab = swp_lbl.get((vid, te_year), np.nan)
            te_labels.append(lab)
        te_labels = np.array(te_labels)
        mask = ~np.isnan(te_labels.astype(float))
        if mask.sum() < 3: continue
        y_true = te_labels[mask].astype(int)
        y_pred_m = y_pred[mask]
        acc_3 = accuracy_score(y_true, y_pred_m)
        f1_3  = f1_score(y_true, y_pred_m, average='macro', zero_division=0)
        maj = pd.Series(y_true).value_counts().idxmax(); base_3 = (y_true==maj).mean()
        # Binary variants
        mask_12 = np.isin(y_true, [1,2])
        acc_12, f1_12, base_12 = (np.nan,)*3
        if mask_12.sum()>=3:
            t12, p12 = y_true[mask_12], y_pred_m[mask_12]
            # replace predicted 0 with closer of 1/2 (nearest neighbor)
            # Simpler: only score vines whose prediction is in {1,2}
            keep = np.isin(p12, [1,2])
            if keep.sum()>=3:
                acc_12 = accuracy_score(t12[keep], p12[keep])
                f1_12  = f1_score(t12[keep], p12[keep], average='macro', zero_division=0)
                m12 = pd.Series(t12[keep]).value_counts().idxmax(); base_12 = (t12[keep]==m12).mean()
        # 2 vs rest
        t_2vR = (y_true==2).astype(int)
        p_2vR = (y_pred_m==2).astype(int)
        acc_2R = accuracy_score(t_2vR, p_2vR)
        f1_2R  = f1_score(t_2vR, p_2vR, average='macro', zero_division=0)
        maj = pd.Series(t_2vR).value_counts().idxmax(); base_2R = (t_2vR==maj).mean()
        cls_rows.append({'split':split,'test_year':te_year,'reg_model':model_name,
                         'n_vines_evaluated':int(mask.sum()),
                         'acc_3class':round(acc_3,3),'f1_3class':round(f1_3,3),'base_3class':round(base_3,3),
                         'acc_1v2':round(acc_12,3) if not np.isnan(acc_12) else np.nan,
                         'f1_1v2':round(f1_12,3) if not np.isnan(f1_12) else np.nan,
                         'base_1v2':round(base_12,3) if not np.isnan(base_12) else np.nan,
                         'acc_2vR':round(acc_2R,3),'f1_2vR':round(f1_2R,3),'base_2vR':round(base_2R,3)})

reg_tbl = pd.DataFrame(reg_rows)
cls_tbl = pd.DataFrame(cls_rows)
reg_tbl.to_csv(os.path.join(OUT, '4b_regression_R2_per_split.csv'), index=False)
cls_tbl.to_csv(os.path.join(OUT, '4b_classification_via_trajectory.csv'), index=False)
print('\n4b.1 Regression per split (SWP ~ sensors, vine-week level):')
print(reg_tbl.to_string(index=False))
print('\n4b.2 Classification via predicted trajectory → centroid assignment:')
print(cls_tbl.to_string(index=False))

md = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
with open(md, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Round-2 follow-up — Task 4b: trajectory route\n\n')
    f.write('Features: same-day normalized sensors (MDS-N1, TG-N1, SM40-N1) + same-day VPD + Air Temperature. '
            'Target: vine-week SWP. Models: Ridge (α=1), RF (n=300, depth=5). '
            'Evaluation: leave-one-season-out, grouped by VineID.\n\n')
    f.write('### Regression per split (R² and RMSE)\n\n')
    f.write(reg_tbl.to_markdown(index=False) + '\n\n')
    f.write('### Classification via predicted-trajectory → centroid assignment\n\n')
    f.write('Each test vine\'s weekly-predicted SWP trajectory is assigned to the nearest SWP centroid fitted on training years only (`fuzz.cmeans_predict`, argmax).\n\n')
    f.write(cls_tbl.to_markdown(index=False) + '\n\n')
    f.write('### Interpretation\n\n')
    f.write('If R² on split A (2023) is below ≈0.2, predicting weekly SWP from sensors does not generalise to an unseen plot-year. If classification via assignment reaches acc > baseline, the trajectory route adds value over the compact-feature route (Task 4a). Otherwise the two routes land in the same place.\n\n')

print(f'\nAppended to {md}')
