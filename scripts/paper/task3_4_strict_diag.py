"""Paper revision — Task 3 (strict clustering without 2025) + Task 4 (cluster diagnostics)."""
import os, sys
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from numpy.linalg import norm
from sklearn.metrics import adjusted_rand_score, accuracy_score, f1_score, log_loss, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import (ROOT, SEED, load_monthly, load_daily, build_weekly_matrix, run_fcm,
                      stage_features, monthly_cross_target, evaluate)
import warnings; warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'results', 'paper'); os.makedirs(OUT, exist_ok=True)
print('=== Task 3 — strict clustering without 2025 ===\n')

monthly = load_monthly()

def strict_clusters(col, weeks, k=3):
    """Fit FCM on 2023+2024 only, assign 2025 via cmeans_predict."""
    mat = build_weekly_matrix(monthly, col)[weeks]
    mat = mat[~mat.index.astype(str).str.contains('Green', case=False)]
    mat_i = mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
    years = mat_i.index.str.rsplit('_', n=1).str[-1].astype(int)
    train = mat_i[years.isin([2023, 2024])]
    # IQR outlier on training years
    mc = train.mean(axis=0)
    d  = train.apply(lambda r: norm(r.values-mc.values), axis=1)
    Q1,Q3 = d.quantile(.25), d.quantile(.75); IQR = Q3-Q1
    train_f = train[d <= Q3+IQR]
    cntr, u_tr, *_ = fuzz.cluster.cmeans(train_f.T.values, c=k, m=2, error=0.005,
                                          maxiter=1000, init=None, seed=SEED)
    train_lbl = np.argmax(u_tr.T, axis=1)
    strict = pd.DataFrame({'Cluster': train_lbl}, index=train_f.index)
    # assign 2025 via nearest centroid (cmeans_predict)
    test = mat_i[years==2025]
    if len(test):
        u2, _, _, _, _, _ = fuzz.cluster.cmeans_predict(test.T.values, cntr, m=2,
                                                        error=0.005, maxiter=1000)
        test_lbl = np.argmax(u2.T, axis=1)
        test_mem = u2.T
        test_df = pd.DataFrame({'Cluster': test_lbl}, index=test.index)
        for i in range(k):
            test_df[f'Membership_{i}'] = test_mem[:, i]
        strict_all = pd.concat([strict, test_df])
    else:
        strict_all = strict
    return strict_all, cntr, u_tr

# POOLED (for comparison)
swp_pooled, *_  = run_fcm(build_weekly_matrix(monthly, 'SWP'), 3, week_cols=list(range(1,16)))
sc_pooled,  *_  = run_fcm(build_weekly_matrix(monthly, 'Stotmatal CondUctance'), 3, week_cols=[5,6,7,8,9,10,11,12,13,14])

# STRICT (fit on 23-24 only, apply to 2025)
swp_strict, swp_cntr_s, _ = strict_clusters('SWP', list(range(1,16)), 3)
sc_strict,  sc_cntr_s,  _ = strict_clusters('Stotmatal CondUctance', [5,6,7,8,9,10,11,12,13,14], 3)
swp_strict.to_csv(os.path.join(OUT, 'SWP_strict_clusters.csv'))
sc_strict.to_csv(os.path.join(OUT, 'SC_strict_clusters.csv'))

def agreement_2025(pooled, strict, label):
    p = pooled[['Cluster']].reset_index()
    s = strict[['Cluster']].reset_index().rename(columns={'index':'_ts', 'Cluster':'Cluster_s'})
    p = p.rename(columns={'_ts':'_ts', 'Cluster':'Cluster_p'})
    mrg = p.merge(s, on='_ts', how='inner')
    # 2025 only
    mrg['Year'] = mrg['_ts'].str.rsplit('_', n=1).str[-1].astype(int)
    mrg25 = mrg[mrg['Year']==2025]
    n = len(mrg25)
    # raw match: 2025 only
    raw_match = (mrg25['Cluster_p']==mrg25['Cluster_s']).sum()
    # ARI across 2025
    ari = adjusted_rand_score(mrg25['Cluster_p'], mrg25['Cluster_s']) if n>1 else np.nan
    print(f'{label} 2025 agreement: n={n}, raw match={raw_match}/{n} ({100*raw_match/n:.1f}%), ARI={ari:.3f}')
    return {'target':label, 'n_2025':n,
            'raw_match_pct':round(100*raw_match/n,1) if n else np.nan,
            'ARI':round(ari,3) if not pd.isna(ari) else np.nan}

agree_rows = [agreement_2025(swp_pooled, swp_strict, 'SWP'),
              agreement_2025(sc_pooled,  sc_strict,  'SC')]
pd.DataFrame(agree_rows).to_csv(os.path.join(OUT, 'strict_vs_pooled_2025.csv'), index=False)

# ── 2025 hold-out classification with STRICT labels ────────────────────
daily = load_daily()
stage = stage_features(daily)
swp_mc = monthly_cross_target(monthly, 'SWP', 'SWP')
sc_mc  = monthly_cross_target(monthly, 'Stotmatal CondUctance', 'SC')

def build_ds_from_strict(strict_df, extra):
    """strict_df is index=VineID_year, col=Cluster."""
    labels = strict_df[['Cluster']].copy()
    labels.index.name = 'VineID_season'
    labels = labels.reset_index()
    p = labels['VineID_season'].str.rsplit('_', n=1, expand=True)
    labels['VineID'] = p[0]; labels['Year'] = p[1].astype(int)
    st = stage.drop(columns=[c for c in ('VineID','Year') if c in stage.columns])
    ds = st.join(labels.set_index('VineID_season')[['Cluster','Year','VineID']], how='inner')
    for c in extra.columns: ds[c] = ds.index.map(extra[c].to_dict())
    return ds.dropna(subset=['Cluster'])

def strict_classify(strict_df, extra, label):
    ds = build_ds_from_strict(strict_df, extra)
    feat = [c for c in ds.columns if c not in ('Cluster','Year','VineID')]
    tr = ds[ds['Year'].isin([2023,2024])]
    te = ds[ds['Year']==2025]
    X_tr,y_tr,g_tr = tr[feat].values, tr['Cluster'].astype(int).values, tr['VineID'].values
    X_te,y_te       = te[feat].values, te['Cluster'].astype(int).values
    n_cls = int(max(max(y_tr), max(y_te)) + 1)
    all_cls = list(range(n_cls))
    print(f'\n[{label} strict] train n={len(tr)} test n={len(te)} '
          f'train classes={sorted(set(y_tr))} test classes={sorted(set(y_te))}')
    res = evaluate(X_tr, y_tr, g_tr, X_te, y_te, n_cls)
    rows = []
    for name, r in res.items():
        if name=='selected' or 'error' in r: continue
        # Per-class recall + confusion matrix
        from sklearn.metrics import recall_score
        recall = recall_score(y_te, r['y_pred'], labels=all_cls, average=None, zero_division=0)
        cm = confusion_matrix(y_te, r['y_pred'], labels=all_cls)
        rows.append({'target':label,'model':name,
                     'accuracy':round(r['acc'],3),'macro_f1':round(r['f1_macro'],3),
                     'log_loss':round(r['log_loss'],3),'brier':round(r['brier'],3),
                     'recall_0':round(recall[0],3) if n_cls>0 else np.nan,
                     'recall_1':round(recall[1],3) if n_cls>1 else np.nan,
                     'recall_2':round(recall[2],3) if n_cls>2 else np.nan,
                     'cm':cm.tolist()})
    return rows

rows = strict_classify(swp_strict, sc_mc, 'SWP') + strict_classify(sc_strict, swp_mc, 'SC')
classify_tbl = pd.DataFrame(rows)
classify_tbl.to_csv(os.path.join(OUT, 'strict_2025_classification.csv'), index=False)
print('\nStrict 2025 classification results:')
print(classify_tbl[['target','model','accuracy','macro_f1','log_loss','brier',
                     'recall_0','recall_1','recall_2']].to_string(index=False))

# ─── Task 4: Cluster diagnostics ─────────────────────────────────────────
print('\n\n=== Task 4 — cluster diagnostics ===\n')

def diag_one(target, col, weeks, k=3):
    mat = build_weekly_matrix(monthly, col)[weeks]
    mat = mat[~mat.index.astype(str).str.contains('Green', case=False)]
    mat_i = mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
    mc = mat_i.mean(axis=0); d = mat_i.apply(lambda r: norm(r.values-mc.values), axis=1)
    Q1,Q3 = d.quantile(.25), d.quantile(.75); IQR = Q3-Q1
    mat_f = mat_i[d <= Q3+IQR]
    X = mat_f.values
    # Seed-42 reference
    cntr42, u42, *_ = fuzz.cluster.cmeans(mat_f.T.values, c=k, m=2, error=0.005,
                                           maxiter=1000, init=None, seed=42)
    lbl42 = np.argmax(u42.T, axis=1)
    membership_max = u42.T.max(axis=1)
    # Years
    years = mat_f.index.str.rsplit('_', n=1).str[-1].astype(int)
    # Sizes per cluster per year
    size_tbl = pd.DataFrame({'Year':years.values, 'Cluster':lbl42}).groupby(['Year','Cluster']).size().unstack(fill_value=0)
    total = pd.Series(lbl42).value_counts().sort_index().rename('Total')
    size_out = pd.concat([size_tbl.T, total], axis=1).fillna(0).astype(int)
    size_out['Target'] = target
    # Membership confidence
    conf_rows = [{'target':target, 'n':len(mat_f),
                  'mean_max_membership':round(float(membership_max.mean()),3),
                  'median_max_membership':round(float(np.median(membership_max)),3),
                  'n_low_conf_lt_0.6':int((membership_max<0.6).sum())}]
    # Stability: 100 seeds
    aris = []
    for s in range(100):
        cntr_s, u_s, *_ = fuzz.cluster.cmeans(mat_f.T.values, c=k, m=2, error=0.005,
                                               maxiter=1000, init=None, seed=s)
        lbl_s = np.argmax(u_s.T, axis=1)
        aris.append(adjusted_rand_score(lbl42, lbl_s))
    stab_row = {'target':target, 'mean_ARI':round(float(np.mean(aris)),3),
                'min_ARI':round(float(np.min(aris)),3),
                'pct_ARI_eq_1':round(100*np.mean([a>=0.999 for a in aris]),1)}
    # Validity indices k=2,3,4 (CH, FPC, Xie-Beni)
    def xie_beni(X, cntr, u, m=2.0):
        k_ = u.shape[0]; n_ = u.shape[1]
        num = 0.0
        for i in range(k_):
            diffs = X - cntr[i]
            num += np.sum((u[i]**m) * np.sum(diffs*diffs, axis=1))
        sep = np.inf
        for i in range(k_):
            for j in range(i+1, k_):
                dij = np.sum((cntr[i]-cntr[j])**2)
                if dij < sep: sep = dij
        return num / (n_ * sep) if sep > 0 else np.nan
    idx_rows = []
    for kk in [2,3,4]:
        km = KMeans(n_clusters=kk, random_state=SEED, n_init=10).fit(X)
        ch = calinski_harabasz_score(X, km.labels_)
        cntr_k, u_k, *_, fpc = fuzz.cluster.cmeans(mat_f.T.values, c=kk, m=2, error=0.005,
                                                    maxiter=1000, init=None, seed=SEED)
        xb = xie_beni(X, cntr_k, u_k)
        idx_rows.append({'target':target, 'k':kk, 'CH':round(float(ch),2),
                         'FPC':round(float(fpc),3), 'XieBeni':round(float(xb),3)})
    return size_out, conf_rows, stab_row, idx_rows

size_swp, conf_swp, stab_swp, idx_swp = diag_one('SWP', 'SWP', list(range(1,16)))
size_sc,  conf_sc,  stab_sc,  idx_sc  = diag_one('SC',  'Stotmatal CondUctance', [5,6,7,8,9,10,11,12,13,14])

size_all = pd.concat([size_swp, size_sc])
size_all.to_csv(os.path.join(OUT, 'cluster_sizes.csv'))
print('Cluster sizes (SWP + SC):')
print(size_all.to_string())
conf_all = pd.DataFrame(conf_swp + conf_sc)
conf_all.to_csv(os.path.join(OUT, 'cluster_confidence.csv'), index=False)
print('\nMembership confidence:'); print(conf_all.to_string(index=False))
stab_all = pd.DataFrame([stab_swp, stab_sc])
stab_all.to_csv(os.path.join(OUT, 'cluster_stability_100seeds.csv'), index=False)
print('\nStability (100 seeds vs seed=42):'); print(stab_all.to_string(index=False))
idx_all = pd.DataFrame(idx_swp + idx_sc)
idx_all.to_csv(os.path.join(OUT, 'cluster_validity_indices.csv'), index=False)
print('\nValidity indices k=2,3,4:'); print(idx_all.to_string(index=False))

# Combined diagnostics CSV
combined = {'sizes':size_all.reset_index().to_dict('records'),
            'confidence':conf_all.to_dict('records'),
            'stability':stab_all.to_dict('records'),
            'validity':idx_all.to_dict('records')}
pd.DataFrame([{'summary':'see per-file CSVs',
               'files':'cluster_sizes.csv, cluster_confidence.csv, cluster_stability_100seeds.csv, cluster_validity_indices.csv'}]).to_csv(
    os.path.join(OUT, 'cluster_diagnostics.csv'), index=False)
print('\nDone Task 3 + 4')
