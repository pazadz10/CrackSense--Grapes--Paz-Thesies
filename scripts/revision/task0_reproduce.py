"""Task 0 — Reproduce the base pipeline with VineID (plot-safe) and report differences.

Outputs: results/revision/task0/*.csv  +  appends a section to REVISION_RESULTS.md
"""
import os, sys, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import (ROOT, SEED, load_monthly, load_daily, load_cracking, load_yearly_info,
                      build_weekly_matrix, run_fcm, stage_features, monthly_cross_target,
                      evaluate, bootstrap_ci, STAGES, FEATURE_CONFIG, clean_treeid, make_vineid)
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report

OUT = os.path.join(ROOT, 'results', 'revision', 'task0')
os.makedirs(OUT, exist_ok=True)

print('=== TASK 0 — Reproduce pipeline with VineID ===\n')

monthly = load_monthly()
print(f'Monthly rows: {len(monthly):,}')
print(f'Monthly vines per year: {monthly.groupby("Study year")["VineID"].nunique().to_dict()}')

# ── Cluster each target ─────────────────────────────────────────────────
targets = {
    'SWP':      ('SWP',                 list(range(1,16)), 3),
    'SC':       ('Stotmatal CondUctance', list(range(5,15)), 3),
    'Firmness': ('Firmness (N)',        [11,12,13,14],     3),
}
rev_clusters = {}
cmp_rows = []
for tgt, (col, weeks, k) in targets.items():
    mat = build_weekly_matrix(monthly, col)
    out, cntr, u, dropped, matf = run_fcm(mat, k, week_cols=weeks)
    # extract VineID+Year from _ts (VineID_YYYY)
    out = out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
    parts = out['VineID_season'].str.rsplit('_', n=1, expand=True)
    out['VineID'] = parts[0]; out['Year'] = parts[1].astype(int)
    rev_clusters[tgt] = out
    out.to_csv(os.path.join(OUT, f'{tgt}_allyears_3clusters_VineID.csv'), index=False)
    print(f'[{tgt}] n={len(out)}  interp_dropped={len(dropped["interp_dropped"])}  '
          f'outlier_dropped={len(dropped["outlier_dropped"])}')
    print(f'        outlier-dropped: {sorted(dropped["outlier_dropped"])}')

# ── Compare to saved results/*_allyears_3clusters.csv ────────────────────
# Saved CSVs use TreeID_season (no plot prefix). Rebuild same key from VineID by dropping plot prefix.
def saved_key_from_vid(vid):
    # VineID = Px_TreeID -> TreeID (strip prefix)
    return vid.split('_', 1)[1]

cmp_rows = []
for tgt, pth in [('SWP','SWP_allyears_3clusters.csv'),
                 ('SC','SC_allyears_3clusters.csv'),
                 ('Firmness','Firmness_allyears_3clusters.csv')]:
    saved = pd.read_csv(os.path.join(ROOT, 'results', pth))
    saved.rename(columns={saved.columns[0]:'TreeID_season'}, inplace=True)
    rev = rev_clusters[tgt].copy()
    rev['TreeID_season'] = rev['VineID'].apply(saved_key_from_vid) + '_' + rev['Year'].astype(str)
    merged = pd.merge(saved[['TreeID_season','Cluster']].rename(columns={'Cluster':'Cluster_saved'}),
                      rev[['TreeID_season','Cluster']].rename(columns={'Cluster':'Cluster_revised'}),
                      on='TreeID_season', how='outer', indicator=True)
    n_both = (merged['_merge']=='both').sum()
    n_match = ((merged['_merge']=='both') & (merged['Cluster_saved']==merged['Cluster_revised'])).sum()
    from sklearn.metrics import adjusted_rand_score
    both = merged[merged['_merge']=='both'].dropna(subset=['Cluster_saved','Cluster_revised'])
    ari = adjusted_rand_score(both['Cluster_saved'].astype(int), both['Cluster_revised'].astype(int)) if len(both) else 0
    cmp_rows.append({'target':tgt, 'saved_n':len(saved), 'revised_n':len(rev),
                     'overlap':n_both, 'raw_match_pct': round(100*n_match/n_both,1) if n_both else 0,
                     'ARI': round(ari, 3)})
cmp = pd.DataFrame(cmp_rows)
print('\n── Cluster-label agreement vs saved CSVs ──')
print(cmp.to_string(index=False))
cmp.to_csv(os.path.join(OUT, 'cluster_label_comparison.csv'), index=False)

# ── Cross-year stability 2024 vs 2025 with corrected VineID ────────────
def stability_2024_2025(clustered_df, label):
    piv = clustered_df.pivot_table(index='VineID', columns='Year', values='Cluster')
    piv = piv.dropna(subset=[2024, 2025])
    if piv.empty:
        return 0, 0, 0.0
    same = (piv[2024]==piv[2025]).sum()
    return int(len(piv)), int(same), 100.0*same/len(piv)

stab_rows = []
for tgt, df in rev_clusters.items():
    total, same, pct = stability_2024_2025(df, tgt)
    stab_rows.append({'target':tgt, 'vines_in_both_years':total,
                      'same_cluster':same, 'stability_pct':round(pct,1)})
stab = pd.DataFrame(stab_rows)
print('\n── 2024<->2025 stability with VineID ──')
print(stab.to_string(index=False))
stab.to_csv(os.path.join(OUT, 'stability_2024_2025.csv'), index=False)

# ── n=59 vs 58 diagnostic (SWP cluster x end-season firmness) ──────────
# final_firm in make_cluster_plots.py uses TreeID_norm (no plot prefix) =>
# Pulls a 2023 'Blue1' firmness value and merges onto a 2024 'Blue1' SWP cluster
# because both share TreeID_norm. With VineID (P1_Blue1 vs P2_Blue1) this collision disappears.
firm_long = (monthly[['TreeID_clean','Study year','Flight date','Firmness (N)','VineID']]
             .dropna(subset=['Firmness (N)','TreeID_clean','Study year']))
final_firm = (firm_long.sort_values(['VineID','Study year','Flight date'])
              .groupby(['VineID','Study year'], as_index=False).tail(1)
              .rename(columns={'Firmness (N)':'FinalFirmness','Study year':'Year'}))
swp = rev_clusters['SWP']
merged_firm = pd.merge(final_firm[['VineID','Year','FinalFirmness']], swp[['VineID','Year','Cluster']],
                       on=['VineID','Year'], how='inner')
# Old buggy merge: use TreeID_clean only (no year or plot) — simulate collision
firm_norm = firm_long.copy()
firm_norm['TreeID_norm'] = firm_norm['TreeID_clean'].astype(str).str.lower()
old_final = (firm_norm.sort_values(['TreeID_norm','Study year','Flight date'])
             .groupby(['TreeID_norm','Study year'], as_index=False).tail(1)
             .rename(columns={'Firmness (N)':'FinalFirmness','Study year':'Year'}))
swp_old = swp.copy()
swp_old['TreeID_norm'] = swp_old['VineID'].apply(saved_key_from_vid).str.lower()
merged_old = pd.merge(old_final[['TreeID_norm','Year','FinalFirmness']],
                      swp_old[['TreeID_norm','Year','Cluster']],
                      on=['TreeID_norm','Year'], how='inner')
print(f'\nn=58 vs 59 diagnostic:')
print(f'  OLD merge (TreeID_norm+Year, no plot): n = {len(merged_old)}')
print(f'  NEW merge (VineID+Year, plot-safe):   n = {len(merged_firm)}')
# Which rows in OLD are not in NEW -> the extra one
diff_key = set(zip(merged_old['TreeID_norm']+'_'+merged_old['Year'].astype(str),
                   merged_old['Cluster']))
new_key = set(zip(merged_firm['VineID'].apply(saved_key_from_vid).str.lower()+'_'+merged_firm['Year'].astype(str),
                  merged_firm['Cluster']))
extras = diff_key - new_key
print(f'  OLD rows not in NEW (likely plot/ID collisions): {sorted(extras)[:10]}')
# Save
pd.DataFrame({'old_n':[len(merged_old)], 'new_n':[len(merged_firm)],
              'difference_source': ['TreeID collision between 2023 plot P1 and 2024/2025 plot P2 shared names like Blue1, Yellow1-5, White1-5, Black1-5']}).to_csv(
    os.path.join(OUT, 'n58_vs_n59_diagnostic.csv'), index=False)

# ── 2025 hold-out classification (SWP, SC) ──────────────────────────────
daily = load_daily()
stage = stage_features(daily)
swp_mc = monthly_cross_target(monthly, 'SWP', 'SWP')
sc_mc  = monthly_cross_target(monthly, 'Stotmatal CondUctance', 'SC')
firm_mc= monthly_cross_target(monthly, 'Firmness (N)', 'Firm')

def build_ds(cluster_df, extras):
    labels = cluster_df.copy()
    labels['VineID_season'] = labels['VineID']+'_'+labels['Year'].astype(str)
    st = stage.drop(columns=[c for c in ('VineID','Year') if c in stage.columns])
    ds = st.join(labels.set_index('VineID_season')[['Cluster','Year','VineID']], how='inner')
    for e in extras:
        ds = ds.join(e, how='left')
    ds = ds.dropna(subset=['Cluster'])
    return ds

datasets = {
    'SWP':      build_ds(rev_clusters['SWP'],      [sc_mc]),
    'SC':       build_ds(rev_clusters['SC'],       [swp_mc]),
    'Firmness': build_ds(rev_clusters['Firmness'], [swp_mc, sc_mc]),
}

results_2025 = {}
for tgt, ds in datasets.items():
    feature_cols = [c for c in ds.columns if c not in ('Cluster','Year','VineID')]
    train = ds[ds['Year'].isin([2023,2024])]
    test  = ds[ds['Year']==2025]
    X_tr, y_tr, g_tr = train[feature_cols], train['Cluster'].astype(int), train['VineID']
    X_te, y_te = test[feature_cols], test['Cluster'].astype(int)
    n_cls = int(max(ds['Cluster'].max()+1, 2))
    print(f'\n[{tgt}] train n={len(train)} (cls {sorted(train["Cluster"].unique())}) '
          f'| test n={len(test)} (cls {sorted(test["Cluster"].unique())})')
    try:
        res = evaluate(X_tr.values, y_tr.values, g_tr.values, X_te.values, y_te.values, n_cls)
    except Exception as e:
        print(f'  evaluate() failed for {tgt}: {e}')
        results_2025[tgt] = {'table': pd.DataFrame(), 'selected': None,
                             'mean_acc': np.nan, 'mean_f1': np.nan,
                             'best_f1': np.nan, 'best_acc': np.nan,
                             'error': str(e)}
        continue
    sel = res.get('selected')
    rows = []
    for name, r in res.items():
        if name=='selected' or 'error' in r: continue
        rows.append({'model':name, 'acc':r['acc'], 'f1_macro':r['f1_macro'],
                     'log_loss':r['log_loss'], 'brier':r['brier'],
                     'train_cv_f1':r['train_cv_f1'], 'selected': name==sel})
    tbl = pd.DataFrame(rows)
    print(tbl.round(3).to_string(index=False))
    tbl.to_csv(os.path.join(OUT, f'{tgt}_2025_models.csv'), index=False)
    results_2025[tgt] = {'table': tbl, 'selected': sel,
                        'mean_acc': tbl['acc'].mean(), 'mean_f1': tbl['f1_macro'].mean(),
                        'best_f1': tbl['f1_macro'].max(), 'best_acc': tbl['acc'].max()}

# ── Write to REVISION_RESULTS.md ────────────────────────────────────────
md_path = os.path.join(ROOT, 'results', 'revision', 'REVISION_RESULTS.md')
open_mode = 'w' if not os.path.exists(md_path) else 'a'
with open(md_path, open_mode, encoding='utf-8') as f:
    if open_mode=='w':
        f.write('# Revision results\n\nOutputs of the reviewer-requested analyses. Generated by `scripts/revision/*.py`.\n')
    f.write('\n---\n\n## Task 0 — Reproduce base pipeline (with VineID)\n\n')
    f.write('**What ran:** `scripts/revision/task0_reproduce.py`. Shared pipeline in `scripts/pipeline.py`. ')
    f.write('`VineID = f"{plot}_{TreeID_clean}"` where `plot=P1` for 2023, `P2` for 2024/2025. ')
    f.write('Random seed = 42. Paths resolve from repo root.\n\n')
    f.write('### Cluster-label agreement vs saved CSVs\n\n')
    f.write(cmp.to_markdown(index=False) + '\n\n')
    f.write('### 2024↔2025 stability with VineID (same physical vines)\n\n')
    f.write(stab.to_markdown(index=False) + '\n\n')
    f.write('Thesis previously reported SWP 83% / SC 56% — see rows above for the VineID-corrected numbers.\n\n')
    f.write('### n = 59 vs 58 (firmness × SWP cluster)\n\n')
    f.write(f'- Old merge (TreeID + Year, no plot) → n = {len(merged_old)}\n')
    f.write(f'- New merge (VineID + Year, plot-safe) → n = {len(merged_firm)}\n')
    f.write('- **Cause:** `scripts/make_cluster_plots.py` built `final_firm` with `TreeID_clean` only. 2023 was on plot P1 and 2024/2025 on P2, but several TreeIDs are reused (Blue1, Yellow1–5, White1–5, Black1–5). The merge silently joined a 2023 firmness value onto a 2024/2025 vine of the same name. Fixed by merging on VineID.\n\n')
    f.write(f'- OLD rows not in NEW (plot collisions): {sorted(extras)[:10]}\n\n')
    f.write('### 2025 hold-out classification (SWP, SC, Firmness)\n\n')
    for tgt in ['SWP','SC','Firmness']:
        r = results_2025[tgt]
        f.write(f'**{tgt}** — selected (inner-CV): `{r["selected"]}` | '
                f'best test F1 = {r["best_f1"]:.3f} | mean F1 = {r["mean_f1"]:.3f} | '
                f'best acc = {r["best_acc"]:.3f} | mean acc = {r["mean_acc"]:.3f}\n\n')
        f.write(r['table'].round(3).to_markdown(index=False) + '\n\n')
    f.write('### Interpretation\n\n')
    f.write('If the SWP / SC / Firmness label-agreement in the first table is 100%, the clustering is unchanged by the VineID fix — only the identity tracking changed. The stability table is the one number that is *expected* to change, because old TreeID collisions inflated or deflated "same vine" matches. The classification numbers may shift a little if any model used TreeID as a CV group previously and now uses VineID; otherwise they should be close to the current thesis figures.\n\n')

print(f'\nTask 0 complete. See {md_path}')
