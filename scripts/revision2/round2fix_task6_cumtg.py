"""Round-2 follow-up — Task 6: Accumulated / cumulative TG from daily `Trunk growth`.

NOT using the empty `Accumulated trunk Growth` column (missing for 2025).
Cumulative TG = cumulative sum of daily `Trunk growth` from 1 May per vine-season.

6a. Seasonal cum-TG curves by treatment per year (same colors as SWP: Blue=blue, White=gray,
    Red=red, Yellow=orange). Mixed model cumTG ~ C(Treatment)*week + (1|VineID) per year.
6b. End-of-season cum-TG + per-stage cum-TG vs berry weight, total yield, firmness,
    healthy %, severity — vine-season level with C(Year) covariate (OLS + Spearman).
6c. cum-TG curves across SWP profiles — mixed model with profile × week.
6d. Cluster cum-TG trajectories (k=3) same pipeline as Task 3.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from numpy.linalg import norm
from scipy.stats import spearmanr
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import adjusted_rand_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import ROOT, SEED, load_monthly, load_daily, load_cracking, load_yearly_info, \
                      build_weekly_matrix, run_fcm
from norm_helpers import add_treatment_plot_ref
import warnings; warnings.filterwarnings('ignore')

OUT_R = os.path.join(ROOT, 'results', 'revision2', 'round2fix_task6'); os.makedirs(OUT_R, exist_ok=True)
OUT_P = os.path.join(ROOT, 'plots', 'revision2'); os.makedirs(OUT_P, exist_ok=True)

print('=== Round-2 fix: Task 6 — cumulative TG ===\n')

monthly = load_monthly()
daily   = load_daily()
daily   = add_treatment_plot_ref(daily, monthly)

# ── Build cumulative TG from 1 May per vine-season ──────────────────────
# Keep daily TG rows between 1 May and 1 Oct per year, cumsum.
d = daily[['VineID','Study year','Treatment','Date','TG']].dropna(subset=['TG','Date']).copy()
d = d[(d['Date'].dt.month>=5) & ((d['Date'].dt.month<10) |
                                  ((d['Date'].dt.month==10)&(d['Date'].dt.day<=1)))]
d = d.sort_values(['VineID','Study year','Date'])
d['cumTG'] = d.groupby(['VineID','Study year'])['TG'].cumsum()

# Week index: day-of-season since 1 May (week = (date-May1).days // 7 + 1)
def week_since_may1(x):
    y = x.year
    return (x - pd.Timestamp(f'{y}-05-01')).days // 7 + 1
d['Week'] = d['Date'].apply(week_since_may1)

# Keep one cumTG per (vine, year, week) = max value in that week
vwk = d.groupby(['VineID','Study year','Treatment','Week'], as_index=False)['cumTG'].max()
vwk.to_csv(os.path.join(OUT_R, 'weekly_cumTG.csv'), index=False)

# ── 6a. Plots per year by treatment ────────────────────────────────────
COLORS = {'Blue':'#1f77b4','White':'#888888','Red':'#d62728','Yellow':'#ff7f0e',
          'Black':'#000000'}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
for ax, yr in zip(axes, [2023,2024,2025]):
    sub = vwk[vwk['Study year']==yr]
    for trt in sub['Treatment'].unique():
        s = sub[sub['Treatment']==trt]
        mean_curve = s.groupby('Week')['cumTG'].agg(['mean','sem']).reset_index()
        ax.plot(mean_curve['Week'], mean_curve['mean'], label=trt,
                color=COLORS.get(trt, 'black'), lw=2)
        ax.fill_between(mean_curve['Week'],
                        mean_curve['mean']-mean_curve['sem'],
                        mean_curve['mean']+mean_curve['sem'],
                        color=COLORS.get(trt, 'black'), alpha=0.2)
    ax.set_title(f'{yr}'); ax.set_xlabel('Week since May 1')
    if ax is axes[0]: ax.set_ylabel('Cumulative Trunk Growth (mm)')
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
fig.suptitle('Seasonal cumulative trunk growth by treatment')
fig.tight_layout()
fig.savefig(os.path.join(OUT_P, 'cumTG_by_treatment.png'), dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'Saved plot: plots/revision2/cumTG_by_treatment.png')

# 6a mixed model per year
mixed_rows = []
for yr in [2023, 2024, 2025]:
    sub = vwk[vwk['Study year']==yr].copy()
    if sub.empty: continue
    try:
        md = smf.mixedlm('cumTG ~ C(Treatment) * Week', sub, groups=sub['VineID']).fit(reml=False)
        md_main = smf.mixedlm('cumTG ~ C(Treatment) + Week', sub, groups=sub['VineID']).fit(reml=False)
        md_week = smf.mixedlm('cumTG ~ Week', sub, groups=sub['VineID']).fit(reml=False)
        from scipy.stats import chi2
        def lr(full, red):
            L = 2*(full.llf - red.llf); df = full.df_modelwc - red.df_modelwc
            return L, df, 1 - chi2.cdf(L, max(1, int(df)))
        LR_t, df_t, p_t = lr(md_main, md_week)
        LR_i, df_i, p_i = lr(md, md_main)
        mixed_rows.append({'year':yr,'n_obs':len(sub),'n_vines':sub['VineID'].nunique(),
                           'LR_Treatment':round(LR_t,2),'df':int(df_t),'p_Treatment':round(p_t,5),
                           'LR_TxW':round(LR_i,2),'p_TxW':round(p_i,5)})
    except Exception as e:
        mixed_rows.append({'year':yr,'error':str(e)[:80]})
mixed_tbl = pd.DataFrame(mixed_rows)
mixed_tbl.to_csv(os.path.join(OUT_R, '6a_mixed_treatment_week.csv'), index=False)
print('\n6a. Mixed model cumTG ~ Treatment*Week + (1|VineID):')
print(mixed_tbl.to_string(index=False))

# ── 6b. end-of-season + per-stage cum-TG vs outcomes ───────────────────
# End of season: max cumTG per vine-year
eos = d.groupby(['VineID','Study year'], as_index=False)['cumTG'].max().rename(
    columns={'cumTG':'cumTG_EOS','Study year':'Year'})
# Per stage: cumTG at end of each stage (the value at last day within the stage)
STAGES = {'FruitSet':('05-01','07-20'), 'Veraison':('07-21','08-25'), 'Harvest':('08-26','10-01')}
stage_rows = []
for (vid, yr), g in d.groupby(['VineID','Study year']):
    row = {'VineID':vid,'Year':int(yr)}
    for st,(s_md,e_md) in STAGES.items():
        s = pd.Timestamp(f'{int(yr)}-{s_md}'); e = pd.Timestamp(f'{int(yr)}-{e_md}')
        sub = g[(g['Date']>=s) & (g['Date']<=e)]
        row[f'cumTG_{st}'] = sub['cumTG'].max() if len(sub) else np.nan
    stage_rows.append(row)
stage_df = pd.DataFrame(stage_rows)
# Deltas per stage (start-to-end within stage)
for st,(s_md,e_md) in STAGES.items():
    deltas = []
    for (vid, yr), g in d.groupby(['VineID','Study year']):
        s = pd.Timestamp(f'{int(yr)}-{s_md}'); e = pd.Timestamp(f'{int(yr)}-{e_md}')
        sub = g[(g['Date']>=s) & (g['Date']<=e)].sort_values('Date')
        if len(sub)>=2: deltas.append({'VineID':vid,'Year':int(yr),f'dTG_{st}':sub['cumTG'].iloc[-1]-sub['cumTG'].iloc[0]})
        else: deltas.append({'VineID':vid,'Year':int(yr),f'dTG_{st}':np.nan})
    stage_df = stage_df.merge(pd.DataFrame(deltas), on=['VineID','Year'], how='left')

cumtg_vine = eos.merge(stage_df, on=['VineID','Year'])
cumtg_vine.to_csv(os.path.join(OUT_R, 'cumTG_per_vine.csv'), index=False)

# Outcomes
lastHC, lastSev = load_cracking()
firm_long = (monthly[['VineID','Study year','Flight date','Firmness (N)']]
             .dropna(subset=['Firmness (N)','VineID','Study year']))
final_firm = (firm_long.sort_values(['VineID','Study year','Flight date'])
              .groupby(['VineID','Study year'], as_index=False).tail(1)
              .rename(columns={'Firmness (N)':'FinalFirmness','Study year':'Year'}))
yld = load_yearly_info()[['VineID','Year','TotalWeight','BerryWeight','ClustersPerVine']]

OUTCOMES = {
    'Healthy%':    (lastHC.rename(columns={'HC':'y'}), 'y'),
    'Severity':    (lastSev.rename(columns={'Sev':'y'}),'y'),
    'Firmness':    (final_firm.rename(columns={'FinalFirmness':'y'}),'y'),
    'BerryWeight': (yld.rename(columns={'BerryWeight':'y'}),'y'),
    'TotalWeight': (yld.rename(columns={'TotalWeight':'y'}),'y'),
    'ClustersPerVine': (yld.rename(columns={'ClustersPerVine':'y'}),'y'),
}

TG_VARS = ['cumTG_EOS','cumTG_FruitSet','cumTG_Veraison','cumTG_Harvest',
           'dTG_FruitSet','dTG_Veraison','dTG_Harvest']

b_rows = []
for pred in TG_VARS:
    for onm, (obase, ocol) in OUTCOMES.items():
        mg = cumtg_vine.merge(obase, on=['VineID','Year']).dropna(subset=[pred, ocol])
        if len(mg) < 10:
            b_rows.append({'predictor':pred,'outcome':onm,'n':len(mg)}); continue
        # OLS with C(Year)
        try:
            m = smf.ols(f'y ~ {pred} + C(Year)', data=mg).fit()
            p_tg = m.pvalues.get(pred, np.nan)
            beta_tg = m.params.get(pred, np.nan)
            r2 = m.rsquared_adj
        except Exception:
            p_tg = np.nan; beta_tg = np.nan; r2 = np.nan
        sr, sp = spearmanr(mg[pred], mg[ocol])
        b_rows.append({'predictor':pred,'outcome':onm,'n':len(mg),
                       'OLS_beta':round(beta_tg,4),'OLS_p_adjYear':round(p_tg,4),'adjR2':round(r2,3),
                       'spearman_r':round(sr,3),'spearman_p':round(sp,4)})
b_tbl = pd.DataFrame(b_rows)
b_tbl.to_csv(os.path.join(OUT_R, '6b_cumTG_vs_outcomes.csv'), index=False)
print('\n6b. Cum-TG vs outcomes (adjusted for Year, OLS + Spearman):')
print(b_tbl.to_string(index=False))

# ── 6c. cumTG curves across SWP profiles (mixed model profile × week) ─
swp_out, *_ = run_fcm(build_weekly_matrix(monthly, 'SWP'), 3, week_cols=list(range(1,16)))
swp_lbl = swp_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = swp_lbl['VineID_season'].str.rsplit('_', n=1, expand=True)
swp_lbl['VineID'] = parts[0]; swp_lbl['Year'] = parts[1].astype(int)

vwk2 = vwk.merge(swp_lbl[['VineID','Year','Cluster']].rename(columns={'Year':'Study year','Cluster':'Profile'}),
                 on=['VineID','Study year'])
vwk2['Profile'] = vwk2['Profile'].astype(int)
try:
    md_pw = smf.mixedlm('cumTG ~ C(Profile) * Week', vwk2, groups=vwk2['VineID']).fit(reml=False)
    md_pm = smf.mixedlm('cumTG ~ C(Profile) + Week', vwk2, groups=vwk2['VineID']).fit(reml=False)
    md_w  = smf.mixedlm('cumTG ~ Week', vwk2, groups=vwk2['VineID']).fit(reml=False)
    from scipy.stats import chi2
    LR_p = 2*(md_pm.llf - md_w.llf); dfp = md_pm.df_modelwc - md_w.df_modelwc
    p_p = 1 - chi2.cdf(LR_p, max(1,int(dfp)))
    LR_i = 2*(md_pw.llf - md_pm.llf); dfi = md_pw.df_modelwc - md_pm.df_modelwc
    p_i = 1 - chi2.cdf(LR_i, max(1,int(dfi)))
    print(f'\n6c. cumTG ~ C(SWP Profile)*Week + (1|VineID):')
    print(f'    Profile main   LR={LR_p:.2f}, df={int(dfp)}, p={p_p:.4f}')
    print(f'    Profile × Week LR={LR_i:.2f}, df={int(dfi)}, p={p_i:.4f}')
    c_rows = [{'effect':'Profile main','LR':round(LR_p,2),'df':int(dfp),'p':round(p_p,4)},
              {'effect':'Profile × Week','LR':round(LR_i,2),'df':int(dfi),'p':round(p_i,4)}]
except Exception as e:
    print(f'6c error: {e}')
    c_rows = [{'effect':'mixed','error':str(e)[:80]}]
c_tbl = pd.DataFrame(c_rows); c_tbl.to_csv(os.path.join(OUT_R, '6c_profile_x_week.csv'), index=False)

# ── 6d. Cluster cum-TG trajectories, k=3 ────────────────────────────────
mat = vwk.pivot_table(index=['VineID','Study year'], columns='Week', values='cumTG')
mat.index = [f'{v}_{int(y)}' for v,y in mat.index]
mat = mat.reindex(columns=sorted(mat.columns))
mat = mat[~mat.index.astype(str).str.contains('Green', case=False)]
mat_i = mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
mc = mat_i.mean(axis=0); dd = mat_i.apply(lambda r: norm(r.values-mc.values), axis=1)
Q1,Q3 = dd.quantile(.25), dd.quantile(.75); IQR = Q3-Q1
mat_f = mat_i[dd <= Q3+IQR]
print(f'\n6d. cum-TG matrix for clustering: {mat_f.shape}')
cntr, u, *_ = fuzz.cluster.cmeans(mat_f.T.values, c=3, m=2, error=0.005, maxiter=1000, init=None, seed=SEED)
lbl = np.argmax(u.T, axis=1)
cum_cl = pd.DataFrame({'Cluster':lbl}, index=mat_f.index).reset_index().rename(columns={'index':'VineID_season'})
parts = cum_cl['VineID_season'].str.rsplit('_', n=1, expand=True)
cum_cl['VineID'] = parts[0]; cum_cl['Year'] = parts[1].astype(int)
cum_cl.to_csv(os.path.join(OUT_R, '6d_cumTG_clusters_k3.csv'), index=False)

mrg = pd.merge(cum_cl[['VineID_season','Cluster']].rename(columns={'Cluster':'cumTG'}),
               swp_lbl[['VineID_season','Cluster']].rename(columns={'Cluster':'SWP'}),
               on='VineID_season', how='inner')
ari = adjusted_rand_score(mrg['cumTG'], mrg['SWP'])
print(f'    cum-TG cluster vs SWP cluster: n={len(mrg)}, ARI={ari:.3f}')

# Treatment × year × cumTG-cluster table
mon_trt = monthly.rename(columns={'Treatment ':'Treatment'})
mon_trt['Treatment'] = mon_trt['Treatment'].astype(str).str.strip()
trt_map = mon_trt.groupby('VineID')['Treatment'].first().to_dict()
cum_cl['Treatment'] = cum_cl['VineID'].map(trt_map)
cont_ty = pd.crosstab([cum_cl['Year'], cum_cl['Treatment']], cum_cl['Cluster'], margins=True)
cont_ty.to_csv(os.path.join(OUT_R, '6d_treatment_year_contingency.csv'))

# Outcome tests on cum-TG clusters with C(Year)
def outcome_test(cluster_df, base, col, label):
    mg = pd.merge(base, cluster_df, on=['VineID','Year']).dropna(subset=[col,'Cluster'])
    if mg['Cluster'].nunique() < 2 or len(mg) < 10:
        return {'outcome':label,'n':len(mg),'p_cluster_adj':np.nan}
    mg['Cluster'] = mg['Cluster'].astype(int).astype('category')
    mg['Year']    = mg['Year'].astype(int).astype('category')
    try:
        m = smf.ols(f'{col} ~ C(Cluster) + C(Year)', data=mg).fit()
        aov = sm.stats.anova_lm(m, typ=2)
        return {'outcome':label,'n':len(mg),
                'p_cluster_adj':round(aov.loc['C(Cluster)','PR(>F)'],4),
                'p_year_adj':round(aov.loc['C(Year)','PR(>F)'],4)}
    except Exception:
        return {'outcome':label,'n':len(mg),'p_cluster_adj':np.nan}

cum_out = [outcome_test(cum_cl[['VineID','Year','Cluster']], obase, ocol, onm)
           for onm,(obase,ocol) in OUTCOMES.items()]
cum_out_tbl = pd.DataFrame(cum_out)
cum_out_tbl.to_csv(os.path.join(OUT_R, '6d_outcomes.csv'), index=False)
print('\n6d outcomes (adjusted for Year):')
print(cum_out_tbl.to_string(index=False))

# ── Markdown ────────────────────────────────────────────────────────────
md_path = os.path.join(ROOT, 'results', 'revision2', 'REVISION2_RESULTS.md')
def _p(x):
    if pd.isna(x): return 'n/a'
    return '<0.001' if x < 0.001 else f'{x:.4f}'
with open(md_path, 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Round-2 follow-up — Task 6: cumulative TG (supervisor request)\n\n')
    f.write('`cumTG` = cumulative sum of daily `Trunk growth` from 1 May per vine-season. '
            'Not using the `Accumulated trunk Growth` column because it is empty for 2025.\n\n')
    f.write('### 6a. Seasonal cum-TG curves by treatment (one panel per year)\n\n')
    f.write('Figure: `plots/revision2/cumTG_by_treatment.png`.\n\n')
    f.write('Mixed model `cumTG ~ C(Treatment) * Week + (1|VineID)` per year (LR vs reduced models):\n\n')
    disp = mixed_tbl.copy()
    if 'p_Treatment' in disp.columns: disp['p_Treatment'] = disp['p_Treatment'].apply(_p)
    if 'p_TxW' in disp.columns: disp['p_TxW'] = disp['p_TxW'].apply(_p)
    f.write(disp.to_markdown(index=False) + '\n\n')
    f.write('### 6b. End-of-season + per-stage cum-TG vs outcomes (vine-season level, OLS adj Year)\n\n')
    disp2 = b_tbl.copy()
    if 'OLS_p_adjYear' in disp2.columns: disp2['OLS_p_adjYear'] = disp2['OLS_p_adjYear'].apply(_p)
    if 'spearman_p'    in disp2.columns: disp2['spearman_p']    = disp2['spearman_p'].apply(_p)
    f.write(disp2.to_markdown(index=False) + '\n\n')
    f.write('### 6c. cum-TG curves across SWP profiles (mixed model profile × week)\n\n')
    disp3 = c_tbl.copy()
    if 'p' in disp3.columns: disp3['p'] = disp3['p'].apply(_p)
    f.write(disp3.to_markdown(index=False) + '\n\n')
    f.write('### 6d. Clustering cum-TG trajectories (k=3)\n\n')
    f.write(f'- n = {len(cum_cl)} vine-seasons clustered\n')
    f.write(f'- **ARI vs SWP clusters = {ari:.3f}**\n\n')
    f.write('Treatment × year contingency: `results/revision2/round2fix_task6/6d_treatment_year_contingency.csv`.\n\n')
    f.write('Outcome tests (Year-adjusted):\n\n')
    disp4 = cum_out_tbl.copy()
    for cc in ('p_cluster_adj','p_year_adj'):
        if cc in disp4.columns: disp4[cc] = disp4[cc].apply(_p)
    f.write(disp4.to_markdown(index=False) + '\n\n')

print(f'\nAppended to {md_path}')
