"""Paper revision — Task 5 figures. All saved as both PNG (600 dpi) and PDF."""
import os, sys, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import skfuzzy as fuzz
from numpy.linalg import norm
from scipy.stats import f_oneway, kruskal
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from sklearn.metrics import adjusted_rand_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import (ROOT, SEED, DB, load_monthly, load_daily, load_cracking, load_yearly_info,
                      build_weekly_matrix, run_fcm, plot_for_year, WEEK_MAP, clean_treeid, make_vineid)
import warnings; warnings.filterwarnings('ignore')

OUT_P = os.path.join(ROOT, 'plots', 'paper'); os.makedirs(OUT_P, exist_ok=True)
OUT_R = os.path.join(ROOT, 'results', 'paper'); os.makedirs(OUT_R, exist_ok=True)

# ── Treatment color mapping (paper revision Round 2) ───────────────────
# 2024 / 2025 regime colors
COLORS_2024 = {'Blue':'#1f77b4', 'White':'#7f7f7f', 'Red':'#d62728', 'Yellow':'#ff7f0e'}
# 2023 vine-level colors (Round 2 — distinguishable within regime)
COLORS_2023 = {'Blue':'#1f77b4',    # 3 d high -> blue
               'Yellow':'#7fb5e0',  # 1 d high -> light blue
               'White':'#7f7f7f',   # 3 d low  -> gray
               'Black':'#404040',   # 1 d low  -> dark gray
               'Green':'#2ca02c'}
def color_for(year, trt):
    return (COLORS_2023 if year == 2023 else COLORS_2024).get(trt, 'black')
LABEL_2024 = {'Blue':'High','White':'Low','Red':'High-to-Low','Yellow':'Low-to-High'}
LABEL_2023 = {'Blue':'3 d high','Yellow':'1 d high','White':'3 d low','Black':'1 d low',
              'Green':'Supplant'}
# Back-compat for cumulative-TG & fig6 which key by COLORS[name] later
COLORS = {**COLORS_2024, 'Black':'#404040'}

def savefig(fig, name):
    fig.savefig(os.path.join(OUT_P, name+'.png'), dpi=600, bbox_inches='tight')
    fig.savefig(os.path.join(OUT_P, name+'.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {name}.png + .pdf')

# ── Load everything once ────────────────────────────────────────────────
monthly = load_monthly()
monthly.columns = monthly.columns.str.strip()
daily   = load_daily()

# Round 2 fix: 20 rows with Study year=2025 have `Flight date` parsed as 2024-06-10
# because the raw string was `10.06.24` (year typo). Coerce every 2025-study-year
# row whose parsed date year != 2025 into the correct 2025 date.
n_date_bug = int((monthly['Study year']==2025).sum()
                 - ((monthly['Study year']==2025) & (monthly['Flight date'].dt.year==2025)).sum())
if n_date_bug:
    mask = (monthly['Study year']==2025) & (monthly['Flight date'].dt.year != 2025)
    monthly.loc[mask, 'Flight date'] = monthly.loc[mask, 'Flight date'].apply(
        lambda d: d.replace(year=2025) if pd.notna(d) else d)
    print(f'Date-bug fix: moved {n_date_bug} 2025-study-year rows to 2025 calendar year.')
# Recompute the 2025 min/max to confirm
_sub25 = monthly[monthly['Study year']==2025]
print(f'2025 date range after fix: {_sub25["Flight date"].min().date()} -> {_sub25["Flight date"].max().date()}')

# ===========================================================================
# FIG 3 — seasonal SWP, SC, firmness by treatment, one row per season
# ===========================================================================
print('\n=== Fig 3: seasonal SWP/SC/firmness by treatment ===')

def panel_seasonal(ax, monthly, year, varcol, ylabel):
    sub = monthly[monthly['Study year']==year].copy()
    sub = sub[sub['Treatment']!='Green']
    for trt, g in sub.dropna(subset=[varcol,'Flight date']).groupby('Treatment'):
        agg = g.groupby('Flight date')[varcol].agg(['mean','sem']).reset_index()
        label = LABEL_2024.get(trt, '') if year!=2023 else LABEL_2023.get(trt, trt)
        ax.errorbar(agg['Flight date'], agg['mean'], yerr=agg['sem'].fillna(0),
                    marker='o', ms=4, lw=1.5, capsize=3,
                    color=color_for(year, trt), label=label)
    if ylabel: ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))

TARGETS = [('SWP','Stem water potential (MPa)'),
           ('Stotmatal CondUctance','Stomatal conductance (mol m⁻² s⁻¹)'),
           ('Firmness (N)','Berry firmness (N)')]
TARGET_TITLES = ['Stem water potential','Stomatal conductance','Berry firmness']
PANEL_LETTERS = [list('abc'), list('def'), list('ghi')]

# Round-3: +30% text, shared y-axis per column
plt.rcParams.update({'font.size': 12})
fig, axes = plt.subplots(3, 3, figsize=(17, 12.5), sharex=False, sharey='col')
for i, year in enumerate([2023, 2024, 2025]):
    for j, (var, ylab) in enumerate(TARGETS):
        ax = axes[i, j]
        panel_seasonal(ax, monthly, year, var, ylab if j==0 else '')
        if i == 0:
            ax.set_title(TARGET_TITLES[j], fontsize=14, pad=10)
        if i < 2: ax.set_xlabel('')
        else:     ax.set_xlabel('Month', fontsize=13)
        if ylab and j==0 and ax.get_ylabel():
            ax.set_ylabel(ylab, fontsize=13)
        ax.tick_params(axis='both', labelsize=11)
        ax.text(0.03, 0.95, PANEL_LETTERS[i][j], transform=ax.transAxes,
                fontsize=15, fontweight='bold', va='top',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))

# Y-axis labels: only leftmost column, with explicit text (overriding sharey loss)
for i in range(3):
    axes[i, 0].set_ylabel(TARGETS[0][1], fontsize=13)
# Set middle + right column y-labels too (since sharey='col' keeps per-column scale but
# needs the labels applied to the leftmost ax of each column — handled by sharey)
for j, (_, ylab) in enumerate(TARGETS):
    for i in range(3):
        if j != 0: axes[i, j].set_ylabel('')
    # Put label on the leftmost panel of each column
    axes[0, j].set_ylabel('')
    axes[2, j].set_ylabel('')
axes[1, 0].set_ylabel(TARGETS[0][1], fontsize=13)
axes[1, 1].set_ylabel(TARGETS[1][1], fontsize=13)
axes[1, 2].set_ylabel(TARGETS[2][1], fontsize=13)

# Season labels at the left of each row
for i, year in enumerate([2023, 2024, 2025]):
    pos = axes[i, 0].get_position()
    fig.text(0.008, (pos.y0+pos.y1)/2, str(year), rotation=90,
             fontsize=15, fontweight='bold', va='center', ha='center')

# Two separate legends
h23 = [plt.Line2D([0],[0], marker='o', color=COLORS_2023[t], lw=2, label=LABEL_2023[t])
       for t in ['Blue','Yellow','White','Black']]
h2425 = [plt.Line2D([0],[0], marker='o', color=COLORS_2024[t], lw=2, label=LABEL_2024[t])
         for t in ['Blue','Yellow','Red','White']]
leg1 = fig.legend(handles=h23, loc='lower left', bbox_to_anchor=(0.08, 0.005),
                  title='2023 treatments', ncol=4, fontsize=11, title_fontsize=12, frameon=False)
fig.add_artist(leg1)
fig.legend(handles=h2425, loc='lower right', bbox_to_anchor=(0.98, 0.005),
           title='2024 / 2025 treatments', ncol=4, fontsize=11, title_fontsize=12, frameon=False)
fig.tight_layout(rect=[0.030, 0.06, 1, 1])
savefig(fig, 'fig3_seasonal_by_treatment')
plt.rcParams.update({'font.size': 11})  # reset

# ===========================================================================
# FIG 4 — end-of-season fruit condition by treatment (per year)
# ===========================================================================
print('\n=== Fig 4: end-of-season fruit condition ===')

lastHC, lastSev = load_cracking()
mon_trt = monthly.copy()
trt_map = mon_trt.groupby(['VineID','Study year'])['Treatment'].first().reset_index().rename(
    columns={'Study year':'Year'})
hc = lastHC.merge(trt_map, on=['VineID','Year']).rename(columns={'HC':'y'})
sv = lastSev.merge(trt_map, on=['VineID','Year']).rename(columns={'Sev':'y'})
hc = hc[hc['Treatment']!='Green']; sv = sv[sv['Treatment']!='Green']

plt.rcParams.update({'font.size': 12})
fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharey='row')
PANEL_LETTERS_4 = [list('abc'), list('def')]
for j, year in enumerate([2023, 2024, 2025]):
    for i, (df, ylab) in enumerate([(hc, 'Healthy clusters (%)'),
                                      (sv, 'Fruit-damage severity index')]):
        ax = axes[i, j]
        sub = df[df['Year']==year].copy()
        if sub.empty: ax.axis('off'); continue
        order = [t for t in ['Blue','Yellow','Red','White','Black'] if t in sub['Treatment'].unique()]
        data = [sub[sub['Treatment']==t]['y'].values for t in order]
        box = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                          medianprops=dict(color='black', lw=1.2))
        for b, t in zip(box['boxes'], order):
            b.set_facecolor(color_for(year, t)); b.set_alpha(0.75)
        for t_i, t in enumerate(order, start=1):
            y_vals = sub[sub['Treatment']==t]['y'].values
            ax.scatter(np.full_like(y_vals, t_i, dtype=float)+np.random.uniform(-0.1,0.1,len(y_vals)),
                        y_vals, color='black', s=18, alpha=0.6, zorder=3)
        label_map = LABEL_2024 if year!=2023 else LABEL_2023
        ax.set_xticks(range(1, len(order)+1))
        ax.set_xticklabels([label_map.get(t,t) for t in order], rotation=25, ha='right', fontsize=11)
        ax.tick_params(axis='y', labelsize=11)
        if j==0: ax.set_ylabel(ylab, fontsize=13)
        if i==0: ax.set_title(str(year), fontsize=14, pad=10)
        ax.grid(axis='y', alpha=0.3)
        ax.text(0.03, 0.95, PANEL_LETTERS_4[i][j], transform=ax.transAxes,
                fontsize=15, fontweight='bold', va='top',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
fig.tight_layout()
savefig(fig, 'fig4_fruit_condition')
plt.rcParams.update({'font.size': 11})

# ===========================================================================
# FIG 5 — SWP profiles (centroids + member trajectories)
# ===========================================================================
print('\n=== Fig 5: SWP profiles ===')
swp_mat = build_weekly_matrix(monthly, 'SWP')
swp_out, swp_cntr, swp_u, dropped, mat_f = run_fcm(swp_mat, 3, week_cols=list(range(1,16)))
# Order profiles from least-stressed to most-stressed by mean centroid value
cntr_mean = swp_cntr.mean(axis=1)
order = np.argsort(-cntr_mean)  # highest (least negative) SWP first
PROFILE_NAMES_SWP = ['Sustained high','Deficit–recovery','Sustained low']
PROFILE_COLORS = {'Sustained high':'#1f77b4','Deficit–recovery':'#ff7f0e','Sustained low':'#7f7f7f'}
old_to_new = {old:new for old,new in zip(order, PROFILE_NAMES_SWP)}

fig, ax = plt.subplots(figsize=(10,6))
weeks = np.array(mat_f.columns, dtype=int)
for i, new_name in enumerate(PROFILE_NAMES_SWP):
    old_k = order[i]
    mask = swp_out['Cluster'].values == old_k
    members = mat_f.values[mask]
    for member in members:
        ax.plot(weeks, member, color=PROFILE_COLORS[new_name], alpha=0.15, lw=0.8)
    # Plotted line: FCM centroid (not mean of members)
    ax.plot(weeks, swp_cntr[old_k], color=PROFILE_COLORS[new_name], lw=3,
            marker='o', ms=5, label=f'{new_name} centroid (n={int(mask.sum())})')
ax.set_xlabel('Week of season')  # Week 1 corresponds to the first field measurement
ax.set_ylabel('SWP (MPa)')
ax.grid(alpha=0.3)
ax.legend(loc='upper right', frameon=False)
fig.tight_layout()
savefig(fig, 'fig5_SWP_profiles')

# Save profile mapping
pd.DataFrame({'old_cluster_number':order.tolist(),
              'paper_name':PROFILE_NAMES_SWP,
              'centroid_mean_SWP_MPa':[round(float(cntr_mean[k]),3) for k in order]}).to_csv(
    os.path.join(OUT_R, 'swp_profile_naming.csv'), index=False)

# Build re-labeled SWP label DF (used by Fig 7 + 8)
swp_df = swp_out[['Cluster']].reset_index().rename(columns={'_ts':'VineID_season'})
parts = swp_df['VineID_season'].str.rsplit('_', n=1, expand=True)
swp_df['VineID'] = parts[0]; swp_df['Year'] = parts[1].astype(int)
swp_df['Profile'] = swp_df['Cluster'].map(old_to_new)

# ===========================================================================
# FIG 6 — SC profiles (same style as Fig 5)
# ===========================================================================
print('\n=== Fig 6: SC profiles ===')
sc_mat = build_weekly_matrix(monthly, 'Stotmatal CondUctance')
sc_out, sc_cntr, sc_u, dropped_sc, matf_sc = run_fcm(sc_mat, 3, week_cols=[5,6,7,8,9,10,11,12,13,14])
cntr_mean_sc = sc_cntr.mean(axis=1)
order_sc = np.argsort(-cntr_mean_sc)  # higher conductance = less stressed = high
PROFILE_NAMES_SC = ['High conductance','Intermediate','Low conductance']
PROFILE_COLORS_SC = {'High conductance':'#1f77b4','Intermediate':'#ff7f0e','Low conductance':'#7f7f7f'}
old_to_new_sc = {old:new for old,new in zip(order_sc, PROFILE_NAMES_SC)}

fig, ax = plt.subplots(figsize=(10,6))
weeks_sc = np.array(matf_sc.columns, dtype=int)
for i, new_name in enumerate(PROFILE_NAMES_SC):
    old_k = order_sc[i]
    mask = sc_out['Cluster'].values == old_k
    members = matf_sc.values[mask]
    for member in members:
        ax.plot(weeks_sc, member, color=PROFILE_COLORS_SC[new_name], alpha=0.15, lw=0.8)
    ax.plot(weeks_sc, sc_cntr[old_k], color=PROFILE_COLORS_SC[new_name], lw=3,
            marker='o', ms=5, label=f'{new_name} centroid (n={int(mask.sum())})')
ax.set_xlabel('Week of season')
ax.set_ylabel('Stomatal conductance (mol m⁻² s⁻¹)')
ax.grid(alpha=0.3)
ax.legend(loc='upper right', frameon=False)
fig.tight_layout()
savefig(fig, 'fig6_SC_profiles')

# Save SC profile naming + shape descriptors
sc_shape = []
for i, new_name in enumerate(PROFILE_NAMES_SC):
    k = order_sc[i]
    c = sc_cntr[k]
    sc_shape.append({'profile':new_name, 'mean':round(float(c.mean()),3),
                     'start_wk5':round(float(c[0]),3),'end_wk14':round(float(c[-1]),3),
                     'peak_wk':int(weeks_sc[np.argmax(c)]), 'trough_wk':int(weeks_sc[np.argmin(c)])})
pd.DataFrame(sc_shape).to_csv(os.path.join(OUT_R, 'sc_profile_shape.csv'), index=False)

# ===========================================================================
# FIG 7 — 4 panels: outcomes by SWP profile
# ===========================================================================
print('\n=== Fig 7: outcomes by SWP profile ===')

# Load outcomes
firm_long = (monthly[['VineID','Study year','Flight date','Firmness (N)']]
             .dropna(subset=['Firmness (N)','VineID','Study year']))
final_firm = (firm_long.sort_values(['VineID','Study year','Flight date'])
              .groupby(['VineID','Study year'], as_index=False).tail(1)
              .rename(columns={'Firmness (N)':'Firmness','Study year':'Year'}))
yld = load_yearly_info()[['VineID','Year','TotalWeight','BerryWeight','ClustersPerVine']]

outcomes = [('BerryWeight','Berry weight (g)', yld),
            ('Firmness','End-of-season firmness (N)', final_firm),
            ('HealthyPct','Healthy clusters (%)', lastHC.rename(columns={'HC':'HealthyPct'})),
            ('Severity','Fruit-damage severity index', lastSev.rename(columns={'Sev':'Severity'}))]

from statsmodels.stats.multicomp import pairwise_tukeyhsd as _tukey
def _fmt_p_bracket(p):
    if p < 0.001: return 'p < 0.001'
    return f'p = {p:.3f}'
plt.rcParams.update({'font.size': 12})
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
axes = axes.flatten()
PROFILE_ORDER = ['Sustained high','Deficit–recovery','Sustained low']
YEAR_COLORS = {2023:'#000000', 2024:'#1f77b4', 2025:'#d62728'}
fig7_brackets_log = []
for idx, (col, label, df) in enumerate(outcomes):
    ax = axes[idx]
    mg = swp_df.merge(df, on=['VineID','Year']).dropna(subset=[col,'Profile'])
    data = [mg[mg['Profile']==p][col].values for p in PROFILE_ORDER]
    n_per = [len(d) for d in data]
    box = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                      medianprops=dict(color='black',lw=1.5))
    for b, p in zip(box['boxes'], PROFILE_ORDER):
        b.set_facecolor(PROFILE_COLORS[p]); b.set_alpha(0.55)
    for i, p in enumerate(PROFILE_ORDER, start=1):
        sub = mg[mg['Profile']==p]
        for yr, g in sub.groupby('Year'):
            ax.scatter(np.full(len(g), i, dtype=float) + np.random.uniform(-0.12,0.12,len(g)),
                       g[col].values, color=YEAR_COLORS.get(yr,'black'),
                       s=26, alpha=0.75, edgecolor='white', zorder=5,
                       label=f'{yr}' if (idx==0 and (i==1)) else None)
    ax.set_xticks(range(1, len(PROFILE_ORDER)+1))
    # n labels under each phenotype name
    x_labels = [f'{p}\nn = {n}' for p, n in zip(PROFILE_ORDER, n_per)]
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.tick_params(axis='y', labelsize=11)
    ax.set_ylabel(label, fontsize=13); ax.grid(axis='y', alpha=0.3)
    ax.text(0.02, 0.97, 'abcd'[idx], transform=ax.transAxes, fontsize=15, fontweight='bold', va='top',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))

    # Tukey significance brackets (p < 0.05 only)
    try:
        tk = _tukey(mg[col].astype(float), mg['Profile'].astype(str), alpha=0.05)
        sig_pairs = []
        for row in tk.summary().data[1:]:
            g1, g2, _, p_adj, *_ = row
            if float(p_adj) < 0.05:
                sig_pairs.append((str(g1), str(g2), float(p_adj)))
    except Exception:
        sig_pairs = []
    if sig_pairs:
        ymin, ymax = ax.get_ylim()
        yspan = ymax - ymin
        step = yspan * 0.07
        base = ymax + yspan * 0.04
        drawn = []
        for g1, g2, p in sig_pairs:
            try:
                i1 = PROFILE_ORDER.index(g1); i2 = PROFILE_ORDER.index(g2)
            except ValueError:
                continue
            x1, x2 = sorted([i1+1, i2+1])
            y_bar = base + step * len(drawn)
            ax.plot([x1, x1, x2, x2], [y_bar, y_bar+yspan*0.01, y_bar+yspan*0.01, y_bar],
                    lw=1.2, color='black')
            ax.text((x1+x2)/2, y_bar + yspan*0.015, _fmt_p_bracket(p),
                    ha='center', va='bottom', fontsize=10)
            drawn.append(f'{g1} vs {g2}: {_fmt_p_bracket(p)}')
        ax.set_ylim(ymin, base + step * max(1, len(drawn)) + yspan*0.03)
        fig7_brackets_log.append({'panel':'abcd'[idx], 'outcome':col, 'brackets':';'.join(drawn)})
    else:
        fig7_brackets_log.append({'panel':'abcd'[idx], 'outcome':col, 'brackets':'none (no Tukey pair p<0.05)'})

# One legend for seasons
handles = [plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=c, label=str(y), markersize=9,
                      markeredgecolor='white')
           for y,c in YEAR_COLORS.items()]
fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=12, frameon=False)
fig.tight_layout(rect=[0, 0.04, 1, 1])
savefig(fig, 'fig7_outcomes_by_SWP_profile')
plt.rcParams.update({'font.size': 11})
pd.DataFrame(fig7_brackets_log).to_csv(os.path.join(ROOT, 'results', 'paper', 'round3',
                                                     'fig7_brackets_drawn.csv'), index=False)

# fig7_stats.csv — per-outcome ANOVA, KW, eta2, eps2, Tukey pairs, Year-adjusted + mixed VineID
def fmt_p(x):
    if pd.isna(x): return 'n/a'
    return '<0.001' if x < 0.001 else f'{x:.3f}'

stats_rows = []
for col, label, df in outcomes:
    mg = swp_df.merge(df, on=['VineID','Year']).dropna(subset=[col,'Profile'])
    mg['Profile_cat'] = pd.Categorical(mg['Profile'], categories=PROFILE_ORDER, ordered=True)
    groups = [mg[mg['Profile']==p][col].astype(float).values for p in PROFILE_ORDER]
    n = len(mg); k = sum(1 for g in groups if len(g)>0)
    try:
        F, pA = f_oneway(*groups); H, pK = kruskal(*groups)
    except Exception:
        F=pA=H=pK=np.nan
    # Effect sizes
    grand = pd.Series(np.concatenate(groups)).mean()
    ssb = sum(len(g)*(np.mean(g)-grand)**2 for g in groups)
    ssw = sum(((g - np.mean(g))**2).sum() for g in groups)
    eta2 = ssb/(ssb+ssw) if (ssb+ssw)>0 else np.nan
    eps2 = (H-k+1)/(n-k) if (not pd.isna(H)) and n>k else np.nan
    # Tukey
    try:
        tk = pairwise_tukeyhsd(mg[col].astype(float), mg['Profile'].astype(str), alpha=0.05)
        tuk_pairs = ';'.join([f'{a}vs{b}:{fmt_p(float(p))}' for a,b,p in
                               zip(tk.groupsunique[tk._multicomp.pairindices[0]],
                                   tk.groupsunique[tk._multicomp.pairindices[1]],
                                   tk.pvalues)])
    except Exception:
        tuk_pairs = 'n/a'
    # Year-adjusted OLS
    try:
        mg2 = mg.copy(); mg2['Year'] = mg2['Year'].astype(int).astype('category')
        m_ols = smf.ols(f'{col} ~ C(Profile) + C(Year)', data=mg2).fit()
        aov = sm.stats.anova_lm(m_ols, typ=2)
        p_prof_adj = aov.loc['C(Profile)','PR(>F)']
    except Exception:
        p_prof_adj = np.nan
    # Mixed model (1|VineID)
    try:
        md = smf.mixedlm(f'{col} ~ C(Profile)', data=mg, groups=mg['VineID']).fit(reml=False)
        md0 = smf.mixedlm(f'{col} ~ 1',          data=mg, groups=mg['VineID']).fit(reml=False)
        from scipy.stats import chi2
        LR = 2*(md.llf - md0.llf); df_ = md.df_modelwc - md0.df_modelwc
        p_mix = 1 - chi2.cdf(LR, max(1,int(df_)))
    except Exception:
        p_mix = np.nan
    stats_rows.append({'outcome':col,'n':n,
                       'ANOVA_p':fmt_p(pA),'KW_p':fmt_p(pK),
                       'eta2':round(eta2,3) if not pd.isna(eta2) else np.nan,
                       'eps2':round(eps2,3) if not pd.isna(eps2) else np.nan,
                       'Tukey_pairs':tuk_pairs,
                       'Profile_p_year_adj_OLS':fmt_p(p_prof_adj),
                       'Profile_p_vine_random':fmt_p(p_mix)})
pd.DataFrame(stats_rows).to_csv(os.path.join(OUT_R, 'fig7_stats.csv'), index=False)
print('Saved fig7_stats.csv')

# ===========================================================================
# FIG 8 — Accumulated trunk growth
# Panel a: cumulative TG by treatment and season; Panel b: TG cluster centroids k=3
# ===========================================================================
print('\n=== Fig 8: accumulated TG ===')

# Build cumulative TG from daily `Trunk growth`
d = daily[['VineID','Study year','Date','TG']].dropna(subset=['TG','Date']).copy()
d['Study year'] = d['Study year'].astype(int)
# Growing season window
d = d[(d['Date'].dt.month>=5) & ((d['Date'].dt.month<10) |
                                   ((d['Date'].dt.month==10)&(d['Date'].dt.day<=1)))]
d = d.sort_values(['VineID','Study year','Date'])
d['cumTG'] = d.groupby(['VineID','Study year'])['TG'].cumsum()

# Add treatment
trt_lookup = mon_trt.groupby('VineID')['Treatment'].first().to_dict()
d['Treatment'] = d['VineID'].map(trt_lookup)
d = d[d['Treatment']!='Green']

# Panel a — three season sub-panels sharing the y-axis
fig = plt.figure(figsize=(17, 6.5))
# Use a 1x4 grid: first 3 cells for seasons, last cell for panel b (will be a nested grid)
import matplotlib.gridspec as gridspec
outer = gridspec.GridSpec(1, 2, width_ratios=[2.2, 1], figure=fig, wspace=0.18)
inner_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.08)
ax_a_axes = [fig.add_subplot(inner_a[0, j]) for j in range(3)]
ax_b = fig.add_subplot(outer[1])

for j, yr in enumerate([2023, 2024, 2025]):
    ax = ax_a_axes[j]
    sub = d[d['Study year']==yr]
    for trt, g in sub.groupby('Treatment'):
        if trt=='Green': continue
        daily_mean = g.groupby('Date')['cumTG'].mean()
        label_map = LABEL_2023 if yr==2023 else LABEL_2024
        ax.plot(daily_mean.index, daily_mean.values, color=color_for(yr, trt),
                lw=1.6, label=label_map.get(trt, trt))
    ax.set_xlim(pd.Timestamp(f'{yr}-04-15'), pd.Timestamp(f'{yr}-10-15'))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.set_title(str(yr), fontsize=11)
    ax.grid(alpha=0.3)
    if j == 0:
        ax.set_ylabel('Cumulative trunk growth (µm)')
        ax.text(0.04, 0.95, 'a', transform=ax.transAxes, fontsize=14,
                fontweight='bold', va='top',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
    else:
        ax.tick_params(axis='y', labelleft=False)
    # Season-specific legend below each sub-panel
    ax.legend(fontsize=7, loc='upper left', frameon=False, ncol=1)
# Share y-axis across the three season sub-panels
y_lo = min(ax.get_ylim()[0] for ax in ax_a_axes)
y_hi = max(ax.get_ylim()[1] for ax in ax_a_axes)
for ax in ax_a_axes: ax.set_ylim(y_lo, y_hi)
ax = ax_b  # continue into panel b code below

# Panel b: FCM cum-TG clusters (k=3)
# Weekly matrix aligned to first-data week
dd = d.copy()
dd['WeekOfYear'] = (dd['Date'].dt.dayofyear // 7) + 1
first_wk = dd.groupby('Study year')['WeekOfYear'].min().to_dict()
dd['Week'] = dd['WeekOfYear'] - dd['Study year'].map(first_wk) + 1
vwk = dd.groupby(['VineID','Study year','Week'])['cumTG'].max().reset_index()
vwk['_ts'] = vwk['VineID']+'_'+vwk['Study year'].astype(str)
mat_tg = vwk.pivot(index='_ts', columns='Week', values='cumTG').reindex(columns=sorted(vwk['Week'].unique()))
mat_tg = mat_tg[~mat_tg.index.astype(str).str.contains('Green', case=False)]
mat_tg_i = mat_tg.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
mc = mat_tg_i.mean(axis=0); dd_ = mat_tg_i.apply(lambda r: norm(r.values-mc.values), axis=1)
Q1,Q3 = dd_.quantile(.25), dd_.quantile(.75); IQR=Q3-Q1
mat_tgf = mat_tg_i[dd_ <= Q3+IQR]
cntr_tg, u_tg, *_ = fuzz.cluster.cmeans(mat_tgf.T.values, c=3, m=2, error=0.005,
                                         maxiter=1000, init=None, seed=SEED)
lbl_tg = np.argmax(u_tg.T, axis=1)

weeks_tg = np.array(mat_tgf.columns, dtype=int)
# Order by overall cumTG mean (low → high)
cm_order = np.argsort(cntr_tg.mean(axis=1))
tg_names = ['Low growth','Intermediate growth','High growth']
tg_colors = {'Low growth':'#7f7f7f','Intermediate growth':'#ff7f0e','High growth':'#1f77b4'}
for i, name in enumerate(tg_names):
    k = cm_order[i]
    mask = lbl_tg == k
    members = mat_tgf.values[mask]
    for member in members:
        ax.plot(weeks_tg, member, color=tg_colors[name], alpha=0.15, lw=0.8)
    ax.plot(weeks_tg, cntr_tg[k], color=tg_colors[name], lw=3, marker='o', ms=4,
            label=f'{name} centroid (n={int(mask.sum())})')
ax.set_xlabel('Week of season'); ax.set_ylabel('Cumulative trunk growth (µm)')
ax.grid(alpha=0.3)
# Panel letter in top-left; legend bottom-right so it doesn't cover it
ax.text(0.04, 0.95, 'b', transform=ax.transAxes, fontsize=14,
        fontweight='bold', va='top',
        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
ax.legend(frameon=False, loc='lower right', fontsize=9)
fig.tight_layout()
savefig(fig, 'fig8_cumulativeTG')

# ARI(TG, SWP)
tg_df = pd.DataFrame({'Cluster': lbl_tg}, index=mat_tgf.index).reset_index().rename(columns={'index':'_ts'})
parts = tg_df['_ts'].str.rsplit('_', n=1, expand=True)
tg_df['VineID'] = parts[0]; tg_df['Year'] = parts[1].astype(int)
tg_name_map = {k_orig: name for k_orig, name in zip(cm_order, tg_names)}
tg_df['TG_Profile'] = tg_df['Cluster'].map(tg_name_map)

swp_prof_for_merge = swp_df[['VineID','Year','Profile']].rename(columns={'Profile':'SWP_Profile'})
tg_vs_swp = tg_df.merge(swp_prof_for_merge, on=['VineID','Year'], how='inner')
ari_tg_swp = adjusted_rand_score(tg_vs_swp['Cluster'],
                                   swp_df.set_index(['VineID','Year']).loc[list(zip(tg_vs_swp['VineID'],tg_vs_swp['Year'])), 'Cluster'].values)
print(f'TG k=3 clusters vs SWP profiles: n={len(tg_vs_swp)}, ARI={ari_tg_swp:.3f}')

# Outcome tests for TG clusters (same four)
stats_rows_tg = []
for col, label, df in outcomes:
    mg = tg_df.merge(df, on=['VineID','Year']).dropna(subset=[col,'TG_Profile'])
    groups = [mg[mg['TG_Profile']==p][col].astype(float).values for p in tg_names]
    n = len(mg); k = sum(1 for g in groups if len(g)>0)
    try:
        F, pA = f_oneway(*groups); H, pK = kruskal(*groups)
    except Exception:
        F=pA=H=pK=np.nan
    grand = pd.Series(np.concatenate(groups)).mean()
    ssb = sum(len(g)*(np.mean(g)-grand)**2 for g in groups)
    ssw = sum(((g-np.mean(g))**2).sum() for g in groups)
    eta2 = ssb/(ssb+ssw) if (ssb+ssw)>0 else np.nan
    eps2 = (H-k+1)/(n-k) if (not pd.isna(H)) and n>k else np.nan
    try:
        mg2 = mg.copy(); mg2['Year'] = mg2['Year'].astype(int).astype('category')
        m_ols = smf.ols(f'{col} ~ C(TG_Profile) + C(Year)', data=mg2).fit()
        aov = sm.stats.anova_lm(m_ols, typ=2)
        p_prof_adj = aov.loc['C(TG_Profile)','PR(>F)']
    except Exception:
        p_prof_adj = np.nan
    stats_rows_tg.append({'outcome':col,'n':n,
                          'ANOVA_p':fmt_p(pA),'KW_p':fmt_p(pK),
                          'eta2':round(eta2,3) if not pd.isna(eta2) else np.nan,
                          'eps2':round(eps2,3) if not pd.isna(eps2) else np.nan,
                          'TG_p_year_adj_OLS':fmt_p(p_prof_adj)})
pd.DataFrame(stats_rows_tg).to_csv(os.path.join(OUT_R, 'fig8_tg_outcome_stats.csv'), index=False)

# Data check for cumulative TG
check_rows = []
for yr in [2023, 2024, 2025]:
    sub = d[d['Study year']==yr]
    n_decrease = 0
    for (vid, _), g in sub.groupby(['VineID','Study year']):
        g = g.sort_values('Date')
        cum = g['cumTG'].values
        if len(cum) < 2: continue
        # max drop as fraction of running max
        running_max = np.maximum.accumulate(cum)
        drawdown = (running_max - cum) / np.maximum(running_max, 1e-9)
        if np.any(drawdown > 0.05): n_decrease += 1
    check_rows.append({'year':yr,
                       'TG_units':'as stored in `Trunk growth` column (sum of daily readings)',
                       'TG_min_daily':round(float(sub['TG'].min()),4),
                       'TG_max_daily':round(float(sub['TG'].max()),4),
                       'cumTG_min':round(float(sub['cumTG'].min()),3),
                       'cumTG_max':round(float(sub['cumTG'].max()),3),
                       'n_vineseasons_with_>5pct_drop': n_decrease})
pd.DataFrame(check_rows).to_csv(os.path.join(OUT_R, 'tg_data_check.csv'), index=False)
print('\nTG data check:')
print(pd.DataFrame(check_rows).to_string(index=False))
print(f'\nARI(TG clusters, SWP profiles) saved to results/paper/')
with open(os.path.join(OUT_R, '_fig8_ari_tg_swp.txt'), 'w') as f:
    f.write(f'ARI(TG k=3, SWP k=3) = {ari_tg_swp:.3f}  (n={len(tg_vs_swp)} vine-seasons)\n')

print('\n=== All figures saved to plots/paper/ (PNG+PDF) ===')
