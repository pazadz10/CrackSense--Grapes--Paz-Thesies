"""Task 5 — Linear mixed model for SWP ~ C(treatment) * week + (1|VineID), per season.
Also: one-way ANOVA/KW on vine-level seasonal mean SWP by treatment + Tukey, per season."""
import os, sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy.stats import f_oneway, kruskal
from statsmodels.stats.multicomp import pairwise_tukeyhsd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT, load_monthly, WEEK_MAP

OUT = os.path.join(ROOT, 'results', 'revision', 'task5'); os.makedirs(OUT, exist_ok=True)
monthly = load_monthly()
monthly = monthly.rename(columns={'Treatment ':'Treatment'})
monthly['Treatment'] = monthly['Treatment'].astype(str).str.strip()
monthly['DateKey'] = monthly['Flight date'].dt.strftime('%Y-%m-%d')
monthly['Week'] = monthly['DateKey'].map(WEEK_MAP)
df = monthly.dropna(subset=['SWP','Treatment','VineID','Week','Study year'])
df = df[df['Treatment']!='Green'].copy()
df['Week'] = df['Week'].astype(int)

mixed_rows = []
anova_rows = []
tukey_rows = []
for yr in sorted(df['Study year'].unique()):
    sub = df[df['Study year']==yr].copy()
    # Linear mixed model: SWP ~ C(Treatment) * Week + (1|VineID)
    try:
        md = smf.mixedlm('SWP ~ C(Treatment) * Week', sub, groups=sub['VineID']).fit(reml=False)
        # Wald tests on main effect of Treatment and the Treatment:Week interaction
        # via LR tests (compare to reduced)
        md_no_int = smf.mixedlm('SWP ~ C(Treatment) + Week', sub, groups=sub['VineID']).fit(reml=False)
        md_no_tr  = smf.mixedlm('SWP ~ Week', sub, groups=sub['VineID']).fit(reml=False)
        def lr(full, red):
            lr = 2*(full.llf - red.llf); df_ = full.df_modelwc - red.df_modelwc
            from scipy.stats import chi2
            return lr, df_, 1-chi2.cdf(lr, max(1, int(df_)))
        lr_tr, df_tr, p_tr = lr(md_no_int, md_no_tr)
        lr_int, df_int, p_int = lr(md, md_no_int)
        mixed_rows.append({'year':int(yr),'n_obs':len(sub),'n_vines':sub['VineID'].nunique(),
                           'LR_Treatment_main':round(lr_tr,2),'df':int(df_tr),'p_Treatment':round(p_tr,4),
                           'LR_Treatment_x_Week':round(lr_int,2),'p_TxW':round(p_int,4)})
    except Exception as e:
        mixed_rows.append({'year':int(yr),'error':str(e)[:80]})
    # One-way ANOVA/KW on vine-level seasonal mean SWP by treatment
    vine_mean = sub.groupby(['VineID','Treatment'])['SWP'].mean().reset_index()
    groups = [g['SWP'].values for _,g in vine_mean.groupby('Treatment')]
    if len(groups)>=2 and min(len(g) for g in groups)>=2:
        F,pA = f_oneway(*groups); H,pK = kruskal(*groups)
        anova_rows.append({'year':int(yr),'n_vines':len(vine_mean),
                           'ANOVA_F':round(F,3),'p_ANOVA':round(pA,4),
                           'KW_H':round(H,3),'p_KW':round(pK,4)})
        try:
            tk = pairwise_tukeyhsd(vine_mean['SWP'], vine_mean['Treatment'], alpha=0.05)
            for i, (a,b,p) in enumerate(zip(tk.groupsunique[tk._multicomp.pairindices[0]],
                                             tk.groupsunique[tk._multicomp.pairindices[1]],
                                             tk.pvalues)):
                tukey_rows.append({'year':int(yr),'pair':f'{a} vs {b}','p_adj':round(p,4)})
        except Exception: pass

mixed_tbl = pd.DataFrame(mixed_rows)
anova_tbl = pd.DataFrame(anova_rows)
tuk_tbl = pd.DataFrame(tukey_rows)
print('\nMixed model (per season):'); print(mixed_tbl.to_string(index=False))
print('\nOne-way ANOVA/KW on seasonal mean SWP by treatment:'); print(anova_tbl.to_string(index=False))
print('\nTukey pairs:'); print(tuk_tbl.to_string(index=False))

mixed_tbl.to_csv(os.path.join(OUT, 'mixed_model_per_season.csv'), index=False)
anova_tbl.to_csv(os.path.join(OUT, 'anova_season_mean.csv'), index=False)
tuk_tbl.to_csv(os.path.join(OUT, 'tukey_season_mean.csv'), index=False)

with open(os.path.join(ROOT, 'results', 'revision', 'REVISION_RESULTS.md'), 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 5 — SWP by treatment (mixed model + seasonal-mean ANOVA)\n\n')
    f.write('### Linear mixed model per season\n\n')
    f.write('`SWP ~ C(Treatment) * Week + (1 | VineID)` fit by ML; LR tests for the Treatment main effect and the Treatment×Week interaction vs reduced models.\n\n')
    f.write(mixed_tbl.to_markdown(index=False) + '\n\n')
    f.write('### One-way ANOVA/KW on vine-level seasonal mean SWP\n\n')
    f.write(anova_tbl.to_markdown(index=False) + '\n\n')
    f.write('### Tukey pairwise (seasonal mean SWP by treatment)\n\n')
    f.write(tuk_tbl.to_markdown(index=False) + '\n\n')
    f.write('### Interpretation\n\n')
    f.write('A significant Treatment main effect means irrigation protocols differ in overall SWP level; a significant Treatment×Week interaction means they diverge or converge over the season. Together they are the direct test of "SWP separates irrigation treatments" claimed in §5.1.1 of the thesis.\n\n')
print('Task 5 done.')
