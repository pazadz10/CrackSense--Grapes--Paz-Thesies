"""Shared helpers for N1 and N2 normalizations (Round 2 follow-up).

N1: signal intensity vs reference vines (Ru et al. 2021).
    MDS -> ratio   value / mean(ref)  within (plot-year, date)
    TG, SM40 -> difference  value - mean(ref)  within (plot-year, date)
    Reference vines: 2023 Blue+Yellow; 2024/2025 Blue.

N2 (FIXED): daily z-score across vines within the SAME plot-year AND DATE.
    Per date: z = (value - mean_of_other_vines_that_day) / std_of_other_vines_that_day
    Previously N2 was per plot-year only (across all days) — not per day. That bug
    is fixed here. A per-day z-score requires >= 2 vines reporting that day, which
    is always true for these sensors in these years.
"""
import numpy as np
import pandas as pd

REF = {2023: ['Blue','Yellow'], 2024: ['Blue'], 2025: ['Blue']}


def add_treatment_plot_ref(daily, monthly):
    """Add Treatment, Plot, is_ref columns to the daily sensor DataFrame."""
    from pipeline import plot_for_year
    mon = monthly.rename(columns={'Treatment ':'Treatment'})
    mon['Treatment'] = mon['Treatment'].astype(str).str.strip()
    trt_map = mon.groupby('VineID')['Treatment'].first().to_dict()
    out = daily.copy()
    out['Treatment'] = out['VineID'].map(trt_map)
    out = out.dropna(subset=['Treatment'])
    out = out[out['Treatment']!='Green'].copy()
    out['Study year'] = out['Study year'].astype(int)
    out['Plot'] = out['Study year'].apply(plot_for_year)
    out['is_ref'] = [t in REF.get(y, []) for t, y in zip(out['Treatment'], out['Study year'])]
    return out


def normalize_N1(df, vars_kinds=(('MDS_fixed','ratio'), ('TG','diff'), ('SM40','diff'))):
    """N1: signal vs reference vines within (Plot, Year, Date)."""
    out = df.copy()
    for var, kind in vars_kinds:
        if var not in out.columns: continue
        refmean = (out[out['is_ref']]
                   .groupby(['Plot','Study year','Date'])[var].mean()
                   .rename(f'{var}_refmean').reset_index())
        out = out.merge(refmean, on=['Plot','Study year','Date'], how='left')
        if kind == 'ratio':
            out[f'{var}_N1'] = out[var] / out[f'{var}_refmean']
        else:
            out[f'{var}_N1'] = out[var] - out[f'{var}_refmean']
    return out


def normalize_N2(df, vars_=('MDS_fixed','TG','SM40')):
    """N2 (FIXED): per-day z-score within same plot-year.
    z_i(day) = (x_i - mean_vines_that_day) / std_vines_that_day
    """
    out = df.copy()
    for var in vars_:
        if var not in out.columns: continue
        grp = out.groupby(['Plot','Study year','Date'])[var]
        mu  = grp.transform('mean')
        sd  = grp.transform('std')
        # Guard against zero-std (single vine that day) — leave as NaN
        out[f'{var}_N2'] = (out[var] - mu) / sd.replace(0, np.nan)
    return out


def normalize_all(df):
    """Shortcut: add N1 and N2 columns for MDS_fixed, TG, SM40."""
    df = normalize_N1(df)
    df = normalize_N2(df)
    return df
