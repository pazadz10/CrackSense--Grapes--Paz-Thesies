"""Paper revision — Task 1 (irrigation totals vs Kushwaha) + Task 2 (unit of observation)."""
import os, sys, re
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT, DB, load_monthly, load_yearly_info, clean_treeid, make_vineid
import warnings; warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'results', 'paper'); os.makedirs(OUT, exist_ok=True)

print('=== Task 1 — irrigation totals ===\n')

# Load Constant information — annual totals
const = pd.read_excel(DB, sheet_name='Constant information')
const.columns = const.columns.str.strip()
const = const.rename(columns={'Treatment':'Treatment','Water ha year-1':'Water_ha_yr',
                               'Irrigations per week':'Freq'})
const['Treatment'] = const['Treatment'].astype(str).str.strip()
const['Study year'] = pd.to_numeric(const['Study year'], errors='coerce').astype('Int64')

# Growing-season rain from Sensor daily measurement (per year, per Site)
daily = pd.read_excel(DB, sheet_name='Sensor daily measurement')
daily.columns = daily.columns.str.strip()
daily = daily[['Study year','Treatment','Date','Rain','ET0']]
daily['Study year'] = pd.to_numeric(daily['Study year'], errors='coerce')
daily['Date'] = pd.to_datetime(daily['Date'], errors='coerce')
daily = daily.dropna(subset=['Study year','Date'])
daily['Study year'] = daily['Study year'].astype(int)

# Rain is the SAME per year (one weather station), so take per-year unique daily values
rain_per_year = (daily.dropna(subset=['Rain'])
                  .groupby(['Study year','Date'])['Rain'].first().reset_index())
print('Daily Rain rows per year:', rain_per_year.groupby('Study year').size().to_dict())

# No daily IRRIGATION column in the data. Only annual total + frequency.
# Harvest date: last date in monthly measurements per year (field measurements end at harvest).
monthly = load_monthly()
harvest_date = (monthly.groupby('Study year')['Flight date'].max()
                .reset_index().rename(columns={'Flight date':'HarvestDate'}))
print('\nHarvest dates (last monthly flight per year):')
print(harvest_date.to_string(index=False))

# Compile Task 1 table
annual = (const.dropna(subset=['Study year'])
          .groupby(['Study year','Treatment'])['Water_ha_yr'].first().reset_index())
annual = annual[annual['Treatment']!='Green']
annual = annual.merge(harvest_date, on='Study year', how='left')

# Period A: "full period currently used in Table 1" = annual total as reported
# Period B: "start of irrigation to harvest" — cannot be computed because no daily irrigation data
annual['period_A_value_mm'] = annual['Water_ha_yr']  # as stored (unit uncertain, see note)
annual['period_B_value_mm'] = np.nan  # not computable
annual['period_A_start'] = annual['Study year'].astype(str) + '-01-01'
annual['period_A_end']   = annual['Study year'].astype(str) + '-12-31'
annual['period_B_start'] = 'n/a (no daily irrigation column)'
annual['period_B_end']   = annual['HarvestDate'].astype(str)
annual['harvest_source'] = 'last monthly flight date per season'
annual.to_csv(os.path.join(OUT, 'irrigation_totals.csv'), index=False)
print('\nAnnual irrigation (col: Water ha year-1) per treatment:')
print(annual.to_string(index=False))

# Kushwaha reference
kushwaha = pd.DataFrame({
    'Study year':[2024,2025], 'Treatment':['Blue','Blue'],
    'kushwaha_mm':[796, 978]
})
print('\nKushwaha reference (Blue=High):')
print(kushwaha.to_string(index=False))
kushwaha.to_csv(os.path.join(OUT, 'kushwaha_reference.csv'), index=False)

# Audit: thesis manuscript says 888 / 1121 vs data says 796 / NaN
audit = pd.DataFrame({
    'source':['thesis manuscript (2024 High)','thesis manuscript (2025 High)',
              'Kushwaha 2026 (2024 High)',   'Kushwaha 2026 (2025 High)',
              'Data: Water ha year-1 (2024 Blue)', 'Data: Water ha year-1 (2025 Blue)'],
    'mm': [888, 1121, 796, 978,
           int(annual.query("`Study year`==2024 and Treatment=='Blue'")['Water_ha_yr'].iloc[0])
             if len(annual.query("`Study year`==2024 and Treatment=='Blue'")) else np.nan,
           annual.query("`Study year`==2025 and Treatment=='Blue'")['Water_ha_yr'].iloc[0]
             if len(annual.query("`Study year`==2025 and Treatment=='Blue'")) else np.nan],
})
audit.to_csv(os.path.join(OUT, 'irrigation_audit.csv'), index=False)
print('\nAudit table:')
print(audit.to_string(index=False))

# ─── Task 2 ─────────────────────────────────────────────────────────────
print('\n\n=== Task 2 — unit of observation ===\n')

# Count TreeIDs per (year, treatment). Replicate/block column?
# Check Constant information and Field Yearly Information for block/replicate col.
yr_info = load_yearly_info()
col_for_block = [c for c in yr_info.columns if 'block' in c.lower() or 'repl' in c.lower()
                  or 'variance' in c.lower() or 'row' in c.lower()]
print(f'Columns possibly indicating blocks/replicates: {col_for_block}')
# Pull the Variance Zone and Row-and-Line columns from Field Yearly Information
raw = pd.read_excel(DB, sheet_name='Field Yearly Information', header=None)
raw.columns = raw.iloc[0].astype(str).str.strip().tolist()
raw = raw.iloc[3:].reset_index(drop=True)
block_cols = [c for c in raw.columns if any(k in c.lower() for k in ['variance','row'])]
print(f'Raw block-like columns: {block_cols}')

# TreeIDs per (year, treatment)
monthly.columns = monthly.columns.str.strip()
ttl = monthly.groupby(['Study year','Treatment','TreeID_clean']).size().reset_index()
counts = ttl.groupby(['Study year','Treatment'])['TreeID_clean'].nunique().reset_index()
counts.columns = ['Study year','Treatment','n_TreeIDs']
print('\nTreeIDs per (year, treatment):')
print(counts.to_string(index=False))
counts.to_csv(os.path.join(OUT, 'treeids_per_treatment.csv'), index=False)

# Identical-value check for 2-vine pairs: this requires knowing which 2 vines are in the same block.
# With only TreeID_clean + treatment + year, we treat pairs of vines within the same (treatment, year)
# and check the share of identical values per date per variable.
def pair_identical_share(df, varname, datecol):
    """For each (treatment, year, date), look at all pairs of (TreeID, value).
    Report share of identical pairs across the whole table."""
    df2 = df.copy(); df2.columns = df2.columns.str.strip()
    sub = df2.dropna(subset=[varname, datecol, 'TreeID_clean','Treatment','Study year']).copy()
    pairs_total = 0; pairs_identical = 0
    for (yr, trt, d), g in sub.groupby(['Study year','Treatment', datecol]):
        vals = g[varname].values
        for i in range(len(vals)):
            for j in range(i+1, len(vals)):
                pairs_total += 1
                if abs(vals[i] - vals[j]) < 1e-9:
                    pairs_identical += 1
    return pairs_total, pairs_identical

share_rows = []
for var in ['SWP','Stotmatal CondUctance','Firmness (N)']:
    total, same = pair_identical_share(monthly, var, 'Flight date')
    share_rows.append({'variable':var,'total_pairs':total,'identical_pairs':same,
                        'share_identical': round(same/total, 4) if total else np.nan})

# For HC / Sev: load cracking data and check same way
from pipeline import load_cracking as _load_crack
hc_df, sev_df = _load_crack()

# The cracking table structure: per VineID + Year single value. There are no in-year replicate measurements
# on the SAME date across trees in the same treatment — we instead ask: do any two vines within
# (year, treatment) have identical healthy-cluster % or severity? That would suggest blocks.
def same_outcome_share(df, outcome):
    df = df.copy()
    # TreeID_clean + treatment
    monthly2 = monthly.copy(); monthly2.columns = monthly2.columns.str.strip()
    trt_map = monthly2.groupby(['TreeID_clean','Study year'])['Treatment'].first().to_dict()
    df['Treatment'] = df.apply(lambda r: trt_map.get((r['VineID'].split('_',1)[-1], r['Year']), None), axis=1)
    tot = 0; same = 0
    for (yr, trt), g in df.dropna(subset=[outcome,'Treatment']).groupby(['Year','Treatment']):
        vs = g[outcome].values
        for i in range(len(vs)):
            for j in range(i+1, len(vs)):
                tot += 1
                if abs(vs[i]-vs[j]) < 1e-9: same += 1
    return tot, same
tot, same = same_outcome_share(hc_df, 'HC')
share_rows.append({'variable':'HealthyClusters%','total_pairs':tot,'identical_pairs':same,
                    'share_identical': round(same/tot, 4) if tot else np.nan})
tot, same = same_outcome_share(sev_df, 'Sev')
share_rows.append({'variable':'SeverityIndex','total_pairs':tot,'identical_pairs':same,
                    'share_identical': round(same/tot, 4) if tot else np.nan})
share_tbl = pd.DataFrame(share_rows)
share_tbl.to_csv(os.path.join(OUT, 'identical_value_shares.csv'), index=False)
print('\nIdentical-pair share per variable (same treatment × year × date):')
print(share_tbl.to_string(index=False))

# _e/_w suffix: check raw sensor TreeID column for suffix
raw_s = pd.read_excel(DB, sheet_name='Sensor daily measurement', usecols=['Study year','TreeID'])
raw_s['Study year'] = pd.to_numeric(raw_s['Study year'], errors='coerce')
raw_s = raw_s.dropna()
raw_s['has_ew'] = raw_s['TreeID'].astype(str).str.lower().str.extract(r'[_-](e|w)$', expand=False).notna()
ew_counts = raw_s.groupby('Study year')['has_ew'].agg(['sum','count'])
ew_counts.columns = ['rows_with_ew','total_rows']
print('\n_e/_w suffix presence in daily sensor TreeID per year:')
print(ew_counts.to_string())
ew_counts.to_csv(os.path.join(OUT, 'ew_suffix_counts.csv'))

# Unit-of-observation summary
unit = pd.DataFrame({
    'metric':['n_TreeIDs per (year, treatment)',
              'identical-value share (SWP)',
              'identical-value share (SC)',
              'identical-value share (Firmness)',
              'identical-value share (Healthy %)',
              'identical-value share (Severity)',
              '_e/_w suffix in raw TreeID (daily)'],
    'value':[counts.to_dict('records'),
             share_tbl.query("variable=='SWP'")['share_identical'].iloc[0],
             share_tbl.query("variable=='Stotmatal CondUctance'")['share_identical'].iloc[0],
             share_tbl.query("variable=='Firmness (N)'")['share_identical'].iloc[0],
             share_tbl.query("variable=='HealthyClusters%'")['share_identical'].iloc[0],
             share_tbl.query("variable=='SeverityIndex'")['share_identical'].iloc[0],
             ew_counts.to_dict('index')],
})
unit.to_csv(os.path.join(OUT, 'unit_of_observation.csv'), index=False)
print('\nSaved task 1 + 2 outputs to results/paper/')
