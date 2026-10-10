"""Post-hoc pairwise tests (Tukey HSD + Dunn) for cluster x cracking + x firmness."""
import pandas as pd, numpy as np, re, os
from numpy.linalg import norm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import skfuzzy as fuzz

try:
    import scikit_posthocs as sp
    HAS_DUNN = True
except ImportError:
    HAS_DUNN = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB   = os.path.join(ROOT, "data", "WP3_DataBase_2025.xlsx")
YALL = os.path.join(ROOT, "data", "Yearly_all.xlsx")

def parse(s):
    parts = str(s).strip().split('.')
    if len(parts)!=3: return pd.to_datetime(s, errors='coerce')
    d,mo,y = parts
    if len(y)==2: y='20'+y
    return pd.to_datetime(f'{int(d):02d}.{int(mo):02d}.{y}', format='%d.%m.%Y', errors='coerce')
def clean(t):
    c = str(t).strip().lower().replace(' ',''); c = re.sub(r'[_-](e|w)$','',c); return c.capitalize()
WEEK_MAP = {'2023-05-10':2,'2023-05-24':3,'2023-05-31':4,'2023-06-11':5,'2023-06-19':6,'2023-07-05':7,'2023-07-16':8,'2023-07-26':9,'2023-08-06':10,'2023-08-17':11,'2023-08-27':12,'2023-09-07':13,'2023-09-26':14,'2024-05-02':1,'2024-05-15':2,'2024-05-26':3,'2024-06-06':4,'2024-06-17':5,'2024-06-25':6,'2024-07-08':7,'2024-07-18':8,'2024-07-28':9,'2024-08-08':10,'2024-08-20':11,'2024-08-26':12,'2024-09-05':13,'2024-09-15':14,'2024-09-30':15,'2025-04-28':1,'2025-05-08':2,'2025-05-19':3,'2025-05-29':4,'2025-06-22':6,'2025-07-02':7,'2025-07-14':8,'2025-07-23':9,'2025-08-05':10,'2025-08-17':11,'2025-08-26':12,'2025-09-07':13,'2025-09-16':14,'2025-09-29':15}

m = pd.read_excel(DB, sheet_name=" Field Monthly measurements")
m.columns = m.columns.str.strip()
m['TreeID_clean'] = m['TreeID'].apply(clean); m['Flight date'] = m['Flight date'].apply(parse)

def wkly(col):
    d = m.copy()
    d['TreeID_season'] = d['TreeID_clean'].astype(str)+'_'+d['Study year'].astype(int).astype(str)
    d['Week'] = d['Flight date'].dt.strftime('%Y-%m-%d').map(WEEK_MAP).astype('Int64')
    return (d.groupby(['TreeID_season','Week'], as_index=False)[col].mean()
             .pivot(index='TreeID_season', columns='Week', values=col)
             .reindex(columns=list(range(1,16))).sort_index())

def cluster(mat, k, cols=None):
    if cols is not None: mat = mat[cols]
    mat = mat[~mat.index.astype(str).str.startswith('Green')]
    mat = mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
    mc = mat.mean(axis=0); dist = mat.apply(lambda r: norm(r.values-mc.values), axis=1)
    Q1,Q3 = dist.quantile(.25), dist.quantile(.75); IQR=Q3-Q1
    mat = mat[dist<=Q3+IQR]
    _, u, *_ = fuzz.cluster.cmeans(mat.T.values, c=k, m=2, error=0.005, maxiter=1000, init=None, seed=42)
    out = mat.copy(); out['Cluster'] = np.argmax(u.T, axis=1)
    return out

swp = cluster(wkly('SWP'), 3)
sc  = cluster(wkly('Stotmatal CondUctance'), 3, cols=[5,6,7,8,9,10,11,12,13,14])
firm= cluster(wkly('Firmness (N)'), 3, cols=[11,12,13,14])

def melt_crack(sh, year, name):
    d = pd.read_excel(YALL, sh); d.columns = d.columns.astype(str).str.strip()
    d = d.rename(columns={'TreeID':'TreeID_raw'})
    idv = [c for c in d.columns if c.lower() in ('treeid_raw','treatment')]
    vv  = [c for c in d.columns if c not in idv]
    L = d.melt(id_vars=idv, value_vars=vv, var_name='Date', value_name=name)
    L['Date'] = pd.to_datetime(L['Date'], dayfirst=True, errors='coerce')
    L['TreeID_norm'] = L['TreeID_raw'].astype(str).str.strip().str.lower().str.replace(r'[_\-](e|w)$','',regex=True)
    L['Study year'] = year; return L

HC = pd.concat([melt_crack(s,y,'HC') for s,y in [('HC_2023',2023),('HC_2024',2024),('HC_2025',2025)]], ignore_index=True)
SV = pd.concat([melt_crack(s,y,'Sev') for s,y in [('Sev_2023',2023),('Sev_2024',2024),('Sev_2025',2025)]], ignore_index=True)
lastHC = (HC.dropna(subset=['HC']).sort_values(['TreeID_norm','Date']).groupby(['TreeID_norm','Study year'], as_index=False).tail(1))
lastSV = (SV.dropna(subset=['Sev']).sort_values(['TreeID_norm','Date']).groupby(['TreeID_norm','Study year'], as_index=False).tail(1))

firm_long = (m[['TreeID_clean','Study year','Flight date','Firmness (N)']]
             .dropna(subset=['Firmness (N)','TreeID_clean','Study year']).copy())
firm_long['Study year'] = firm_long['Study year'].astype(int)
firm_long['TreeID_norm'] = firm_long['TreeID_clean'].astype(str).str.lower()
lastFirm = (firm_long.sort_values(['TreeID_norm','Study year','Flight date'])
            .groupby(['TreeID_norm','Study year'], as_index=False).tail(1)
            .rename(columns={'Firmness (N)':'Firm'})[['TreeID_norm','Study year','Firm']])

def merge(cl, base, col):
    d = cl.reset_index()[['TreeID_season','Cluster']].copy()
    p = d['TreeID_season'].str.rsplit('_', n=1, expand=True)
    d['TreeID_norm'] = p[0].str.lower(); d['Study year'] = p[1].astype(int)
    return pd.merge(base, d, on=['TreeID_norm','Study year'], how='inner').dropna(subset=[col])

def report(name, mg, col):
    print(f'\n=== {name}  (n={len(mg)}) ===')
    means = mg.groupby('Cluster')[col].agg(['mean','std','count'])
    print(means.round(3).to_string())
    tk = pairwise_tukeyhsd(mg[col].astype(float), mg['Cluster'].astype(int), alpha=0.05)
    print('Tukey HSD:'); print(tk)
    if HAS_DUNN:
        dunn = sp.posthoc_dunn(mg, val_col=col, group_col='Cluster', p_adjust='holm')
        print('Dunn (Holm):'); print(dunn.round(4))

for cl,nm in [(swp,'SWP k=3'), (sc,'SC k=3'), (firm,'Firm k=3')]:
    report(f'{nm}  x  Healthy %', merge(cl, lastHC, 'HC'), 'HC')
    report(f'{nm}  x  Severity', merge(cl, lastSV, 'Sev'), 'Sev')
report('SWP k=3  x  End-season Firmness', merge(swp, lastFirm, 'Firm'), 'Firm')
report('SC  k=3  x  End-season Firmness', merge(sc,  lastFirm, 'Firm'), 'Firm')
