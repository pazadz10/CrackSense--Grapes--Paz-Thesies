"""Compute effect sizes (eta^2, omega^2, epsilon^2, Cohen's d) for cluster x cracking tests."""
import pandas as pd, numpy as np, re, os
from numpy.linalg import norm
from scipy.stats import f_oneway, kruskal
from itertools import combinations
import skfuzzy as fuzz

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
    c = str(t).strip().lower().replace(' ','')
    c = re.sub(r'[_-](e|w)$','',c); return c.capitalize()

WEEK_MAP = {'2023-05-10':2,'2023-05-24':3,'2023-05-31':4,'2023-06-11':5,'2023-06-19':6,'2023-07-05':7,'2023-07-16':8,'2023-07-26':9,'2023-08-06':10,'2023-08-17':11,'2023-08-27':12,'2023-09-07':13,'2023-09-26':14,'2024-05-02':1,'2024-05-15':2,'2024-05-26':3,'2024-06-06':4,'2024-06-17':5,'2024-06-25':6,'2024-07-08':7,'2024-07-18':8,'2024-07-28':9,'2024-08-08':10,'2024-08-20':11,'2024-08-26':12,'2024-09-05':13,'2024-09-15':14,'2024-09-30':15,'2025-04-28':1,'2025-05-08':2,'2025-05-19':3,'2025-05-29':4,'2025-06-22':6,'2025-07-02':7,'2025-07-14':8,'2025-07-23':9,'2025-08-05':10,'2025-08-17':11,'2025-08-26':12,'2025-09-07':13,'2025-09-16':14,'2025-09-29':15}

m = pd.read_excel(DB, sheet_name=" Field Monthly measurements")
m.columns = m.columns.str.strip()
m['TreeID_clean'] = m['TreeID'].apply(clean)
m['Flight date']  = m['Flight date'].apply(parse)

def wkly(col):
    d = m.copy()
    d['TreeID_season'] = d['TreeID_clean'].astype(str)+'_'+d['Study year'].astype(int).astype(str)
    d['Week'] = d['Flight date'].dt.strftime('%Y-%m-%d').map(WEEK_MAP).astype('Int64')
    w = d.groupby(['TreeID_season','Week'], as_index=False)[col].mean()
    mat = w.pivot(index='TreeID_season', columns='Week', values=col).reindex(columns=list(range(1,16)))
    return mat.sort_index()

def cluster(mat, k, cols=None):
    if cols is not None: mat = mat[cols]
    mat = mat[~mat.index.astype(str).str.startswith('Green')]
    mat = mat.interpolate(method='linear', axis=1, limit=2, limit_direction='both').dropna()
    mc = mat.mean(axis=0)
    dist = mat.apply(lambda r: norm(r.values-mc.values), axis=1)
    Q1,Q3 = dist.quantile(.25), dist.quantile(.75); IQR=Q3-Q1
    mat = mat[dist<=Q3+IQR]
    _, u, *_ = fuzz.cluster.cmeans(mat.T.values, c=k, m=2, error=0.005, maxiter=1000, init=None, seed=42)
    out = mat.copy(); out['Cluster'] = np.argmax(u.T, axis=1)
    return out

swp = cluster(wkly('SWP'), 3)
sc  = cluster(wkly('Stotmatal CondUctance'), 3, cols=[5,6,7,8,9,10,11,12,13,14])
firm= cluster(wkly('Firmness (N)'), 3, cols=[11,12,13,14])

# Cracking -- last non-null per tree per year
def melt_crack(sh, year, name):
    d = pd.read_excel(YALL, sh); d.columns = d.columns.astype(str).str.strip()
    d = d.rename(columns={'TreeID':'TreeID_raw'})
    idv = [c for c in d.columns if c.lower() in ('treeid_raw','treatment')]
    vv  = [c for c in d.columns if c not in idv]
    L = d.melt(id_vars=idv, value_vars=vv, var_name='Date', value_name=name)
    L['Date'] = pd.to_datetime(L['Date'], dayfirst=True, errors='coerce')
    L['TreeID_norm'] = L['TreeID_raw'].astype(str).str.strip().str.lower().str.replace(r'[_\-](e|w)$','',regex=True)
    L['Study year'] = year
    return L

HC = pd.concat([melt_crack(s,y,'HC') for s,y in [('HC_2023',2023),('HC_2024',2024),('HC_2025',2025)]], ignore_index=True)
SV = pd.concat([melt_crack(s,y,'Sev') for s,y in [('Sev_2023',2023),('Sev_2024',2024),('Sev_2025',2025)]], ignore_index=True)
lastHC = (HC.dropna(subset=['HC']).sort_values(['TreeID_norm','Date'])
          .groupby(['TreeID_norm','Study year'], as_index=False).tail(1))
lastSV = (SV.dropna(subset=['Sev']).sort_values(['TreeID_norm','Date'])
          .groupby(['TreeID_norm','Study year'], as_index=False).tail(1))

def merge(cl, base, col):
    d = cl.reset_index()[['TreeID_season','Cluster']].copy()
    p = d['TreeID_season'].str.rsplit('_', n=1, expand=True)
    d['TreeID_norm'] = p[0].str.lower(); d['Study year'] = p[1].astype(int)
    out = pd.merge(base, d, on=['TreeID_norm','Study year'], how='inner').dropna(subset=[col])
    return out

def eff(groups, all_vals):
    """eta^2 and omega^2 from one-way ANOVA components."""
    k = len(groups); N = sum(len(g) for g in groups)
    grand = all_vals.mean()
    ss_between = sum(len(g)*(g.mean()-grand)**2 for g in groups)
    ss_within  = sum(((g-g.mean())**2).sum() for g in groups)
    ss_total   = ss_between + ss_within
    eta2 = ss_between / ss_total
    ms_within = ss_within / (N-k)
    omega2 = (ss_between - (k-1)*ms_within) / (ss_total + ms_within)
    return eta2, omega2

def cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na-1)*a.var(ddof=1)+(nb-1)*b.var(ddof=1)) / (na+nb-2))
    return (a.mean()-b.mean()) / sp if sp>0 else np.nan

def interp(x, kind):
    """Interpret magnitude per Cohen (d) / common conv (eta2, eps2)."""
    if kind=='d':
        ax = abs(x)
        return 'small' if ax<0.5 else 'medium' if ax<0.8 else 'large' if ax<1.2 else 'very large'
    if kind in ('eta2','eps2','omega2'):
        return 'small' if x<0.06 else 'medium' if x<0.14 else 'large'

def report(name, merged, col):
    v = merged[col].astype(float).values
    groups = [g[col].astype(float).values for _, g in merged.groupby('Cluster')]
    labels = sorted(merged['Cluster'].unique())
    F, pA = f_oneway(*groups); H, pK = kruskal(*groups)
    N = len(v); k = len(groups)
    eta2, omega2 = eff(groups, pd.Series(v))
    eps2 = (H - k + 1) / (N - k)   # Kruskal-Wallis epsilon-squared (Tomczak 2014)
    print(f'\n=== {name} ===')
    print(f'  n={N}  k={k}')
    print(f'  ANOVA     F={F:.3f}  p={pA:.4f}   eta^2={eta2:.3f} ({interp(eta2,"eta2")})   omega^2={omega2:.3f} ({interp(omega2,"omega2")})')
    print(f'  Kruskal   H={H:.3f}  p={pK:.4f}   epsilon^2={eps2:.3f} ({interp(eps2,"eps2")})')
    print('  Pairwise Cohen d:')
    gm = {c:g for c,g in zip(labels, groups)}
    for a,b in combinations(labels, 2):
        d = cohen_d(gm[a], gm[b])
        print(f'    cluster {a} vs {b}:  d = {d:+.2f}  ({interp(d,"d")})')

for cl, nm in [(swp,'SWP k=3'), (sc,'SC k=3'), (firm,'Firmness k=3')]:
    report(f'{nm}  x  Healthy %',      merge(cl, lastHC, 'HC'),  'HC')
    report(f'{nm}  x  Severity Index', merge(cl, lastSV, 'Sev'), 'Sev')
