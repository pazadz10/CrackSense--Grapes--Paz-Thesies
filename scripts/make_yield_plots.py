"""Boxplots of yield metrics (Total Weight, Berry Weight, Clusters per vine) per SWP/SC cluster."""
import pandas as pd, numpy as np, re, os
from numpy.linalg import norm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f_oneway, kruskal
import skfuzzy as fuzz

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB   = os.path.join(ROOT, "data", "WP3_DataBase_2025.xlsx")
OUT  = os.path.join(ROOT, "plots", "clustering")
os.makedirs(OUT, exist_ok=True)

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
    out = mat.copy(); out['Cluster'] = np.argmax(u.T, axis=1); return out

swp = cluster(wkly('SWP'), 3)
sc  = cluster(wkly('Stotmatal CondUctance'), 3, cols=[5,6,7,8,9,10,11,12,13,14])

raw = pd.read_excel(DB, sheet_name="Field Yearly Information", header=None)
raw.columns = raw.iloc[0].astype(str).str.strip().tolist()
raw = raw.iloc[3:].reset_index(drop=True).rename(columns={
    'Study year':'Study year','Total Weight':'TotalWeight',
    'Clusters per vine':'ClustersPerVine','Weight of berry (final), g':'BerryWeight'})
raw['Study year'] = pd.to_numeric(raw['Study year'], errors='coerce')
raw = raw.dropna(subset=['Study year','TreeID'])
raw['Study year'] = raw['Study year'].astype(int)
raw['TreeID_norm'] = raw['TreeID'].astype(str).str.strip().str.lower().str.replace(r'[_\-](e|w)$','',regex=True)
for c in ['TotalWeight','ClustersPerVine','BerryWeight']:
    raw[c] = pd.to_numeric(raw[c], errors='coerce')
yld = raw[['TreeID_norm','Study year','TotalWeight','ClustersPerVine','BerryWeight']]

def merge(cl, base, col):
    d = cl.reset_index()[['TreeID_season','Cluster']].copy()
    p = d['TreeID_season'].str.rsplit('_', n=1, expand=True)
    d['TreeID_norm'] = p[0].str.lower(); d['Study year'] = p[1].astype(int)
    return pd.merge(base, d, on=['TreeID_norm','Study year'], how='inner').dropna(subset=[col])

def box(mg, col, framework, ylabel, fname):
    v = mg[col].astype(float).values
    g = [mg[mg['Cluster']==c][col].astype(float).values for c in sorted(mg['Cluster'].unique())]
    F,pA = f_oneway(*g); H,pK = kruskal(*g)
    plt.figure(figsize=(8,5))
    sns.set(style='whitegrid')
    order = sorted(mg['Cluster'].unique())
    sns.boxplot(data=mg, x='Cluster', y=col, palette='Set2', order=order)
    sns.stripplot(data=mg, x='Cluster', y=col, order=order,
                  color='black', size=3, alpha=.5, jitter=.2)
    plt.title(f'{framework}  x  {ylabel}\nn={len(mg)}   ANOVA p={pA:.4f}   KW p={pK:.4f}')
    plt.xlabel(f'{framework} Cluster'); plt.ylabel(ylabel)
    plt.tight_layout()
    p = os.path.join(OUT, fname)
    plt.savefig(p, dpi=200, bbox_inches='tight'); plt.close()
    print('saved', fname, f' n={len(mg)}  p_ANOVA={pA:.4f}')

for cl, fw, tag in [(swp,'SWP (k=3)','SWP_k3'), (sc,'SC (k=3)','SC_k3')]:
    box(merge(cl, yld, 'TotalWeight'),    'TotalWeight',    fw, 'Total Weight (kg)',  f'yield_total_{tag}.png')
    box(merge(cl, yld, 'BerryWeight'),    'BerryWeight',    fw, 'Berry Weight (g)',   f'yield_berry_{tag}.png')
    box(merge(cl, yld, 'ClustersPerVine'),'ClustersPerVine',fw, 'Clusters per vine',  f'yield_clusters_{tag}.png')
