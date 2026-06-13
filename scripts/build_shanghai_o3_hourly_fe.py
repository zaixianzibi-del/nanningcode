# -*- coding: utf-8 -*-
"""
Shanghai O3 hourly panel + Fixed Effects regression
Grid (673) × Date (92) × Hour (13-16) = ~247K observations
"""
import pandas as pd
import numpy as np
import h5py
import os
import glob
import geopandas as gpd
from scipy import stats as scipy_stats
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ===========================================================
# 1. Load grid and static features
# ===========================================================
print('='*70)
print('Step 1: Load grids and static features')
print('='*70)

grid_shp = gpd.read_file(r'E:\南宁市街区尺度绿色悖论\data\grid\shanghai_grid_1km.shp')
grid_shp['lon'] = grid_shp.geometry.centroid.x
grid_shp['lat'] = grid_shp.geometry.centroid.y
grid_shp['grid_id'] = range(len(grid_shp))

static = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_grid_cross_section_clean.csv')
print('  Grids: {}'.format(len(grid_shp)))
print('  Static features: {} rows'.format(len(static)))

# Grid centroids
grid_lons = grid_shp['lon'].values
grid_lats = grid_shp['lat'].values
n_grids = len(grid_shp)

# ===========================================================
# 2. Extract O3 for all JJA afternoon hours
# ===========================================================
print('\n' + '='*70)
print('Step 2: Extract CHAP O3 hourly (13-16h, JJA 2019)')
print('='*70)

o3_base = r'E:\南宁市街区尺度绿色悖论\data\O3_ChinaHighO3'
SH_LON_MIN, SH_LON_MAX = 121.2, 121.7
SH_LAT_MIN, SH_LAT_MAX = 31.0, 31.5

# Precompute Shanghai grid indices from first file
lat_ref = None
lon_ref = None
lat_idx_ref = None
lon_idx_ref = None
nearest_li = None
nearest_la = None

def init_spatial_index(fpath):
    """Initialize spatial index from first O3 file"""
    global lat_ref, lon_ref, lat_idx_ref, lon_idx_ref, nearest_li, nearest_la
    h = h5py.File(fpath, 'r')
    lat_ref = h['lat'][:]
    lon_ref = h['lon'][:]
    h.close()
    
    lat_idx_ref = np.where((lat_ref >= SH_LAT_MIN) & (lat_ref <= SH_LAT_MAX))[0]
    lon_idx_ref = np.where((lon_ref >= SH_LON_MIN) & (lon_ref <= SH_LON_MAX))[0]
    
    lat_sub = lat_ref[lat_idx_ref]
    lon_sub = lon_ref[lon_idx_ref]
    
    nearest_li = np.array([np.argmin(np.abs(lon_sub - gl)) for gl in grid_lons])
    nearest_la = np.array([np.argmin(np.abs(lat_sub - gt)) for gt in grid_lats])
    print('  Spatial index initialized: {} lat x {} lon pixels'.format(len(lat_idx_ref), len(lon_idx_ref)))

def read_o3_fast(fpath):
    """Read O3 and extract grid values using precomputed index"""
    try:
        h = h5py.File(fpath, 'r')
        o3_raw = h['O3'][:]
        h.close()
        
        o3 = o3_raw.astype(np.float32)
        o3[o3_raw == 65535] = np.nan
        o3 = o3 * 0.1  # ug/m3
        
        o3_sub = o3[lat_idx_ref][:, lon_idx_ref]
        values = o3_sub[nearest_la, nearest_li]
        return values
    except:
        return None

# Scan all folders, extract JJA afternoon
folders = sorted(glob.glob(os.path.join(o3_base, 'CHAP_O3_H1K_2019_D*')))
records = []
initialized = False
count = 0

for folder in folders:
    subs = [d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))]
    for sf in subs:
        ncfiles = sorted(glob.glob(os.path.join(folder, sf, '*.nc')))
        for fpath in ncfiles:
            fname = os.path.basename(fpath)
            parts = fname.replace('.nc', '').split('_')
            datestr = parts[3]
            hourstr = parts[4]
            month = int(datestr[4:6])
            
            if not (6 <= month <= 8 and hourstr in ['1300', '1400', '1500', '1600']):
                continue
            
            if not initialized:
                init_spatial_index(fpath)
                initialized = True
            
            vals = read_o3_fast(fpath)
            if vals is not None:
                date = '{}-{}-{}'.format(datestr[:4], datestr[4:6], datestr[6:8])
                hour = int(hourstr[:2])
                for gi in range(n_grids):
                    records.append((gi, date, hour, vals[gi]))
                count += 1
                if count % 50 == 0:
                    print('  Processed {}/368 time slots...'.format(count))

print('  Total time slots: {}'.format(count))
panel = pd.DataFrame(records, columns=['grid_id', 'date', 'hour', 'O3'])
print('  Panel rows: {:,}'.format(len(panel)))

# ===========================================================
# 3. Merge static features
# ===========================================================
print('\n' + '='*70)
print('Step 3: Merge static features')
print('='*70)

panel = panel.merge(static[['grid_id', 'NDVI_Mean', 'VPI']], on='grid_id', how='left')
panel.rename(columns={'NDVI_Mean': 'NDVI'}, inplace=True)

# Compute O3 anomaly: spatial deviation per time slot
panel['time_id'] = panel['date'] + '_' + panel['hour'].astype(str)
city_mean_o3 = panel.groupby('time_id')['O3'].transform('mean')
panel['O3_Anomaly'] = panel['O3'] - city_mean_o3

panel = panel.dropna(subset=['NDVI', 'VPI', 'O3_Anomaly'])
print('  After dropna: {:,} rows, {} grids, {} time slots'.format(
    len(panel), panel['grid_id'].nunique(), panel['time_id'].nunique()))
print('  O3: mean={:.1f}, std={:.1f} ug/m3'.format(panel['O3'].mean(), panel['O3'].std()))
print('  O3_Anomaly: mean={:.3f}, std={:.3f}'.format(
    panel['O3_Anomaly'].mean(), panel['O3_Anomaly'].std()))

# Save panel
panel_out = r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_o3_hourly_panel.csv'
panel.to_csv(panel_out, index=False)
print('  Panel saved: {}'.format(panel_out))

# ===========================================================
# 4. Fixed Effects Regression
# ===========================================================
print('\n' + '='*70)
print('Step 4: FE Regression (time FE = date×hour, clustered by grid)')
print('='*70)

# Standardize
sc = StandardScaler()
panel[['ndvi_z', 'vpi_z']] = sc.fit_transform(panel[['NDVI', 'VPI']])
panel['ndvi_x_vpi'] = panel['ndvi_z'] * panel['vpi_z']

# Time FE demeaning
dm_vars = ['ndvi_z', 'vpi_z', 'ndvi_x_vpi', 'O3_Anomaly']
tm = panel.groupby('time_id')[dm_vars].transform('mean')
for c in dm_vars:
    panel[c + '_dm'] = panel[c] - tm[c]

# Clustered OLS
def ols_clustered(X, y, cluster_ids):
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    r2 = 1 - np.sum(resid**2) / np.sum((y - y.mean())**2)
    clusters = np.unique(cluster_ids)
    G = len(clusters)
    meat = np.zeros((k, k))
    for g in clusters:
        idx = cluster_ids == g
        Xg = X[idx]
        eg = resid[idx]
        sg = Xg.T @ eg
        meat += np.outer(sg, sg)
    correction = (G / (G - 1)) * ((n - 1) / (n - k))
    V = correction * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t_stat = beta / se
    p_vals = 2 * (1 - scipy_stats.t.cdf(np.abs(t_stat), df=G - 1))
    return beta, se, t_stat, p_vals, r2, n, G

# Model: O3_Anomaly_it = b1*NDVI + b2*VPI + b3*NDVI×VPI + gamma_t
y = panel['O3_Anomaly_dm'].values
X = panel[['ndvi_z_dm', 'vpi_z_dm', 'ndvi_x_vpi_dm']].values
cids = panel['grid_id'].values

b, se, t, p, r2, n, G = ols_clustered(X, y, cids)
n_time = panel['time_id'].nunique()

var_labels = ['NDVI', 'VPI', 'NDVI x VPI']
print('\n--- O3_Anomaly (hourly panel) ---')
print('  N={:,}, Grids={}, Time slots={}, R2(within)={:.4f}'.format(n, G, n_time, r2))
print('  {:15s} {:>10s} {:>12s} {:>10s} {:>6s}'.format('Variable', 'Coef', 'Cluster SE', 'p-value', 'Sig'))
print('  ' + '-'*58)
for i, vn in enumerate(var_labels):
    sig = '***' if p[i] < 0.001 else ('**' if p[i] < 0.01 else ('*' if p[i] < 0.05 else ''))
    print('  {:15s} {:10.4f} {:12.4f} {:10.4f} {:>6s}'.format(vn, b[i], se[i], p[i], sig))

# Also run by VPI tercile
print('\n--- Heterogeneity: NDVI -> O3 by VPI tercile ---')
vpi_q = panel.groupby('grid_id')['vpi_z'].first()
vpi_t = vpi_q.quantile([0.33, 0.67]).values
panel['vpi_grp'] = pd.cut(panel['vpi_z'],
                          bins=[-np.inf, vpi_t[0], vpi_t[1], np.inf],
                          labels=['Low VPI', 'Mid VPI', 'High VPI'])

for grp in ['Low VPI', 'Mid VPI', 'High VPI']:
    sub = panel[panel['vpi_grp'] == grp]
    y_sub = sub['O3_Anomaly_dm'].values
    X_sub = sub[['ndvi_z_dm']].values
    cid_sub = sub['grid_id'].values
    b_s, se_s, _, p_s, r2_s, n_s, G_s = ols_clustered(X_sub, y_sub, cid_sub)
    sig = '***' if p_s[0] < 0.001 else ('**' if p_s[0] < 0.01 else ('*' if p_s[0] < 0.05 else ''))
    print('  {:10s} (N={:>7,}, G={:>4}): NDVI b={:7.3f}{:3s} (SE={:.3f})'.format(
        grp, n_s, G_s, b_s[0], sig, se_s[0]))

print('\nDone.')
