# -*- coding: utf-8 -*-
"""
Build Shanghai daily panel (grid × date) and run Fixed Effects regression
Data sources:
  - MODIS LST daily (GEE export CSV)
  - CHAP O3 hourly 1km (HDF5 .nc files, afternoon 13-16h mean)
  - ERA5 meteorology (BLH, SSR, RH from NetCDF)
  - Static: NDVI, VPI from cross-section dataset
"""
import pandas as pd
import numpy as np
import h5py
import os
import glob
from scipy import stats as scipy_stats
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ===========================================================
# 1. Load MODIS LST daily panel
# ===========================================================
print('='*70)
print('Step 1: Load MODIS LST daily')
print('='*70)

lst_daily = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\LST_Landsat\Shanghai_MODIS_LST_daily_2019JJA.csv')
lst_daily.rename(columns={'mean': 'LST'}, inplace=True)
lst_daily['date'] = pd.to_datetime(lst_daily['date'])

# Round lon/lat to create grid_id
lst_daily['lon_r'] = np.round(lst_daily['lon'], 4)
lst_daily['lat_r'] = np.round(lst_daily['lat'], 4)

print('  Rows: {:,}, Grids: {}, Dates: {}'.format(
    len(lst_daily), lst_daily.groupby(['lon_r','lat_r']).ngroups, lst_daily['date'].nunique()))

# ===========================================================
# 2. Extract O3 for Shanghai grids (afternoon 13-16h mean)
# ===========================================================
print('\n' + '='*70)
print('Step 2: Extract CHAP O3 (afternoon mean)')
print('='*70)

o3_base = r'E:\南宁市街区尺度绿色悖论\data\O3_ChinaHighO3'
# Shanghai approx bounds
SH_LON_MIN, SH_LON_MAX = 121.3, 121.6
SH_LAT_MIN, SH_LAT_MAX = 31.05, 31.45

# Get unique grid locations from LST
grids = lst_daily.groupby(['lon_r','lat_r']).first().reset_index()[['lon_r','lat_r']]
grid_lons = grids['lon_r'].values
grid_lats = grids['lat_r'].values
print('  Grid cells to extract: {}'.format(len(grids)))

# Get all dates in LST
lst_dates = sorted(lst_daily['date'].unique())
print('  LST dates: {} ({} to {})'.format(len(lst_dates),
    pd.Timestamp(lst_dates[0]).strftime('%Y-%m-%d'),
    pd.Timestamp(lst_dates[-1]).strftime('%Y-%m-%d')))

# Find all O3 folders covering JJA
o3_folders = sorted(glob.glob(os.path.join(o3_base, 'CHAP_O3_H1K_2019_D*')))
print('  O3 weekly folders: {}'.format(len(o3_folders)))

# Function to read O3 for a specific date+hour, extract Shanghai subset
def read_o3_hour(folder_path, date_str, hour):
    """Read one O3 file and extract values at grid locations"""
    fname = 'CHAP_O3_H1K_{}_{:02d}00.nc'.format(date_str.replace('-',''), hour)
    # Find the subfolder
    subfolders = [d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))]
    for sf in subfolders:
        fpath = os.path.join(folder_path, sf, fname)
        if os.path.exists(fpath):
            try:
                h = h5py.File(fpath, 'r')
                lat = h['lat'][:]
                lon = h['lon'][:]
                o3_raw = h['O3'][:]
                h.close()
                
                # Mask fill value (65535) then apply scale
                o3 = o3_raw.astype(np.float32)
                o3[o3_raw == 65535] = np.nan
                o3 = o3 * 0.1  # units: ug/m3
                
                # Find Shanghai subset indices
                lat_idx = np.where((lat >= SH_LAT_MIN) & (lat <= SH_LAT_MAX))[0]
                lon_idx = np.where((lon >= SH_LON_MIN) & (lon <= SH_LON_MAX))[0]
                
                lat_sub = lat[lat_idx]
                lon_sub = lon[lon_idx]
                o3_sub = o3[lat_idx][:, lon_idx]
                
                # For each grid cell, find nearest pixel
                values = []
                for gl, gt in zip(grid_lons, grid_lats):
                    li = np.argmin(np.abs(lon_sub - gl))
                    la = np.argmin(np.abs(lat_sub - gt))
                    val = o3_sub[la, li]
                    values.append(val if not np.isnan(val) else np.nan)
                return np.array(values)
            except Exception as e:
                return None
    return None

# Extract O3 for each LST date (afternoon mean: 13, 14, 15, 16h)
afternoon_hours = [13, 14, 15, 16]
o3_records = []

for dt in lst_dates:
    date_str = pd.Timestamp(dt).strftime('%Y-%m-%d')
    date_short = pd.Timestamp(dt).strftime('%Y%m%d')
    
    # Find which folder contains this date
    target_folder = None
    for folder in o3_folders:
        folder_name = os.path.basename(folder)
        # Parse date range from folder name: CHAP_O3_H1K_2019_DMMDD-MMDD
        parts = folder_name.split('_D')[1]  # e.g., '0625-0701'
        start_md = parts.split('-')[0]  # '0625'
        end_md = parts.split('-')[1]    # '0701'
        start_date = pd.Timestamp('2019-{}-{}'.format(start_md[:2], start_md[2:]))
        end_date = pd.Timestamp('2019-{}-{}'.format(end_md[:2], end_md[2:]))
        if start_date <= pd.Timestamp(dt) <= end_date:
            target_folder = folder
            break
    
    if target_folder is None:
        continue
    
    # Read afternoon hours and average
    hour_vals = []
    for hr in afternoon_hours:
        vals = read_o3_hour(target_folder, date_str, hr)
        if vals is not None:
            hour_vals.append(vals)
    
    if hour_vals:
        o3_mean = np.nanmean(hour_vals, axis=0)
        for i, (gl, gt) in enumerate(zip(grid_lons, grid_lats)):
            o3_records.append({
                'lon_r': gl, 'lat_r': gt, 'date': pd.Timestamp(dt),
                'O3': o3_mean[i]
            })

o3_df = pd.DataFrame(o3_records)
print('  O3 records: {:,}'.format(len(o3_df)))
print('  O3 dates: {}'.format(o3_df['date'].nunique() if len(o3_df) > 0 else 0))

# ===========================================================
# 3. Merge LST + O3 into panel
# ===========================================================
print('\n' + '='*70)
print('Step 3: Build panel')
print('='*70)

panel = lst_daily.merge(o3_df, on=['lon_r', 'lat_r', 'date'], how='inner')
print('  Panel after merge: {:,} rows'.format(len(panel)))
print('  Grids: {}, Dates: {}'.format(
    panel.groupby(['lon_r','lat_r']).ngroups, panel['date'].nunique()))

# Assign grid_id
grid_ids = panel.groupby(['lon_r','lat_r']).ngroup()
panel['grid_id'] = grid_ids

# ===========================================================
# 4. Merge static features (NDVI, VPI)
# ===========================================================
print('\n  Merging static features...')
static = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_grid_cross_section_clean.csv')

# Match by nearest lon/lat
from scipy.spatial import cKDTree
static_coords = static[['lon', 'lat']].values if 'lon' in static.columns else None

if static_coords is None:
    # Load grid shapefile centroid
    import geopandas as gpd
    grid_shp = gpd.read_file(r'E:\南宁市街区尺度绿色悖论\data\grid\shanghai_grid_1km.shp')
    grid_shp['lon'] = grid_shp.geometry.centroid.x
    grid_shp['lat'] = grid_shp.geometry.centroid.y
    static = static.merge(grid_shp[['grid_id','lon','lat']], left_on='grid_id', right_on='grid_id', how='left')
    static_coords = static[['lon', 'lat']].values

tree = cKDTree(static_coords)
panel_coords = panel.groupby('grid_id')[['lon_r','lat_r']].first().values
_, idx = tree.query(panel_coords)

# Map static grid_id to panel grid_id
grid_map = panel.groupby('grid_id')[['lon_r','lat_r']].first().reset_index()
grid_map['static_idx'] = idx
grid_map['NDVI'] = static.iloc[idx]['NDVI_Mean'].values
grid_map['VPI'] = static.iloc[idx]['VPI'].values

panel = panel.merge(grid_map[['grid_id','NDVI','VPI']], on='grid_id', how='left')

# ===========================================================
# 5. Compute anomalies
# ===========================================================
print('\n  Computing anomalies...')
# LST anomaly = LST_it - city_mean_LST_t (spatial anomaly per day)
city_mean_lst = panel.groupby('date')['LST'].transform('mean')
panel['Heat_Anomaly'] = panel['LST'] - city_mean_lst

# O3 anomaly = O3_it - city_mean_O3_t
city_mean_o3 = panel.groupby('date')['O3'].transform('mean')
panel['O3_Anomaly'] = panel['O3'] - city_mean_o3

# CEI = LST_pctl * O3_pctl (per day, spatial rank)
panel['LST_pctl'] = panel.groupby('date')['LST'].rank(pct=True)
panel['O3_pctl'] = panel.groupby('date')['O3'].rank(pct=True)
panel['CEI'] = panel['LST_pctl'] * panel['O3_pctl']

print('  Heat_Anomaly: mean={:.3f}, std={:.3f}'.format(
    panel['Heat_Anomaly'].mean(), panel['Heat_Anomaly'].std()))
print('  O3_Anomaly: mean={:.3f}, std={:.3f}'.format(
    panel['O3_Anomaly'].mean(), panel['O3_Anomaly'].std()))
print('  CEI: mean={:.3f}, std={:.3f}'.format(
    panel['CEI'].mean(), panel['CEI'].std()))

# ===========================================================
# 6. Save panel
# ===========================================================
panel_out = r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_daily_panel.csv'
panel.to_csv(panel_out, index=False)
print('\n  Panel saved: {}'.format(panel_out))
print('  Final shape: {:,} rows × {} cols'.format(len(panel), len(panel.columns)))

# ===========================================================
# 7. Fixed Effects Regression
# ===========================================================
print('\n' + '='*70)
print('Step 4: Fixed Effects Regression (Time FE, clustered SE)')
print('Y_it = b1*NDVI + b2*VPI + b3*NDVI×VPI + γ_date + ε_it')
print('='*70)

panel = panel.dropna(subset=['NDVI', 'VPI', 'Heat_Anomaly', 'O3_Anomaly', 'CEI'])
print('  After dropna: {:,} rows, {} grids, {} dates'.format(
    len(panel), panel['grid_id'].nunique(), panel['date'].nunique()))

# Standardize
sc = StandardScaler()
panel[['ndvi_z','vpi_z']] = sc.fit_transform(panel[['NDVI','VPI']])
panel['ndvi_x_vpi'] = panel['ndvi_z'] * panel['vpi_z']

# Date FE demeaning
dm_vars = ['ndvi_z', 'vpi_z', 'ndvi_x_vpi', 'Heat_Anomaly', 'O3_Anomaly', 'CEI']
tm = panel.groupby('date')[dm_vars].transform('mean')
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

targets = {
    'Heat_Anomaly': 'Heat_Anomaly_dm',
    'O3_Anomaly': 'O3_Anomaly_dm',
    'CEI': 'CEI_dm',
}
x_cols = ['ndvi_z_dm', 'vpi_z_dm', 'ndvi_x_vpi_dm']
var_labels = ['NDVI', 'VPI', 'NDVI x VPI']
cluster_ids = panel['grid_id'].values

for tname, tcol in targets.items():
    y = panel[tcol].values
    X = panel[x_cols].values
    b, se, t, p, r2, n, G = ols_clustered(X, y, cluster_ids)
    
    print('\n--- {} ---'.format(tname))
    print('  N={:,}, Grids={}, Dates={}, R2(within)={:.4f}'.format(
        n, G, panel['date'].nunique(), r2))
    print('  {:15s} {:>10s} {:>12s} {:>10s} {:>6s}'.format('Variable','Coef','Cluster SE','p-value','Sig'))
    print('  ' + '-'*58)
    for i, vn in enumerate(var_labels):
        sig = '***' if p[i]<0.001 else ('**' if p[i]<0.01 else ('*' if p[i]<0.05 else ''))
        print('  {:15s} {:10.4f} {:12.4f} {:10.4f} {:>6s}'.format(vn, b[i], se[i], p[i], sig))

print('\nDone.')
