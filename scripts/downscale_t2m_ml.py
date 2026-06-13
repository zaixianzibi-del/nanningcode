# -*- coding: utf-8 -*-
"""
ML-based downscaling of ERA5-Land t2m (9km) to 1km hourly
Method: XGBoost trained on MODIS daily LST (1km) as proxy label
Reference: Zhang et al. 2024 (Sustainability); Sebbar et al. 2023 (Atmosphere)

Pipeline:
  1. Load ERA5-Land t2m (0.1deg, hourly) for Shanghai
  2. Bilinear interpolate ERA5 to 1km grid centroids
  3. Train XGBoost: y=MODIS_LST_1km, X=[ERA5_t2m_interp, NDVI, Impervious, Building, VPI, lon, lat]
  4. Predict 1km hourly t2m for all JJA 2019 afternoon hours (13-16 local)
  5. Output: shanghai_t2m_hourly_1km.csv (grid_id, date, hour, t2m_1km)
"""
import pandas as pd
import numpy as np
import h5py
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings('ignore')

BASE = r'E:\南宁市街区尺度绿色悖论'

# ===========================================================
# 1. Load ERA5-Land t2m
# ===========================================================
print('='*70)
print('Step 1: Load ERA5-Land hourly t2m')
print('='*70)

era5_dir = os.path.join(BASE, 'data', 'ERA5_meteorology')
era5_files = [
    os.path.join(era5_dir, 'ERA5Land_China_201906_1300-1600.nc'),
    os.path.join(era5_dir, 'ERA5Land_China_201907_1300-1600.nc'),
    os.path.join(era5_dir, 'ERA5Land_China_201908_1300-1600.nc'),
]

# ERA5-Land Shanghai file (0.1deg, 6x9 grid, 368 time steps)
era5_land = os.path.join(era5_dir, 'ERA5Land_Shanghai_2019JJA.nc')
if os.path.exists(era5_land):
    print('  Using ERA5-Land Shanghai (0.1deg)')
    existing_files = [era5_land]
else:
    raise FileNotFoundError('ERA5-Land file not found: ' + era5_land)

# Load ERA5 data
print(f'  Loading from: {os.path.basename(existing_files[0])}')
f = h5py.File(existing_files[0], 'r')
era5_lat = f['latitude'][:]
era5_lon = f['longitude'][:]
era5_t2m = f['t2m'][:]  # (time, lat, lon), Kelvin
era5_time = f['valid_time'][:]  # seconds since 1970-01-01

# Convert time
era5_datetimes = [datetime(1970,1,1) + timedelta(seconds=int(t)) for t in era5_time]
print(f'  Time steps: {len(era5_datetimes)}')
print(f'  Range: {era5_datetimes[0]} to {era5_datetimes[-1]} UTC')
print(f'  Grid: lat [{era5_lat.min():.2f}, {era5_lat.max():.2f}], lon [{era5_lon.min():.2f}, {era5_lon.max():.2f}]')
print(f'  t2m shape: {era5_t2m.shape}')

# Handle fill values / NaN
era5_t2m = np.where(np.isnan(era5_t2m), np.nan, era5_t2m)
# Some ERA5 files have expver dimension causing issues; take first valid
if era5_t2m.ndim == 4:
    era5_t2m = np.nanmean(era5_t2m, axis=1)  # average over expver

# Convert to Celsius
era5_t2m_c = era5_t2m - 273.15
# Fill remaining NaN with spatial mean per time step
for t in range(era5_t2m_c.shape[0]):
    mask = np.isnan(era5_t2m_c[t])
    if mask.any() and not mask.all():
        era5_t2m_c[t][mask] = np.nanmean(era5_t2m_c[t])
f.close()

# Shanghai bounding box
sh_lat_min, sh_lat_max = 31.10, 31.40
sh_lon_min, sh_lon_max = 121.30, 121.70

# Handle global longitude (0-360 vs -180-180)
if era5_lon.max() > 180:
    # Convert 0-360 to query
    sh_lon_query = [sh_lon_min + 360 if sh_lon_min < 0 else sh_lon_min,
                    sh_lon_max + 360 if sh_lon_max < 0 else sh_lon_max]
else:
    sh_lon_query = [sh_lon_min, sh_lon_max]

# Find indices for Shanghai subset
lat_idx = np.where((era5_lat >= sh_lat_min - 0.5) & (era5_lat <= sh_lat_max + 0.5))[0]
lon_idx = np.where((era5_lon >= sh_lon_query[0] - 0.5) & (era5_lon <= sh_lon_query[1] + 0.5))[0]

era5_lat_sub = era5_lat[lat_idx]
era5_lon_sub = era5_lon[lon_idx]
era5_t2m_sub = era5_t2m_c[:, lat_idx][:, :, lon_idx]

print(f'  Shanghai subset: lat {era5_lat_sub.shape}, lon {era5_lon_sub.shape}')
print(f'  t2m subset shape: {era5_t2m_sub.shape}')
print(f'  t2m range: [{np.nanmin(era5_t2m_sub):.1f}, {np.nanmax(era5_t2m_sub):.1f}] C')

# ===========================================================
# 2. Load 1km grid static features
# ===========================================================
print('\n' + '='*70)
print('Step 2: Load 1km static features')
print('='*70)

static = pd.read_csv(os.path.join(BASE, 'data', 'panel', 'shanghai_grid_cross_section_clean.csv'))
# NOTE: NDVI excluded to avoid endogeneity in downstream FE regression
predictors_static = ['Impervious_Frac', 'Building_Density', 
                     'Building_Height_Mean', 'Water_Frac', 'GCR_local_mean', 'lon', 'lat']
print(f'  Grids: {len(static)}')
print(f'  Static predictors: {predictors_static}')

# ===========================================================
# 3. Interpolate ERA5 to 1km grid centroids
# ===========================================================
print('\n' + '='*70)
print('Step 3: Interpolate ERA5 t2m to 1km grids')
print('='*70)

# ERA5 lat is typically descending, need to sort for interpolator
lat_sorted_idx = np.argsort(era5_lat_sub)
era5_lat_sorted = era5_lat_sub[lat_sorted_idx]
era5_t2m_sorted = era5_t2m_sub[:, lat_sorted_idx, :]

grid_lons = static['lon'].values
grid_lats = static['lat'].values

# Interpolate each time step
n_times = era5_t2m_sorted.shape[0]
t2m_interp = np.zeros((n_times, len(static)))

for t in range(n_times):
    interp_func = RegularGridInterpolator(
        (era5_lat_sorted, era5_lon_sub),
        era5_t2m_sorted[t],
        method='linear',
        bounds_error=False,
        fill_value=None
    )
    t2m_interp[t, :] = interp_func(np.column_stack([grid_lats, grid_lons]))

print(f'  Interpolated t2m: shape {t2m_interp.shape}')
print(f'  Range: [{np.nanmin(t2m_interp):.1f}, {np.nanmax(t2m_interp):.1f}] C')
print(f'  Spatial std per time step: {np.std(t2m_interp, axis=1).mean():.3f} C')

# ===========================================================
# 4. Load MODIS daily LST as training label
# ===========================================================
print('\n' + '='*70)
print('Step 4: Load MODIS daily LST (training labels)')
print('='*70)

modis = pd.read_csv(os.path.join(BASE, 'data', 'LST_Landsat', 'Shanghai_MODIS_LST_daily_2019JJA.csv'))
modis.rename(columns={'mean': 'LST_MODIS'}, inplace=True)

# Match MODIS grids to static grids
grid_coords = modis.groupby(['lon', 'lat']).size().reset_index()[['lon', 'lat']]
tree = cKDTree(static[['lon', 'lat']].values)
_, idx = tree.query(grid_coords[['lon', 'lat']].values)
grid_coords['grid_id'] = static.iloc[idx]['grid_id'].values
modis = modis.merge(grid_coords[['lon', 'lat', 'grid_id']], on=['lon', 'lat'])

# MODIS overpass time ~ 13:30 local = 05:30 UTC
# Match to nearest ERA5 time step
modis_dates = pd.to_datetime(modis['date'])
modis['datetime_utc'] = modis_dates + timedelta(hours=5.5)  # approximate UTC

print(f'  MODIS observations: {len(modis)}')
print(f'  Dates: {modis["date"].nunique()}, Grids: {modis["grid_id"].nunique()}')

# For each MODIS obs, find matching ERA5 time step
era5_times_epoch = np.array([(dt - datetime(1970,1,1)).total_seconds() for dt in era5_datetimes])
modis_times_epoch = np.array([(dt.to_pydatetime() - datetime(1970,1,1)).total_seconds() 
                              for dt in modis['datetime_utc']])

# Find nearest ERA5 time for each MODIS obs
time_diffs = np.abs(modis_times_epoch[:, None] - era5_times_epoch[None, :])
nearest_time_idx = np.argmin(time_diffs, axis=1)
time_match_hours = time_diffs[np.arange(len(nearest_time_idx)), nearest_time_idx] / 3600

print(f'  Time matching: max diff = {time_match_hours.max():.1f} hours')
# Filter: only keep matches within 1 hour
good_match = time_match_hours <= 1.0
print(f'  Good matches (<=1h): {good_match.sum()} / {len(modis)}')

# Build training dataset
modis['era5_time_idx'] = nearest_time_idx
modis['time_match_ok'] = good_match

# Get grid index in static df
grid_id_to_idx = {gid: i for i, gid in enumerate(static['grid_id'])}
modis['grid_idx'] = modis['grid_id'].map(grid_id_to_idx)

# Extract ERA5 t2m for each MODIS obs
modis['t2m_era5'] = [t2m_interp[t, g] if not np.isnan(t2m_interp[t, g]) else np.nan
                     for t, g in zip(modis['era5_time_idx'], modis['grid_idx'])]

# Merge static features
modis = modis.merge(static[['grid_id'] + predictors_static], on='grid_id', 
                    how='left', suffixes=('', '_s'))

# Clean
train_cols = ['t2m_era5'] + [c for c in predictors_static if c not in ['lon', 'lat']] + ['lon', 'lat']
modis_train = modis[modis['time_match_ok']].dropna(subset=['LST_MODIS', 't2m_era5'] + predictors_static)
# Handle duplicate lon/lat columns
if 'lon_s' in modis_train.columns:
    modis_train = modis_train.rename(columns={'lon_s': 'lon_feat', 'lat_s': 'lat_feat'})
    train_cols = ['t2m_era5'] + [c for c in predictors_static if c not in ['lon', 'lat']] + ['lon_feat', 'lat_feat']

print(f'\n  Training samples: {len(modis_train)}')
print(f'  Features: {train_cols}')

# ===========================================================
# 5. Train XGBoost
# ===========================================================
print('\n' + '='*70)
print('Step 5: Train XGBoost downscaling model')
print('='*70)

X_train = modis_train[train_cols].values
y_train = modis_train['LST_MODIS'].values

# Cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
r2_scores = []
rmse_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train[train_idx], y_train[train_idx],
              eval_set=[(X_train[val_idx], y_train[val_idx])],
              verbose=False)
    y_pred = model.predict(X_train[val_idx])
    r2_scores.append(r2_score(y_train[val_idx], y_pred))
    rmse_scores.append(np.sqrt(mean_squared_error(y_train[val_idx], y_pred)))

print(f'  5-Fold CV: R2 = {np.mean(r2_scores):.4f} +/- {np.std(r2_scores):.4f}')
print(f'             RMSE = {np.mean(rmse_scores):.3f} +/- {np.std(rmse_scores):.3f} C')

# Final model on all data
final_model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)
final_model.fit(X_train, y_train, verbose=False)

# Feature importance
importance = final_model.feature_importances_
print('\n  Feature importance:')
for feat, imp in sorted(zip(train_cols, importance), key=lambda x: -x[1]):
    print(f'    {feat:25s} {imp:.4f}')

# ===========================================================
# 6. Predict 1km hourly t2m for all time steps
# ===========================================================
print('\n' + '='*70)
print('Step 6: Predict 1km hourly t2m')
print('='*70)

# Build prediction features for all grid x time
static_feats = static[predictors_static].values  # (673, 8)
n_grids = len(static)

results = []
for t in range(n_times):
    dt = era5_datetimes[t]
    date_str = dt.strftime('%Y-%m-%d')
    hour_utc = dt.hour
    hour_local = hour_utc + 8  # Beijing time
    
    # Build features: [t2m_era5, static_feats]
    t2m_col = t2m_interp[t, :].reshape(-1, 1)
    X_pred = np.hstack([t2m_col, static_feats[:, :-2], static_feats[:, -2:]])  # match train_cols order
    
    # Predict
    t2m_pred = final_model.predict(X_pred)
    
    for i in range(n_grids):
        results.append({
            'grid_id': static.iloc[i]['grid_id'],
            'date': date_str,
            'hour': hour_local,
            't2m_era5': t2m_interp[t, i],
            't2m_1km': t2m_pred[i],
        })

df_out = pd.DataFrame(results)
print(f'  Output: {len(df_out):,} rows ({n_grids} grids x {n_times} time steps)')
print(f'  t2m_1km: mean={df_out["t2m_1km"].mean():.2f}, std={df_out["t2m_1km"].std():.2f}')
print(f'  Spatial std per time: {df_out.groupby(["date","hour"])["t2m_1km"].std().mean():.3f} C')
print(f'  vs ERA5 spatial std:  {df_out.groupby(["date","hour"])["t2m_era5"].std().mean():.3f} C')

# Save
out_path = os.path.join(BASE, 'data', 'panel', 'shanghai_t2m_hourly_1km.csv')
df_out.to_csv(out_path, index=False)
print(f'\n  Saved: {out_path}')

# ===========================================================
# 7. Summary
# ===========================================================
print('\n' + '='*70)
print('SUMMARY')
print('='*70)
print(f'  Method: XGBoost downscaling (ERA5 0.25deg -> 1km)')
print(f'  Training: MODIS 1km daily LST ({len(modis_train)} samples)')
print(f'  CV R2: {np.mean(r2_scores):.4f}, RMSE: {np.mean(rmse_scores):.3f} C')
print(f'  Output: {n_grids} grids x {n_times} hours = {len(df_out):,} records')
print(f'  Spatial variability enhancement: ERA5 std={df_out.groupby(["date","hour"])["t2m_era5"].std().mean():.3f} -> 1km std={df_out.groupby(["date","hour"])["t2m_1km"].std().mean():.3f} C')
print('\nDone.')
