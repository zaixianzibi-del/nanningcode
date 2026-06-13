# -*- coding: utf-8 -*-
"""
ML-based downscaling of ERA5-Land t2m for Nanning (no NDVI to avoid endogeneity)
Method: XGBoost trained on MODIS daily LST (1km) as proxy label
"""
import pandas as pd
import numpy as np
import rasterio
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
from scipy.spatial import cKDTree
import warnings
warnings.filterwarnings('ignore')

BASE = r'E:\南宁市街区尺度绿色悖论'

# ===========================================================
# 1. Load Nanning panel (ERA5 interpolated t2m) and static features
# ===========================================================
print('='*70)
print('Step 1: Load panel and static features')
print('='*70)

panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_full.csv')
static = pd.read_csv(f'{BASE}/data/panel/nanning_grid_static_vars.csv')
morph = pd.read_csv(f'{BASE}/data/panel/nanning_grid_morphology_vpi.csv')

# Load grid centroids
import geopandas as gpd
grid_shp = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')
grid_shp['lon'] = grid_shp.geometry.centroid.x
grid_shp['lat'] = grid_shp.geometry.centroid.y
grid_shp['grid_id'] = grid_shp.index

# Merge static features
feat = grid_shp[['grid_id', 'lon', 'lat']].merge(morph[['grid_id', 'bcr_cnbh', 'bh_mean', 'bvd', 'open_space', 'road_density', 'vpi']], on='grid_id', how='left')
feat = feat.merge(static[['grid_id', 'lst_median']], on='grid_id', how='left')

# NOTE: NDVI excluded to avoid endogeneity
predictors_static = ['bcr_cnbh', 'bh_mean', 'bvd', 'open_space', 'road_density', 'lon', 'lat']
print(f'  Grids: {len(feat)}')
print(f'  Static predictors (no NDVI): {predictors_static}')
print(f'  Panel: {len(panel):,} rows, {panel["grid_id"].nunique()} grids, {panel["date"].nunique()} dates')

# ===========================================================
# 2. Load MODIS daily LST as training label
# ===========================================================
print('\n' + '='*70)
print('Step 2: Load MODIS daily LST (training labels)')
print('='*70)

lst_path = f'{BASE}/data/LST_MODIS/南宁/MODIS_LST_daily_JJA2019_Nanning.tif'
with rasterio.open(lst_path) as src:
    n_bands = src.count
    lst_transform = src.transform
    lst_shape = src.shape
    band_names = src.descriptions

    # Build pixel coordinates
    rows_idx, cols_idx = np.meshgrid(np.arange(lst_shape[0]), np.arange(lst_shape[1]), indexing='ij')
    pix_lon = lst_transform[2] + cols_idx * lst_transform[0] + lst_transform[0] / 2
    pix_lat = lst_transform[5] + rows_idx * lst_transform[4] + lst_transform[4] / 2
    pix_lon_flat = pix_lon.flatten()
    pix_lat_flat = pix_lat.flatten()

    # Match LST pixels to grid centroids
    tree = cKDTree(feat[['lon', 'lat']].values)
    _, pix_grid_idx = tree.query(np.column_stack([pix_lon_flat, pix_lat_flat]))
    pix_grid_ids = feat.iloc[pix_grid_idx]['grid_id'].values

    # Parse dates from band names
    dates = []
    for bn in band_names:
        parts = bn.split('_')
        dates.append(f'{parts[0]}-{parts[1]}-{parts[2]}')

    # Build training records: for each band (date) x pixel with valid LST
    records = []
    for b in range(n_bands):
        d = src.read(b + 1).astype(float)
        d[d <= 0] = np.nan
        d_flat = d.flatten()
        valid = ~np.isnan(d_flat)
        if valid.sum() == 0:
            continue
        for idx in np.where(valid)[0]:
            records.append({
                'grid_id': pix_grid_ids[idx],
                'date': dates[b],
                'LST_MODIS': d_flat[idx],
            })

modis = pd.DataFrame(records)
# Average LST per grid per date (multiple pixels may map to same grid)
modis = modis.groupby(['grid_id', 'date']).agg(LST_MODIS=('LST_MODIS', 'mean')).reset_index()
print(f'  MODIS obs (grid x date): {len(modis):,}')
print(f'  Dates with data: {modis["date"].nunique()}, Grids: {modis["grid_id"].nunique()}')

# ===========================================================
# 3. Match ERA5 t2m to MODIS obs (hour=13 as closest to MODIS overpass)
# ===========================================================
print('\n' + '='*70)
print('Step 3: Match ERA5 t2m to MODIS observations')
print('='*70)

# MODIS overpass ~ 13:30 local, use hour=13 from panel
panel_13 = panel[panel['hour'] == 13][['grid_id', 'date', 't2m']].rename(columns={'t2m': 't2m_era5'})
modis = modis.merge(panel_13, on=['grid_id', 'date'], how='inner')
modis = modis.merge(feat[['grid_id'] + predictors_static], on='grid_id', how='left')
modis = modis.dropna(subset=['LST_MODIS', 't2m_era5'] + predictors_static)

print(f'  Training samples: {len(modis):,}')
print(f'  LST range: [{modis["LST_MODIS"].min():.1f}, {modis["LST_MODIS"].max():.1f}] C')

# ===========================================================
# 4. Train XGBoost
# ===========================================================
print('\n' + '='*70)
print('Step 4: Train XGBoost downscaling model')
print('='*70)

train_cols = ['t2m_era5'] + predictors_static
X_train = modis[train_cols].values
y_train = modis['LST_MODIS'].values

kf = KFold(n_splits=5, shuffle=True, random_state=42)
r2_scores = []
rmse_scores = []

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
    model = xgb.XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
    )
    model.fit(X_train[tr_idx], y_train[tr_idx],
              eval_set=[(X_train[val_idx], y_train[val_idx])], verbose=False)
    y_pred = model.predict(X_train[val_idx])
    r2_scores.append(r2_score(y_train[val_idx], y_pred))
    rmse_scores.append(np.sqrt(mean_squared_error(y_train[val_idx], y_pred)))

print(f'  5-Fold CV: R2 = {np.mean(r2_scores):.4f} +/- {np.std(r2_scores):.4f}')
print(f'             RMSE = {np.mean(rmse_scores):.3f} +/- {np.std(rmse_scores):.3f} C')

# Final model
final_model = xgb.XGBRegressor(
    n_estimators=300, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
)
final_model.fit(X_train, y_train, verbose=False)

importance = final_model.feature_importances_
print('\n  Feature importance:')
for f_name, imp in sorted(zip(train_cols, importance), key=lambda x: -x[1]):
    print(f'    {f_name:25s} {imp:.4f}')

# ===========================================================
# 5. Predict t2m_1km for all grid x time
# ===========================================================
print('\n' + '='*70)
print('Step 5: Predict 1km hourly t2m')
print('='*70)

# For each panel row, build feature vector and predict
panel_pred = panel.merge(feat[['grid_id'] + predictors_static], on='grid_id', how='left')
panel_pred = panel_pred.dropna(subset=['t2m'] + predictors_static)

X_all = panel_pred[['t2m'] + predictors_static].values
# Rename t2m column to match training
panel_pred['t2m_era5'] = panel_pred['t2m']
X_all = panel_pred[['t2m_era5'] + predictors_static].values

print(f'  Predicting for {len(panel_pred):,} rows...')
panel_pred['t2m_1km'] = final_model.predict(X_all)

print(f'  t2m_1km: mean={panel_pred["t2m_1km"].mean():.2f}, std={panel_pred["t2m_1km"].std():.2f}')
print(f'  Spatial std per time: {panel_pred.groupby(["date","hour"])["t2m_1km"].std().mean():.3f} C')
print(f'  vs ERA5 spatial std:  {panel_pred.groupby(["date","hour"])["t2m_era5"].std().mean():.3f} C')

# ===========================================================
# 6. Recompute anomalies and CEI
# ===========================================================
print('\n' + '='*70)
print('Step 6: Recompute Heat_Anomaly, O3_Anomaly, CEI')
print('='*70)

panel_pred['time_id'] = panel_pred['date'] + '_' + panel_pred['hour'].astype(str)

# Heat anomaly = t2m_1km - city mean per time slot
city_mean_t2m = panel_pred.groupby('time_id')['t2m_1km'].transform('mean')
panel_pred['heat_anom'] = panel_pred['t2m_1km'] - city_mean_t2m

# O3 anomaly = o3 - city mean per time slot
city_mean_o3 = panel_pred.groupby('time_id')['o3'].transform('mean')
panel_pred['o3_anom'] = panel_pred['o3'] - city_mean_o3

# Percentile ranks per time slot
panel_pred['t2m_pctl'] = panel_pred.groupby('time_id')['t2m_1km'].rank(pct=True)
panel_pred['o3_pctl'] = panel_pred.groupby('time_id')['o3'].rank(pct=True)
panel_pred['CEI'] = panel_pred['t2m_pctl'] * panel_pred['o3_pctl']

print(f'  heat_anom: mean={panel_pred["heat_anom"].mean():.4f}, std={panel_pred["heat_anom"].std():.3f}')
print(f'  o3_anom:   mean={panel_pred["o3_anom"].mean():.4f}, std={panel_pred["o3_anom"].std():.3f}')
print(f'  CEI:       mean={panel_pred["CEI"].mean():.3f}, std={panel_pred["CEI"].std():.3f}')

# Save
out_cols = ['grid_id', 'date', 'hour', 'time_id', 'o3', 't2m_era5', 't2m_1km',
            'ndvi', 'heat_anom', 'o3_anom', 't2m_pctl', 'o3_pctl', 'CEI']
out = panel_pred[out_cols]
out_path = f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv'
out.to_csv(out_path, index=False)
print(f'\n  Saved: {out_path}')
print(f'  Rows: {len(out):,}')

# ===========================================================
# 7. Summary
# ===========================================================
print('\n' + '='*70)
print('SUMMARY')
print('='*70)
print(f'  Method: XGBoost downscaling (ERA5 interp -> 1km), NDVI excluded')
print(f'  Training: MODIS 1km daily LST ({len(modis):,} samples)')
print(f'  CV R2: {np.mean(r2_scores):.4f}, RMSE: {np.mean(rmse_scores):.3f} C')
print(f'  Output: {out["grid_id"].nunique()} grids x {out["time_id"].nunique()} time slots')
print(f'  Spatial variability: ERA5 std={panel_pred.groupby(["date","hour"])["t2m_era5"].std().mean():.3f} -> 1km std={panel_pred.groupby(["date","hour"])["t2m_1km"].std().mean():.3f} C')
print('\nDone.')
