# -*- coding: utf-8 -*-
"""
Compute hourly VPI by replacing static V_ref with ERA5-Land hourly wind speed.
VPI_it = V_t(interpolated to grid i) * (1 - GCR_i) / (1 + k * FAD_i)
Output: adds VPI_hourly column to shanghai_hourly_panel_full.csv
"""
import numpy as np
import pandas as pd
import h5py
from scipy.interpolate import RegularGridInterpolator
import warnings
warnings.filterwarnings('ignore')

BASE = r'E:\南宁市街区尺度绿色悖论'
k = 50  # empirical decay coefficient (Ng et al., 2012)

# ===== Step 1: Load ERA5-Land u10, v10 =====
print('='*70)
print('Step 1: Load ERA5-Land hourly wind (u10, v10)')
print('='*70)
era5_file = f'{BASE}/data/ERA5_meteorology/ERA5Land_Shanghai_2019JJA.nc'
f = h5py.File(era5_file, 'r')

u10 = f['u10'][:]
v10 = f['v10'][:]
lat = f['latitude'][:]
lon = f['longitude'][:]
time_raw = f['valid_time'][:]

# Handle NaN / expver
for arr_name in ['u10', 'v10']:
    arr = u10 if arr_name == 'u10' else v10
    arr = np.where(np.isnan(arr), np.nan, arr)
    if arr.ndim == 4:
        arr = np.nanmean(arr, axis=1)
    for t in range(arr.shape[0]):
        mask = np.isnan(arr[t])
        if mask.any() and not mask.all():
            arr[t][mask] = np.nanmean(arr[t])
    if arr_name == 'u10':
        u10 = arr
    else:
        v10 = arr

# Wind speed
ws = np.sqrt(u10**2 + v10**2)
print('  Wind speed shape: {}'.format(ws.shape))
print('  Range: [{:.2f}, {:.2f}] m/s'.format(np.nanmin(ws), np.nanmax(ws)))
print('  Mean: {:.2f} m/s (cf. static V_ref=3.99)'.format(np.nanmean(ws)))

# Time conversion
from datetime import datetime, timedelta
# valid_time is in seconds since 1970-01-01
times = [datetime(1970, 1, 1) + timedelta(seconds=int(v)) for v in time_raw]
print('  Time: {} to {}'.format(times[0], times[-1]))

f.close()

# ===== Step 2: Interpolate wind speed to 1km grids =====
print('\n' + '='*70)
print('Step 2: Interpolate wind speed to 1km grids')
print('='*70)
static = pd.read_csv(f'{BASE}/data/panel/shanghai_grid_cross_section_clean.csv')
grid_lon = static['lon'].values
grid_lat = static['lat'].values

lat_sorted = np.sort(lat)
lon_sorted = np.sort(lon)
n_times = ws.shape[0]

ws_grid = np.zeros((n_times, len(grid_lon)))
for t in range(n_times):
    ws_t = ws[t]
    if lat[0] > lat[-1]:
        ws_t = ws_t[::-1, :]
    interp = RegularGridInterpolator((lat_sorted, lon_sorted), ws_t,
                                      method='linear', bounds_error=False,
                                      fill_value=None)
    pts = np.column_stack([grid_lat, grid_lon])
    ws_grid[t] = interp(pts)

print('  Interpolated wind: shape {}'.format(ws_grid.shape))
print('  Range: [{:.2f}, {:.2f}] m/s'.format(np.nanmin(ws_grid), np.nanmax(ws_grid)))

# ===== Step 3: Compute VPI_hourly =====
print('\n' + '='*70)
print('Step 3: Compute VPI_hourly = V_t * (1-GCR) / (1+k*FAD)')
print('='*70)
gcr = static['GCR_local_mean'].values
fad = static['FAD_local_mean'].values
morph_factor = (1 - gcr) / (1 + k * fad)  # static per grid
print('  Morphology factor: mean={:.4f}, range=[{:.4f}, {:.4f}]'.format(
    morph_factor.mean(), morph_factor.min(), morph_factor.max()))

# VPI_it = ws_grid[t,i] * morph_factor[i]
vpi_hourly = ws_grid * morph_factor[np.newaxis, :]
print('  VPI_hourly: shape {}'.format(vpi_hourly.shape))
print('  Range: [{:.3f}, {:.3f}]'.format(np.nanmin(vpi_hourly), np.nanmax(vpi_hourly)))
print('  Mean: {:.3f} (cf. static VPI mean={:.3f})'.format(
    np.nanmean(vpi_hourly), static['VPI'].mean()))

# ===== Step 4: Merge into hourly panel =====
print('\n' + '='*70)
print('Step 4: Merge VPI_hourly into panel')
print('='*70)
panel = pd.read_csv(f'{BASE}/data/panel/shanghai_hourly_panel_full.csv')
# Drop old VPI_hourly if exists
if 'VPI_hourly' in panel.columns:
    panel = panel.drop(columns=['VPI_hourly'])

# Build time-grid lookup: convert UTC to Beijing time (UTC+8)
grid_ids = static['grid_id'].values
records = []
for t_idx in range(n_times):
    t_local = times[t_idx] + timedelta(hours=8)
    date_str = t_local.strftime('%Y-%m-%d')
    hour_local = t_local.hour
    for g_idx in range(len(grid_ids)):
        records.append({
            'grid_id': grid_ids[g_idx],
            'date': date_str,
            'hour': hour_local,
            'VPI_hourly': vpi_hourly[t_idx, g_idx]
        })

vpi_df = pd.DataFrame(records)
print('  VPI records: {:,}'.format(len(vpi_df)))

# Merge
before = len(panel)
panel = panel.merge(vpi_df, on=['grid_id', 'date', 'hour'], how='left')
matched = panel['VPI_hourly'].notna().sum()
print('  Matched: {:,} / {:,} ({:.1f}%)'.format(matched, before, matched/before*100))

# ===== Step 5: Save =====
out = f'{BASE}/data/panel/shanghai_hourly_panel_full.csv'
panel.to_csv(out, index=False)
print('\n  Saved: {}'.format(out))
print('  Columns: {}'.format(list(panel.columns)))

# ===== Summary =====
print('\n' + '='*70)
print('Summary')
print('='*70)
vpi_s = panel['VPI_hourly'].dropna()
vpi_old = panel['VPI'].dropna()
print('  VPI (static):  mean={:.3f}, std={:.3f}'.format(vpi_old.mean(), vpi_old.std()))
print('  VPI (hourly):  mean={:.3f}, std={:.3f}'.format(vpi_s.mean(), vpi_s.std()))
print('  Correlation:   r={:.3f}'.format(panel[['VPI','VPI_hourly']].dropna().corr().iloc[0,1]))
print('  Temporal std per grid: {:.3f}'.format(
    panel.groupby('grid_id')['VPI_hourly'].std().mean()))
print('\nDone.')
