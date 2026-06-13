# -*- coding: utf-8 -*-
"""
Compute VPI at 10m resolution using moving window (200m neighborhood),
then aggregate to 1km grid.
VPI_i = V_ref * (1 - GCR_local) / (1 + k * FAD_local)
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from scipy.ndimage import uniform_filter
import warnings
warnings.filterwarnings('ignore')

# ===========================================================
# 1. Read CNBH 10m for Shanghai
# ===========================================================
print('Reading CNBH 10m...')
bnd = gpd.read_file(r'E:\南宁市街区尺度绿色悖论\data\boundary\上海外环以内_polygon.shp')
bnd_utm = bnd.to_crs('EPSG:32651')

with rasterio.open(r'E:\南宁市街区尺度绿色悖论\data\building_height\CNBH10m_X121Y31.tif') as src:
    out_image, out_transform = rio_mask(src, bnd_utm.geometry, crop=True, nodata=0)
    bh = out_image[0].astype(np.float32)
    profile = src.profile.copy()
    profile.update(transform=out_transform, height=bh.shape[0], width=bh.shape[1],
                   count=1, dtype='float32', nodata=-9999)

print('  Shape: {} x {} = {} pixels'.format(bh.shape[0], bh.shape[1], bh.size))
n_building = int(np.sum(bh > 0))
print('  Building pixels: {}'.format(n_building))
print('  Height range (>0): [{:.1f}, {:.1f}]'.format(bh[bh > 0].min(), bh[bh > 0].max()))

# ===========================================================
# 2. Compute local morphology with 200m moving window
# ===========================================================
print('\nComputing local morphology (200m window)...')
W = 21  # 21 pixels = 210m neighborhood
N_win = W * W  # 441 pixels per window

# Clean NaN in building heights (replace with 0)
bh_clean = np.nan_to_num(bh, nan=0.0).astype(np.float64)
print('  NaN pixels replaced: {}'.format(int(np.isnan(bh).sum())))

# Building binary mask
bmask = (bh_clean > 0).astype(np.float64)

# uniform_filter returns the MEAN over the window
# mean(bmask) = fraction of buildings = GCR
# mean(bh) = sum(heights) / N_win
gcr_mean = uniform_filter(bmask, size=W, mode='constant', cval=0)
bh_mean = uniform_filter(bh_clean, size=W, mode='constant', cval=0)

# Local mean building height = mean(bh) / mean(bmask) = sum(bh)/sum(bmask)
# This gives the average height of BUILDING pixels only
h_local = np.where(gcr_mean > 0.001, bh_mean / gcr_mean, 0.0)

# FAD podium layer: GCR * min(H, 15) / L_window
L_win = W * 10.0  # 210m
fad_local = gcr_mean * np.minimum(h_local, 15.0) / L_win

# Debug
print('  bmask sum: {}'.format(int(bmask.sum())))
print('  gcr_mean: mean={:.3f}, range=[{:.4f}, {:.4f}]'.format(
    gcr_mean.mean(), gcr_mean.min(), gcr_mean.max()))
print('  bh_mean: mean={:.3f}, max={:.3f}'.format(bh_mean.mean(), bh_mean.max()))
print('  h_local (>0): mean={:.1f}, range=[{:.1f}, {:.1f}]'.format(
    h_local[h_local > 0].mean(), h_local[h_local > 0].min(), h_local[h_local > 0].max()))
print('  fad_local (>0): mean={:.4f}, range=[{:.4f}, {:.4f}]'.format(
    fad_local[fad_local > 0].mean(), fad_local[fad_local > 0].min(), fad_local[fad_local > 0].max()))

# ===========================================================
# 3. Compute VPI at 10m
# ===========================================================
print('\nComputing VPI at 10m...')
V_ref = 3.99   # ERA5 afternoon mean wind speed (m/s)
k = 50         # empirical decay coefficient (Ng et al., 2012)

VPI_10m = V_ref * (1 - gcr_mean) / (1 + k * fad_local)
# Mask outside boundary (where rio_mask set to 0 AND no building nearby)
# Use a generous mask: anywhere gcr_mean is extremely low at edges
from rasterio.features import geometry_mask
valid_mask = ~geometry_mask(bnd_utm.geometry, transform=out_transform,
                           out_shape=bh.shape, all_touched=True)
VPI_10m[~valid_mask] = np.nan

print('  VPI_10m: mean={:.3f}, std={:.3f}, range=[{:.3f}, {:.3f}]'.format(
    np.nanmean(VPI_10m), np.nanstd(VPI_10m), np.nanmin(VPI_10m), np.nanmax(VPI_10m)))

# ===========================================================
# 4. Save VPI 10m raster
# ===========================================================
out_tif = r'E:\南宁市街区尺度绿色悖论\data\building_height\VPI_10m_shanghai.tif'
profile.update(nodata=-9999)
with rasterio.open(out_tif, 'w', **profile) as dst:
    dst.write(VPI_10m[np.newaxis, :, :])
print('\nSaved VPI 10m raster: {}'.format(out_tif))

# ===========================================================
# 5. Aggregate to 1km grid
# ===========================================================
print('\nAggregating to 1km grid...')
grid = gpd.read_file(r'E:\南宁市街区尺度绿色悖论\data\grid\shanghai_grid_1km_utm.shp')

from rasterio.features import geometry_mask
from shapely.geometry import box

# Create coordinate arrays
rows, cols = np.meshgrid(np.arange(bh.shape[0]), np.arange(bh.shape[1]), indexing='ij')
xs = out_transform[2] + cols * out_transform[0] + out_transform[0] / 2
ys = out_transform[5] + rows * out_transform[4] + out_transform[4] / 2

results = []
for idx, row in grid.iterrows():
    geom = row.geometry
    minx, miny, maxx, maxy = geom.bounds
    
    # Find pixels within this grid cell
    mask = (xs >= minx) & (xs < maxx) & (ys >= miny) & (ys < maxy)
    
    if mask.sum() == 0:
        continue
    
    vpi_vals = VPI_10m[mask]
    gcr_vals = gcr_mean[mask]
    fad_vals = fad_local[mask]
    h_vals = h_local[mask]
    
    # Filter out NaN (outside boundary pixels)
    vpi_valid = vpi_vals[~np.isnan(vpi_vals)]
    if len(vpi_valid) == 0:
        continue
    
    results.append({
        'grid_id': row['grid_id'],
        'VPI_mean': np.nanmean(vpi_vals),
        'VPI_std': np.nanstd(vpi_vals),
        'VPI_median': np.nanmedian(vpi_vals),
        'VPI_p25': np.nanpercentile(vpi_vals, 25),
        'VPI_p75': np.nanpercentile(vpi_vals, 75),
        'GCR_local_mean': np.nanmean(gcr_vals),
        'FAD_local_mean': np.nanmean(fad_vals),
        'H_local_mean': np.nanmean(h_vals[h_vals > 0]) if (h_vals > 0).any() else 0,
    })

vpi_df = pd.DataFrame(results)
print('  Aggregated {} grid cells'.format(len(vpi_df)))
print('  VPI_mean: mean={:.3f}, std={:.3f}, range=[{:.3f}, {:.3f}]'.format(
    vpi_df['VPI_mean'].mean(), vpi_df['VPI_mean'].std(),
    vpi_df['VPI_mean'].min(), vpi_df['VPI_mean'].max()))

# ===========================================================
# 6. Update clean CSV
# ===========================================================
df = pd.read_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_grid_cross_section_clean.csv')

# Remove old VPI-related columns
drop_cols = [c for c in df.columns if c in ['VPI', 'SVF_proxy', 'FAD_podium', 'FAD_canopy',
                                             'Wind_Speed_Ref', 'Wind_Dir_Ref',
                                             'VPI_std', 'VPI_median', 'VPI_p25', 'VPI_p75',
                                             'GCR_local_mean', 'FAD_local_mean', 'H_local_mean']]
df = df.drop(columns=drop_cols, errors='ignore')

# Merge new VPI
df = df.merge(vpi_df, on='grid_id', how='left')

# Rename VPI_mean to VPI for model use
df = df.rename(columns={'VPI_mean': 'VPI'})

print('\n=== Updated Dataset ===')
print('Shape:', df.shape)
vpi_cols = [c for c in ['VPI', 'VPI_std', 'VPI_median', 'GCR_local_mean', 'FAD_local_mean'] if c in df.columns]
print(df[vpi_cols].describe().round(4).to_string())

# Correlations
print('\n=== VPI Correlations ===')
for col in ['NDVI_Mean', 'Heat_Anomaly', 'O3_Anomaly', 'CEI', 'Building_Height_Mean', 'Building_Density']:
    if col in df.columns:
        r = df[['VPI', col]].dropna().corr().iloc[0, 1]
        print('  VPI vs {:25s}: r={:.3f}'.format(col, r))

df.to_csv(r'E:\南宁市街区尺度绿色悖论\data\panel\shanghai_grid_cross_section_clean.csv', index=False)
print('\nDataset saved.')
