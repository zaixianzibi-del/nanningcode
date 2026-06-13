# -*- coding: utf-8 -*-
"""
Compute VPI for Nanning at 10m resolution using the same formula as Shanghai:
VPI_i = V_ref * (1 - GCR_local) / (1 + k * FAD_local)
Then aggregate to 1km grid and update morphology file.
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.merge import merge as rio_merge
from rasterio.mask import mask as rio_mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.features import geometry_mask
from scipy.ndimage import uniform_filter
import tempfile, os
import warnings
warnings.filterwarnings('ignore')

BASE = r'E:\南宁市街区尺度绿色悖论'

# ===========================================================
# 1. Load and merge CNBH 10m tiles for Nanning
# ===========================================================
print('='*70)
print('Step 1: Load and merge CNBH 10m tiles')
print('='*70)

bnd = gpd.read_file(f'{BASE}/data/boundary/主城区.shp').to_crs(epsg=4326).dissolve()

tile_files = [
    f'{BASE}/data/building_height/CNBH10m_X107Y21.tif',
    f'{BASE}/data/building_height/CNBH10m_X107Y23.tif',
    f'{BASE}/data/building_height/CNBH10m_X109Y21.tif',
    f'{BASE}/data/building_height/CNBH10m_X109Y23.tif',
]

TARGET_CRS = 'EPSG:32648'
bnd_utm = bnd.to_crs(TARGET_CRS)

# Strategy: crop each tile to boundary (in its native CRS), then merge small clips
clipped_datasets = []
tmp_files = []
for tf in tile_files:
    with rasterio.open(tf) as src:
        # Reproject boundary to tile's native CRS
        bnd_tile_crs = bnd.to_crs(src.crs)
        try:
            clip_data, clip_transform = rio_mask(src, bnd_tile_crs.geometry, crop=True, nodata=0)
            if clip_data.max() == 0:
                print(f'  {os.path.basename(tf)}: no data in boundary, skip')
                continue
        except Exception as e:
            print(f'  {os.path.basename(tf)}: no overlap, skip')
            continue

        # Save clipped tile, reproject to TARGET_CRS
        clip_h, clip_w = clip_data.shape[1], clip_data.shape[2]
        clip_profile = src.profile.copy()
        clip_profile.update(transform=clip_transform, height=clip_h, width=clip_w, count=1)

        # Reproject clipped tile to TARGET_CRS
        dst_transform, dst_w, dst_h = calculate_default_transform(
            src.crs, TARGET_CRS, clip_w, clip_h,
            clip_transform[2], clip_transform[5] + clip_transform[4]*clip_h,
            clip_transform[2] + clip_transform[0]*clip_w, clip_transform[5])
        dst_profile = clip_profile.copy()
        dst_profile.update(crs=TARGET_CRS, transform=dst_transform, width=dst_w, height=dst_h)

        tmp_path = os.path.join(tempfile.gettempdir(), f'cnbh_clip_{os.path.basename(tf)}')
        tmp_files.append(tmp_path)
        with rasterio.open(tmp_path, 'w', **dst_profile) as dst:
            reproject(
                source=clip_data[0],
                destination=rasterio.band(dst, 1),
                src_transform=clip_transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=TARGET_CRS,
                resampling=Resampling.nearest)
        print(f'  {os.path.basename(tf)}: clipped {clip_h}x{clip_w} -> reprojected {dst_h}x{dst_w}')
        clipped_datasets.append(rasterio.open(tmp_path))

# Merge clipped tiles
merged, merged_transform = rio_merge(clipped_datasets, method='max')
for ds in clipped_datasets:
    ds.close()
print(f'  Merged shape: {merged.shape}')

# Final crop to boundary in TARGET_CRS
merged_profile = {
    'driver': 'GTiff', 'dtype': merged.dtype,
    'width': merged.shape[2], 'height': merged.shape[1],
    'count': 1, 'crs': TARGET_CRS, 'transform': merged_transform, 'nodata': 0,
}
tmp_merged = os.path.join(tempfile.gettempdir(), 'cnbh_merged_nn.tif')
with rasterio.open(tmp_merged, 'w', **merged_profile) as dst:
    dst.write(merged)
del merged

with rasterio.open(tmp_merged) as src:
    out_image, out_transform = rio_mask(src, bnd_utm.geometry, crop=True, nodata=0)
    bh = out_image[0].astype(np.float32)
    profile = src.profile.copy()
    profile.update(transform=out_transform, height=bh.shape[0], width=bh.shape[1],
                   count=1, dtype='float32', nodata=-9999)

for f in tmp_files + [tmp_merged]:
    try: os.remove(f)
    except: pass

n_building = int(np.sum(bh > 0))
print(f'  Cropped shape: {bh.shape[0]} x {bh.shape[1]} = {bh.size:,} pixels')
print(f'  Building pixels: {n_building:,} ({100*n_building/bh.size:.1f}%)')
if n_building > 0:
    print(f'  Height range (>0): [{bh[bh>0].min():.1f}, {bh[bh>0].max():.1f}] m')

# ===========================================================
# 2. Compute local morphology with 200m moving window
# ===========================================================
print('\n' + '='*70)
print('Step 2: Compute local morphology (200m window)')
print('='*70)

W = 21  # 21 pixels = 210m neighborhood
bh_clean = np.nan_to_num(bh, nan=0.0).astype(np.float64)
bmask = (bh_clean > 0).astype(np.float64)

# GCR = fraction of building pixels in window
gcr_mean = uniform_filter(bmask, size=W, mode='constant', cval=0)
bh_mean_local = uniform_filter(bh_clean, size=W, mode='constant', cval=0)

# Local mean building height (of building pixels only)
h_local = np.where(gcr_mean > 0.001, bh_mean_local / gcr_mean, 0.0)

# FAD podium layer
L_win = W * 10.0  # 210m
fad_local = gcr_mean * np.minimum(h_local, 15.0) / L_win

print(f'  GCR: mean={gcr_mean.mean():.4f}, range=[{gcr_mean.min():.4f}, {gcr_mean.max():.4f}]')
print(f'  FAD: mean={fad_local.mean():.5f}, range=[{fad_local.min():.5f}, {fad_local.max():.5f}]')

# ===========================================================
# 3. Compute VPI at 10m
# ===========================================================
print('\n' + '='*70)
print('Step 3: Compute VPI = V_ref * (1-GCR) / (1+k*FAD)')
print('='*70)

V_ref = 2.8124  # ERA5 afternoon mean wind speed for Nanning (m/s)
k = 50          # empirical decay coefficient (Ng et al., 2012)

VPI_10m = V_ref * (1 - gcr_mean) / (1 + k * fad_local)

# Mask outside boundary
valid_mask = ~geometry_mask(bnd_utm.geometry, transform=out_transform,
                           out_shape=bh.shape, all_touched=True)
VPI_10m[~valid_mask] = np.nan

print(f'  V_ref = {V_ref:.4f} m/s (ERA5 afternoon mean)')
print(f'  k = {k}')
print(f'  VPI_10m: mean={np.nanmean(VPI_10m):.4f}, std={np.nanstd(VPI_10m):.4f}')
print(f'           range=[{np.nanmin(VPI_10m):.4f}, {np.nanmax(VPI_10m):.4f}]')
print(f'  Always >= 0: {np.nanmin(VPI_10m) >= 0}')

# ===========================================================
# 4. Aggregate to 1km grid
# ===========================================================
print('\n' + '='*70)
print('Step 4: Aggregate to 1km grid')
print('='*70)

grid = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp').to_crs(TARGET_CRS)

# Convert grid bounds to pixel indices for efficient extraction
ox, oy = out_transform[2], out_transform[5]
px, py = out_transform[0], out_transform[4]  # px>0, py<0
nrows, ncols = bh.shape

results = []
for idx, row in grid.iterrows():
    minx, miny, maxx, maxy = row.geometry.bounds
    # Convert UTM coords to pixel indices
    c0 = max(0, int((minx - ox) / px))
    c1 = min(ncols, int(np.ceil((maxx - ox) / px)))
    r0 = max(0, int((maxy - oy) / py))  # py<0, so maxy gives smaller row
    r1 = min(nrows, int(np.ceil((miny - oy) / py)))

    if r0 >= r1 or c0 >= c1:
        results.append({'grid_id': row['grid_id'],
                        'VPI': np.nan, 'GCR_local_mean': np.nan, 'FAD_local_mean': np.nan})
        continue

    vpi_block = VPI_10m[r0:r1, c0:c1]
    vpi_valid = vpi_block[~np.isnan(vpi_block)]

    if len(vpi_valid) == 0:
        results.append({'grid_id': row['grid_id'],
                        'VPI': np.nan, 'GCR_local_mean': np.nan, 'FAD_local_mean': np.nan})
        continue

    results.append({
        'grid_id': row['grid_id'],
        'VPI': np.nanmean(vpi_block),
        'GCR_local_mean': np.nanmean(gcr_mean[r0:r1, c0:c1]),
        'FAD_local_mean': np.nanmean(fad_local[r0:r1, c0:c1]),
    })

    if (idx + 1) % 2000 == 0:
        print(f'  Processed {idx+1}/{len(grid)} grids...')

vpi_df = pd.DataFrame(results)
print(f'  Aggregated {len(vpi_df)} grid cells, valid VPI: {vpi_df["VPI"].notna().sum()}')
print(f'  VPI: mean={vpi_df["VPI"].mean():.4f}, std={vpi_df["VPI"].std():.4f}')
print(f'       range=[{vpi_df["VPI"].min():.4f}, {vpi_df["VPI"].max():.4f}]')
print(f'  Always >= 0: {(vpi_df["VPI"].dropna() >= 0).all()}')

# ===========================================================
# 5. Update morphology file
# ===========================================================
print('\n' + '='*70)
print('Step 5: Update morphology file')
print('='*70)

morph = pd.read_csv(f'{BASE}/data/panel/nanning_grid_morphology_vpi.csv')
old_vpi_stats = morph['vpi'].describe()
print('Old VPI stats:')
print(f'  mean={old_vpi_stats["mean"]:.4f}, range=[{old_vpi_stats["min"]:.4f}, {old_vpi_stats["max"]:.4f}]')

# Replace vpi column
morph = morph.drop(columns=['vpi'])
morph = morph.merge(vpi_df[['grid_id', 'VPI', 'GCR_local_mean', 'FAD_local_mean']],
                    on='grid_id', how='left')
morph = morph.rename(columns={'VPI': 'vpi'})

print('\nNew VPI stats:')
print(f'  mean={morph["vpi"].mean():.4f}, std={morph["vpi"].std():.4f}')
print(f'  range=[{morph["vpi"].min():.4f}, {morph["vpi"].max():.4f}]')
print(f'  Missing: {morph["vpi"].isna().sum()}')

out_path = f'{BASE}/data/panel/nanning_grid_morphology_vpi.csv'
morph.to_csv(out_path, index=False)
print(f'\n  Saved: {out_path}')

# Correlations
print('\n=== VPI Correlations ===')
for col in ['bcr_cnbh', 'bh_mean', 'bvd', 'open_space', 'road_density']:
    r = morph[['vpi', col]].dropna().corr().iloc[0, 1]
    print(f'  VPI vs {col:25s}: r={r:.3f}')

print('\nDone.')
