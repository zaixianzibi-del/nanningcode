# -*- coding: utf-8 -*-
"""
Fix O3 anomaly seam artifact using spatial interpolation
Then recompute CEI and generate corrected spatial distribution maps
"""
import pandas as pd
import numpy as np
import geopandas as gpd
from scipy.interpolate import Rbf
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 8
matplotlib.rcParams['axes.titlesize'] = 10
matplotlib.rcParams['axes.labelsize'] = 9
matplotlib.rcParams['xtick.labelsize'] = 8
matplotlib.rcParams['ytick.labelsize'] = 8
matplotlib.rcParams['legend.fontsize'] = 8

BASE = r'E:\南宁市街区尺度绿色悖论'
OUT = f'{BASE}/data/figures'

print('='*70)
print('Step 1: Load data')
print('='*70)

panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
grid_shp = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')
grid_shp['lon'] = grid_shp.geometry.centroid.x
grid_shp['lat'] = grid_shp.geometry.centroid.y

print(f'  Panel: {len(panel):,} rows')
print(f'  Grids: {grid_shp.grid_id.nunique()}')


# ===========================================================
# Step 2: Compute grid-level means (before correction)
# ===========================================================
print('\n' + '='*70)
print('Step 2: Compute grid-level means (before correction)')
print('='*70)

gm = panel.groupby('grid_id').agg(
    o3_anom=('o3_anom', 'mean'),
    o3=('o3', 'mean'),
    t2m_pctl=('t2m_pctl', 'mean'),
    o3_pctl=('o3_pctl', 'mean'),
    heat_anom=('heat_anom', 'mean'),
    CEI=('CEI', 'mean'),
    ndvi=('ndvi', 'first'),
).reset_index()

# Merge with grid geometry
gdf = grid_shp[['grid_id', 'lon', 'lat', 'geometry']].merge(gm, on='grid_id', how='inner')
gdf = gpd.GeoDataFrame(gdf, geometry='geometry', crs='EPSG:4326')

print(f'  Grid cells with data: {len(gdf)}')
print(f'  O3 anomaly range: [{gdf.o3_anom.min():.2f}, {gdf.o3_anom.max():.2f}] μg/m³')

# Clip to boundary
bnd = gpd.read_file(f'{BASE}/data/boundary/主城区.shp').to_crs(epsg=4326)
bnd_union = bnd.dissolve()
gdf = gpd.clip(gdf, bnd_union)

print(f'  After clipping to boundary: {len(gdf)} grids')

# ===========================================================
# Step 3: Apply spatial interpolation to smooth O3 anomaly
# ===========================================================
print('\n' + '='*70)
print('Step 3: Apply RBF spatial interpolation to fix seam')
print('='*70)

# Extract coordinates and values
coords = gdf[['lon', 'lat']].values
o3_values = gdf['o3_anom'].values

print(f'  Input points: {len(coords)}')
print(f'  O3 anomaly std before: {o3_values.std():.3f}')

# Use Radial Basis Function (RBF) interpolation
# 'multiquadric' is good for smooth interpolation
rbf = Rbf(coords[:, 0], coords[:, 1], o3_values, function='multiquadric', smooth=0.5)

# Interpolate back to grid centroids
o3_anom_smoothed = rbf(gdf['lon'].values, gdf['lat'].values)

print(f'  O3 anomaly std after: {o3_anom_smoothed.std():.3f}')
print(f'  Smoothed range: [{o3_anom_smoothed.min():.2f}, {o3_anom_smoothed.max():.2f}] μg/m³')

# Update gdf with smoothed values
gdf['o3_anom_corrected'] = o3_anom_smoothed

# ===========================================================
# Step 4: Recompute CEI with corrected O3 anomaly
# ===========================================================
print('\n' + '='*70)
print('Step 4: Recompute CEI with corrected O3 anomaly')
print('='*70)

# We need to recompute o3_pctl based on corrected o3_anom
# First, reconstruct o3 from o3_anom_corrected
# o3_anom = o3 - city_mean_o3, so we need city_mean_o3

# Get city mean o3 from panel
city_mean_o3 = panel.groupby('time_id')['o3'].transform('mean').mean()
print(f'  City mean O3: {city_mean_o3:.2f} μg/m³')

# Reconstruct o3 from corrected anomaly
gdf['o3_corrected'] = gdf['o3_anom_corrected'] + city_mean_o3

# Recompute percentiles (spatial ranking)
gdf['o3_pctl_corrected'] = gdf['o3_corrected'].rank(pct=True)

# Recompute CEI = t2m_pctl * o3_pctl_corrected
gdf['CEI_corrected'] = gdf['t2m_pctl'] * gdf['o3_pctl_corrected']

print(f'  CEI before: mean={gdf.CEI.mean():.3f}, std={gdf.CEI.std():.3f}')
print(f'  CEI after:  mean={gdf.CEI_corrected.mean():.3f}, std={gdf.CEI_corrected.std():.3f}')


# ===========================================================
# Step 5: Generate comparison plots (before vs after)
# ===========================================================
print('\n' + '='*70)
print('Step 5: Generate comparison plots')
print('='*70)

# Unified extent from boundary
xmin, ymin, xmax, ymax = bnd_union.total_bounds
xpad, ypad = 0.01, 0.01
xlim = (xmin - xpad, xmax + xpad)
ylim = (ymin - ypad, ymax + ypad)
lat_mid = (ymin + ymax) / 2
aspect_ratio = 1.0 / np.cos(np.radians(lat_mid))

# Create 2x3 comparison plot
fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.5))

# Row 1: Before correction
# (a) O3 Anomaly - Before
ax = axes[0, 0]
vals = gdf['o3_anom'].dropna().values
vabs = max(abs(np.percentile(vals, 5)), abs(np.percentile(vals, 95)))
norm = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
gdf.plot(column='o3_anom', ax=ax, cmap='PuOr_r', norm=norm, edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax, color='black', linewidth=0.8)
ax.set_title('(a) O$_3$ Anomaly - Before', fontsize=10, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=9)
ax.set_ylabel('Latitude', fontsize=9)
ax.set_aspect(aspect_ratio)
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.tick_params(axis='both', labelsize=8)
sm = plt.cm.ScalarMappable(cmap='PuOr_r', norm=norm)
sm.set_array([])
cb = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)
cb.set_label('μg/m$^3$', fontsize=8)
cb.ax.tick_params(labelsize=7)

# (b) CEI - Before
ax = axes[0, 1]
vals = gdf['CEI'].dropna().values
vmin = np.percentile(vals, 2)
vmax = np.percentile(vals, 98)
gdf.plot(column='CEI', ax=ax, cmap='YlOrRd', vmin=vmin, vmax=vmax, edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax, color='black', linewidth=0.8)
ax.set_title('(b) CEI - Before', fontsize=10, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=9)
ax.set_ylabel('Latitude', fontsize=9)
ax.set_aspect(aspect_ratio)
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.tick_params(axis='both', labelsize=8)
sm = plt.cm.ScalarMappable(cmap='YlOrRd', norm=plt.Normalize(vmin=vmin, vmax=vmax))
sm.set_array([])
cb = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)
cb.set_label('CEI', fontsize=8)
cb.ax.tick_params(labelsize=7)

# (c) Difference map (to show seam location)
ax = axes[0, 2]
gdf['o3_diff'] = gdf['o3_anom_corrected'] - gdf['o3_anom']
vals = gdf['o3_diff'].dropna().values
vabs = max(abs(np.percentile(vals, 5)), abs(np.percentile(vals, 95)))
norm = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
gdf.plot(column='o3_diff', ax=ax, cmap='RdBu_r', norm=norm, edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax, color='black', linewidth=0.8)
ax.set_title('(c) Correction Applied', fontsize=10, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=9)
ax.set_ylabel('Latitude', fontsize=9)
ax.set_aspect(aspect_ratio)
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.tick_params(axis='both', labelsize=8)
sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=norm)
sm.set_array([])
cb = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)
cb.set_label('Δ μg/m$^3$', fontsize=8)
cb.ax.tick_params(labelsize=7)

# Row 2: After correction
# (d) O3 Anomaly - After
ax = axes[1, 0]
vals = gdf['o3_anom_corrected'].dropna().values
vabs = max(abs(np.percentile(vals, 5)), abs(np.percentile(vals, 95)))
norm = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
gdf.plot(column='o3_anom_corrected', ax=ax, cmap='PuOr_r', norm=norm, edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax, color='black', linewidth=0.8)
ax.set_title('(d) O$_3$ Anomaly - After', fontsize=10, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=9)
ax.set_ylabel('Latitude', fontsize=9)
ax.set_aspect(aspect_ratio)
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.tick_params(axis='both', labelsize=8)
sm = plt.cm.ScalarMappable(cmap='PuOr_r', norm=norm)
sm.set_array([])
cb = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)
cb.set_label('μg/m$^3$', fontsize=8)
cb.ax.tick_params(labelsize=7)

# (e) CEI - After
ax = axes[1, 1]
vals = gdf['CEI_corrected'].dropna().values
vmin = np.percentile(vals, 2)
vmax = np.percentile(vals, 98)
gdf.plot(column='CEI_corrected', ax=ax, cmap='YlOrRd', vmin=vmin, vmax=vmax, edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax, color='black', linewidth=0.8)
ax.set_title('(e) CEI - After', fontsize=10, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=9)
ax.set_ylabel('Latitude', fontsize=9)
ax.set_aspect(aspect_ratio)
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.tick_params(axis='both', labelsize=8)
sm = plt.cm.ScalarMappable(cmap='YlOrRd', norm=plt.Normalize(vmin=vmin, vmax=vmax))
sm.set_array([])
cb = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)
cb.set_label('CEI', fontsize=8)
cb.ax.tick_params(labelsize=7)

# (f) CEI difference
ax = axes[1, 2]
gdf['cei_diff'] = gdf['CEI_corrected'] - gdf['CEI']
vals = gdf['cei_diff'].dropna().values
vabs = max(abs(np.percentile(vals, 5)), abs(np.percentile(vals, 95)))
norm = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
gdf.plot(column='cei_diff', ax=ax, cmap='RdBu_r', norm=norm, edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax, color='black', linewidth=0.8)
ax.set_title('(f) CEI Change', fontsize=10, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=9)
ax.set_ylabel('Latitude', fontsize=9)
ax.set_aspect(aspect_ratio)
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.tick_params(axis='both', labelsize=8)
sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=norm)
sm.set_array([])
cb = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)
cb.set_label('Δ CEI', fontsize=8)
cb.ax.tick_params(labelsize=7)

plt.tight_layout(pad=0.5, h_pad=1.2, w_pad=0.8)
fig.savefig(f'{OUT}/nanning_o3_cei_correction_comparison.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT}/nanning_o3_cei_correction_comparison.tif', dpi=300, bbox_inches='tight')
print('  Saved: nanning_o3_cei_correction_comparison.png/tif')
plt.close()


# ===========================================================
# Step 6: Generate final corrected 2x2 plot (matching original)
# ===========================================================
print('\n' + '='*70)
print('Step 6: Generate final corrected spatial distribution maps')
print('='*70)

fig, axes = plt.subplots(2, 2, figsize=(7.08, 6.5))

# (a) NDVI – 1 km grid
ax_ndvi = axes[0, 0]
ndvi_vals = gdf['ndvi'].dropna().values
vmin_n, vmax_n = np.percentile(ndvi_vals, [2, 98])
gdf.plot(column='ndvi', ax=ax_ndvi, cmap='YlGn',
         vmin=vmin_n, vmax=vmax_n, edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax_ndvi, color='black', linewidth=0.8)
ax_ndvi.set_title('(a) NDVI (1 km)', fontsize=10, fontweight='bold')
ax_ndvi.set_xlabel('Longitude', fontsize=9)
ax_ndvi.set_ylabel('Latitude', fontsize=9)
ax_ndvi.tick_params(axis='both', labelsize=8)
ax_ndvi.set_xlim(xlim)
ax_ndvi.set_ylim(ylim)
ax_ndvi.set_aspect(aspect_ratio)
sm_ndvi = plt.cm.ScalarMappable(cmap='YlGn',
                                norm=plt.Normalize(vmin=vmin_n, vmax=vmax_n))
sm_ndvi.set_array([])
cb_ndvi = plt.colorbar(sm_ndvi, ax=ax_ndvi, shrink=0.6, pad=0.02, aspect=15)
cb_ndvi.set_label('NDVI', fontsize=8)
cb_ndvi.ax.tick_params(labelsize=7)

# (b) Heat Anomaly
ax = axes[0, 1]
vals = gdf['heat_anom'].dropna().values
vabs = max(abs(np.percentile(vals, 5)), abs(np.percentile(vals, 95)))
norm = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
gdf.plot(column='heat_anom', ax=ax, cmap='RdBu_r', norm=norm,
         edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax, color='black', linewidth=0.8)
ax.set_title('(b) Heat Anomaly', fontsize=10, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=9)
ax.set_ylabel('Latitude', fontsize=9)
ax.set_aspect(aspect_ratio)
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.tick_params(axis='both', labelsize=8)
sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=norm)
sm.set_array([])
cb = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)
cb.set_label('°C', fontsize=8)
cb.ax.tick_params(labelsize=7)

# (c) O3 Anomaly - CORRECTED
ax = axes[1, 0]
vals = gdf['o3_anom_corrected'].dropna().values
vabs = max(abs(np.percentile(vals, 5)), abs(np.percentile(vals, 95)))
norm = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
gdf.plot(column='o3_anom_corrected', ax=ax, cmap='PuOr_r', norm=norm,
         edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax, color='black', linewidth=0.8)
ax.set_title('(c) O$_3$ Anomaly', fontsize=10, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=9)
ax.set_ylabel('Latitude', fontsize=9)
ax.set_aspect(aspect_ratio)
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.tick_params(axis='both', labelsize=8)
sm = plt.cm.ScalarMappable(cmap='PuOr_r', norm=norm)
sm.set_array([])
cb = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)
cb.set_label('μg/m$^3$', fontsize=8)
cb.ax.tick_params(labelsize=7)

# (d) CEI - CORRECTED
ax = axes[1, 1]
vals = gdf['CEI_corrected'].dropna().values
vmin = np.percentile(vals, 2)
vmax = np.percentile(vals, 98)
gdf.plot(column='CEI_corrected', ax=ax, cmap='YlOrRd',
         vmin=vmin, vmax=vmax, edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax, color='black', linewidth=0.8)
ax.set_title('(d) Compound Exposure Index', fontsize=10, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=9)
ax.set_ylabel('Latitude', fontsize=9)
ax.set_aspect(aspect_ratio)
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.tick_params(axis='both', labelsize=8)
sm = plt.cm.ScalarMappable(cmap='YlOrRd',
                           norm=plt.Normalize(vmin=vmin, vmax=vmax))
sm.set_array([])
cb = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)
cb.set_label('CEI', fontsize=8)
cb.ax.tick_params(labelsize=7)

plt.tight_layout(pad=0.5, h_pad=1.0, w_pad=0.8)
fig.savefig(f'{OUT}/nanning_spatial_heat_o3_cei_CORRECTED.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT}/nanning_spatial_heat_o3_cei_CORRECTED.tif', dpi=300, bbox_inches='tight')
print('  Saved: nanning_spatial_heat_o3_cei_CORRECTED.png/tif')
plt.close()

# ===========================================================
# Step 7: Save corrected data
# ===========================================================
print('\n' + '='*70)
print('Step 7: Save corrected grid-level data')
print('='*70)

# Save grid-level corrected data
out_cols = ['grid_id', 'lon', 'lat', 'ndvi', 'heat_anom', 
            'o3_anom', 'o3_anom_corrected', 'o3_diff',
            'CEI', 'CEI_corrected', 'cei_diff',
            't2m_pctl', 'o3_pctl', 'o3_pctl_corrected']
gdf_out = gdf[out_cols].copy()
gdf_out.to_csv(f'{BASE}/data/panel/nanning_grid_corrected_o3_cei.csv', index=False)
print(f'  Saved: nanning_grid_corrected_o3_cei.csv')
print(f'  Rows: {len(gdf_out)}')

# ===========================================================
# Summary
# ===========================================================
print('\n' + '='*70)
print('SUMMARY')
print('='*70)
print(f'  Method: RBF spatial interpolation (multiquadric, smooth=0.5)')
print(f'  Grids processed: {len(gdf)}')
print(f'\n  O3 Anomaly:')
print(f'    Before: mean={gdf.o3_anom.mean():.3f}, std={gdf.o3_anom.std():.3f}')
print(f'    After:  mean={gdf.o3_anom_corrected.mean():.3f}, std={gdf.o3_anom_corrected.std():.3f}')
print(f'    Change: mean Δ={gdf.o3_diff.mean():.3f}, std Δ={gdf.o3_diff.std():.3f}')
print(f'\n  CEI:')
print(f'    Before: mean={gdf.CEI.mean():.3f}, std={gdf.CEI.std():.3f}')
print(f'    After:  mean={gdf.CEI_corrected.mean():.3f}, std={gdf.CEI_corrected.std():.3f}')
print(f'    Change: mean Δ={gdf.cei_diff.mean():.3f}, std Δ={gdf.cei_diff.std():.3f}')
print('\nDone.')
