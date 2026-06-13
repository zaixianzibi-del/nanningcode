# -*- coding: utf-8 -*-
"""
Spatial distribution maps for Nanning: NDVI, Heat Anomaly, O3 Anomaly, CEI
SCI journal style, A4 double-column layout, English only, Times New Roman
"""
import pandas as pd
import numpy as np
import geopandas as gpd
# rasterio no longer needed – using 1 km grid NDVI
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from shapely.geometry import box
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

# ===== Load panel (downscaled with 1km t2m) and compute grid means =====
print('Loading data...')
panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
grid_shp = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')

# Load NDVI separately
print('  Loading NDVI from full panel...')
panel_ndvi = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_full.csv', usecols=['grid_id', 'ndvi'])
ndvi_map = panel_ndvi.drop_duplicates(subset=['grid_id']).set_index('grid_id')['ndvi'].to_dict()

gm = panel.groupby('grid_id').agg(
    heat_anom=('heat_anom', 'mean'),
    o3_anom=('o3_anom', 'mean'),
    CEI=('CEI', 'mean'),
).reset_index()
gm['ndvi'] = gm['grid_id'].map(ndvi_map)

# Merge with grid geometry
gdf = grid_shp[['grid_id', 'geometry']].merge(gm, on='grid_id', how='inner')
gdf = gpd.GeoDataFrame(gdf, geometry='geometry', crs='EPSG:4326')

# Boundary
bnd = gpd.read_file(f'{BASE}/data/boundary/主城区.shp').to_crs(epsg=4326)
bnd_union = bnd.dissolve()

# Clip grid to boundary
gdf = gpd.clip(gdf, bnd_union)

print(f'  Grids within boundary: {len(gdf)}')

print(f'  Using 1 km grid NDVI (panel-level, near-complete coverage)')

# ===== Plot 2x2 =====
fig, axes = plt.subplots(2, 2, figsize=(7.08, 6.5))

# Unified extent from boundary
xmin, ymin, xmax, ymax = bnd_union.total_bounds
xpad, ypad = 0.01, 0.01
xlim = (xmin - xpad, xmax + xpad)
ylim = (ymin - ypad, ymax + ypad)
# Latitude correction for aspect ratio
lat_mid = (ymin + ymax) / 2
aspect_ratio = 1.0 / np.cos(np.radians(lat_mid))

# (a) NDVI – 1 km grid
ax_ndvi = axes[0, 0]
ndvi_vals = gdf['ndvi'].dropna().values
vmin_n, vmax_n = np.percentile(ndvi_vals, [2, 98])
gdf.plot(column='ndvi', ax=ax_ndvi, cmap='YlGn',
         vmin=vmin_n, vmax=vmax_n, edgecolor='none', linewidth=0)
bnd_union.boundary.plot(ax=ax_ndvi, color='black', linewidth=0.8)
ax_ndvi.set_title('(a) NDVI', fontsize=10, fontweight='bold')  # Removed (1 km)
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

# (b)-(d) Grid-level maps
grid_cfg = [
    {
        'col': 'heat_anom',
        'title': '(b) Heat Anomaly',
        'unit': '\u00b0C',
        'cmap': 'RdBu_r',
        'diverging': True,
    },
    {
        'col': 'o3_anom',
        'title': '(c) O$_3$ Anomaly',
        'unit': r'$\mu$g/m$^3$',
        'cmap': 'PuOr_r',
        'diverging': True,
    },
    {
        'col': 'CEI',
        'title': '(d) Compound Exposure Index',
        'unit': 'CEI',
        'cmap': 'YlOrRd',
        'diverging': False,
    },
]

for ax, cfg in zip([axes[0, 1], axes[1, 0], axes[1, 1]], grid_cfg):
    col = cfg['col']
    vals = gdf[col].dropna().values

    if cfg['diverging']:
        vabs = max(abs(np.percentile(vals, 5)), abs(np.percentile(vals, 95)))
        norm = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
        gdf.plot(column=col, ax=ax, cmap=cfg['cmap'], norm=norm,
                 edgecolor='none', linewidth=0)
        sm = plt.cm.ScalarMappable(cmap=cfg['cmap'], norm=norm)
    else:
        vmin = np.percentile(vals, 2)
        vmax = np.percentile(vals, 98)
        gdf.plot(column=col, ax=ax, cmap=cfg['cmap'],
                 vmin=vmin, vmax=vmax, edgecolor='none', linewidth=0)
        sm = plt.cm.ScalarMappable(cmap=cfg['cmap'],
                                   norm=plt.Normalize(vmin=vmin, vmax=vmax))

    bnd_union.boundary.plot(ax=ax, color='black', linewidth=0.8)
    ax.set_title(cfg['title'], fontsize=10, fontweight='bold')
    ax.set_xlabel('Longitude', fontsize=9)
    ax.set_ylabel('Latitude', fontsize=9)
    ax.set_aspect(aspect_ratio)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.tick_params(axis='both', labelsize=8)

    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02, aspect=15)
    cb.set_label(cfg['unit'], fontsize=8)
    cb.ax.tick_params(labelsize=7)

plt.tight_layout(pad=0.5, h_pad=1.0, w_pad=0.8)
fig.savefig(f'{OUT}/nanning_spatial_heat_o3_cei.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT}/nanning_spatial_heat_o3_cei.tif', dpi=300, bbox_inches='tight')
print('Saved: nanning_spatial_heat_o3_cei.png/tif')
plt.close()
