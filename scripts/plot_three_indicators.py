# -*- coding: utf-8 -*-
"""
Spatial distribution maps: Heat_Anomaly, O3_Anomaly, CEI (grid-level means)
SCI journal style, A4 double-column layout, English only, Times New Roman
"""
import pandas as pd
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from shapely.geometry import box
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 9
matplotlib.rcParams['axes.titlesize'] = 11
matplotlib.rcParams['axes.labelsize'] = 10
matplotlib.rcParams['xtick.labelsize'] = 9
matplotlib.rcParams['ytick.labelsize'] = 9
matplotlib.rcParams['legend.fontsize'] = 9

BASE = r'E:\南宁市街区尺度绿色悖论'
OUT = f'{BASE}/data/figures'

# ===== Load panel & compute grid means =====
panel = pd.read_csv(f'{BASE}/data/panel/shanghai_hourly_panel_full.csv')
static = pd.read_csv(f'{BASE}/data/panel/shanghai_grid_cross_section_clean.csv')
gm = panel.groupby('grid_id').agg(
    Heat_Anomaly=('Heat_Anomaly', 'mean'),
    O3_Anomaly=('O3_Anomaly', 'mean'),
    CEI=('CEI', 'mean'),
    lon=('lon', 'first'),
    lat=('lat', 'first')
).reset_index()
gm = gm.merge(static[['grid_id', 'NDVI_Mean']], on='grid_id', how='left')

# Build 1km grid polygons
dx, dy = 0.009, 0.009
gdf = gpd.GeoDataFrame(gm, geometry=[
    box(r['lon']-dx/2, r['lat']-dy/2, r['lon']+dx/2, r['lat']+dy/2)
    for _, r in gm.iterrows()], crs='EPSG:4326')

# Boundary
bnd = gpd.read_file(f'{BASE}/data/boundary/上海外环以内_polygon.shp').to_crs(epsg=4326)

# ===== Load 10m NDVI raster =====
ndvi_tif = f'{BASE}/data/NDVI_greenness/Shanghai_S2_NDVI_summer_median_2019_10m.tif'
with rasterio.open(ndvi_tif) as src:
    ndvi_data, ndvi_transform = rio_mask(src, bnd.geometry, crop=True)
    ndvi_arr = ndvi_data[0]
    ndvi_arr = np.where(ndvi_arr <= 0, np.nan, ndvi_arr)
    ndvi_extent = [
        ndvi_transform[2],
        ndvi_transform[2] + ndvi_transform[0] * ndvi_arr.shape[1],
        ndvi_transform[5] + ndvi_transform[4] * ndvi_arr.shape[0],
        ndvi_transform[5]
    ]

# ===== Plot 2x2 =====
fig, axes = plt.subplots(2, 2, figsize=(7.08, 5.8))

# Unified extent from boundary
xmin, ymin, xmax, ymax = bnd.total_bounds
xpad, ypad = 0.005, 0.005
xlim = (xmin - xpad, xmax + xpad)
ylim = (ymin - ypad, ymax + ypad)
# Latitude correction for aspect ratio at ~31N
lat_mid = (ymin + ymax) / 2
aspect_ratio = 1.0 / np.cos(np.radians(lat_mid))

# (a) NDVI 10m raster
ax_ndvi = axes[0, 0]
vmin_n, vmax_n = np.nanpercentile(ndvi_arr, [2, 98])
im_ndvi = ax_ndvi.imshow(ndvi_arr, extent=ndvi_extent, origin='upper',
                         cmap='YlGn', vmin=vmin_n, vmax=vmax_n,
                         aspect='auto')
bnd.boundary.plot(ax=ax_ndvi, color='black', linewidth=0.8)
ax_ndvi.set_title('(a) NDVI (10 m)', fontsize=10, fontweight='bold')
ax_ndvi.set_xlabel('Longitude', fontsize=9)
ax_ndvi.set_ylabel('Latitude', fontsize=9)
ax_ndvi.tick_params(axis='both', labelsize=8)
ax_ndvi.set_xlim(xlim)
ax_ndvi.set_ylim(ylim)
ax_ndvi.set_aspect(aspect_ratio)
cb_ndvi = plt.colorbar(im_ndvi, ax=ax_ndvi, shrink=0.6, pad=0.02, aspect=15)
cb_ndvi.set_label('NDVI', fontsize=8)
cb_ndvi.ax.tick_params(labelsize=7)

# (b)-(d) Grid-level maps
grid_cfg = [
    {
        'col': 'Heat_Anomaly',
        'title': '(b) Heat Anomaly',
        'unit': '\u00b0C',
        'cmap': 'RdBu_r',
        'diverging': True,
    },
    {
        'col': 'O3_Anomaly',
        'title': '(c) O$_3$ Anomaly',
        'unit': '\u03bcg/m$^3$',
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

for ax, cfg in zip([axes[0,1], axes[1,0], axes[1,1]], grid_cfg):
    col = cfg['col']
    vals = gdf[col].values

    if cfg['diverging']:
        vabs = max(abs(np.percentile(vals, 2)), abs(np.percentile(vals, 98)))
        norm = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
        gdf.plot(column=col, ax=ax, cmap=cfg['cmap'], norm=norm,
                 edgecolor='none', linewidth=0)
        sm = plt.cm.ScalarMappable(cmap=cfg['cmap'], norm=norm)
    else:
        vmin = cfg.get('vmin', np.percentile(vals, 2))
        vmax = cfg.get('vmax', np.percentile(vals, 98))
        gdf.plot(column=col, ax=ax, cmap=cfg['cmap'],
                 vmin=vmin, vmax=vmax, edgecolor='none', linewidth=0)
        sm = plt.cm.ScalarMappable(cmap=cfg['cmap'],
                                   norm=plt.Normalize(vmin=vmin, vmax=vmax))

    bnd.boundary.plot(ax=ax, color='black', linewidth=0.8)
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
fig.savefig(f'{OUT}/spatial_heat_o3_cei.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT}/spatial_heat_o3_cei.tif', dpi=300, bbox_inches='tight')
print('Saved: spatial_heat_o3_cei.png/tif')
plt.close()
