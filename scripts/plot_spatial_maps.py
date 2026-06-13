# -*- coding: utf-8 -*-
"""
Spatial distribution maps: NDVI (10m), Heat_Anomaly (30m), O3_Anomaly, CEI
A4 double-column layout, SCI journal style.
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 8
matplotlib.rcParams['axes.titlesize'] = 10
matplotlib.rcParams['axes.labelsize'] = 9
matplotlib.rcParams['xtick.labelsize'] = 7
matplotlib.rcParams['ytick.labelsize'] = 7
matplotlib.rcParams['legend.fontsize'] = 8

# --- Paths ---
BASE = r'E:\南宁市街区尺度绿色悖论\data'
ndvi_tif = BASE + r'\NDVI_greenness\Shanghai_S2_NDVI_summer_median_2019_10m.tif'
lst_tif = BASE + r'\LST_Landsat\Shanghai_Landsat8_LST_summer_mean_2019_30m.tif'
bnd_shp = BASE + r'\boundary\上海外环以内_polygon.shp'
grid_shp = BASE + r'\grid\shanghai_grid_1km.shp'
csv_path = BASE + r'\panel\shanghai_grid_cross_section_clean.csv'

# --- Load boundary ---
bnd = gpd.read_file(bnd_shp)
bnd_geom = bnd.geometry.values

# --- Load grid + CSV ---
grid = gpd.read_file(grid_shp)
df = pd.read_csv(csv_path)
grid = grid.merge(df[['grid_id', 'Heat_Anomaly', 'O3_Anomaly', 'CEI', 'frac_inside']], on='grid_id')
grid = grid[grid['frac_inside'] >= 0.5].copy()
# Slightly buffer polygons to remove hairline seams between adjacent grid cells
# when rendering choropleth-style maps.
grid['geometry'] = grid.geometry.buffer(1e-6)

# --- Read and clip rasters ---
def read_clipped_raster(tif_path, geometries):
    with rasterio.open(tif_path) as src:
        out_image, out_transform = rio_mask(src, geometries, crop=True, nodata=np.nan)
        data = out_image[0].astype(np.float32)
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
        extent = [out_transform[2],
                  out_transform[2] + out_transform[0] * data.shape[1],
                  out_transform[5] + out_transform[4] * data.shape[0],
                  out_transform[5]]
    return data, extent

print('Reading NDVI 10m...')
ndvi_data, ndvi_ext = read_clipped_raster(ndvi_tif, bnd_geom)
ndvi_data[ndvi_data < -0.2] = np.nan
ndvi_data[ndvi_data > 1.0] = np.nan
print('  NDVI shape: {}, range: [{:.3f}, {:.3f}]'.format(
    ndvi_data.shape, np.nanmin(ndvi_data), np.nanmax(ndvi_data)
))

print('Reading LST 30m...')
lst_data, lst_ext = read_clipped_raster(lst_tif, bnd_geom)
lst_data[lst_data < 10] = np.nan
lst_data[lst_data > 60] = np.nan
lst_mean = np.nanmean(lst_data)
heat_anom_data = lst_data - lst_mean
print('  LST shape: {}, city mean: {:.1f}°C'.format(heat_anom_data.shape, lst_mean))
print('  Heat_Anomaly range: [{:.1f}, {:.1f}]'.format(
    np.nanmin(heat_anom_data), np.nanmax(heat_anom_data)
))

# --- Figure: 2x2 ---
fig, axes = plt.subplots(
    2,
    2,
    figsize=(7.08, 7.5),
    gridspec_kw={'wspace': 0.02, 'hspace': 0.06}
)
for ax in axes.ravel():
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_visible(False)

# (a) NDVI 10m
ax = axes[0, 0]
im = ax.imshow(ndvi_data, extent=ndvi_ext, cmap='RdYlGn', vmin=0, vmax=0.6,
               interpolation='nearest', aspect='equal')
bnd.boundary.plot(ax=ax, color='black', linewidth=0.5)
ax.set_title('(a) NDVI (10 m, Sentinel-2)', fontweight='bold')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="4%", pad=0.05)
cb = fig.colorbar(im, cax=cax)
cb.set_label('NDVI', fontsize=8)

# (b) Heat Anomaly 30m
ax = axes[0, 1]
vmax_h = 8
norm_h = TwoSlopeNorm(vmin=-vmax_h, vcenter=0, vmax=vmax_h)
im = ax.imshow(heat_anom_data, extent=lst_ext, cmap='RdBu_r', norm=norm_h,
               interpolation='nearest', aspect='equal')
bnd.boundary.plot(ax=ax, color='black', linewidth=0.5)
ax.set_title('(b) Heat Anomaly (30 m, Landsat 8)', fontweight='bold')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="4%", pad=0.05)
cb = fig.colorbar(im, cax=cax)
cb.set_label('Heat Anomaly (°C)', fontsize=8)

# Helper: render the regular grid as a raster to avoid hairline seams
# caused by polygon boundary rendering in choropleth plots.
def grid_to_raster(df, value_col):
    d = df[['lon', 'lat', value_col]].dropna().copy()
    # Round coordinates slightly to make the grid perfectly regular for pivoting.
    d['lon_r'] = d['lon'].round(8)
    d['lat_r'] = d['lat'].round(8)
    pivot = d.pivot_table(index='lat_r', columns='lon_r', values=value_col, aggfunc='mean')
    pivot = pivot.sort_index(ascending=True)
    return pivot

# (c) O3 Anomaly (grid)
ax = axes[1, 0]
o3_raster = grid_to_raster(grid, 'O3_Anomaly')
vmax_o = max(abs(np.nanmin(o3_raster.values)), abs(np.nanmax(o3_raster.values)))
norm_o = TwoSlopeNorm(vmin=-vmax_o, vcenter=0, vmax=vmax_o)
ax.imshow(o3_raster.values, cmap='RdBu_r', norm=norm_o,
          interpolation='nearest', aspect='equal',
          extent=[o3_raster.columns.min(), o3_raster.columns.max(),
                  o3_raster.index.min(), o3_raster.index.max()],
          origin='lower')
bnd.boundary.plot(ax=ax, color='black', linewidth=0.5)
ax.set_title('(c) O$_3$ Anomaly (1 km grid)', fontweight='bold')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="4%", pad=0.05)
sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=norm_o)
sm.set_array([])
cb = fig.colorbar(sm, cax=cax)
cb.set_label('O$_3$ Anomaly (μg/m³)', fontsize=8)

# (d) CEI (grid)
ax = axes[1, 1]
cei_raster = grid_to_raster(grid, 'CEI')
ax.imshow(cei_raster.values, cmap='YlOrRd', vmin=0, vmax=1,
          interpolation='nearest', aspect='equal',
          extent=[cei_raster.columns.min(), cei_raster.columns.max(),
                  cei_raster.index.min(), cei_raster.index.max()],
          origin='lower')
bnd.boundary.plot(ax=ax, color='black', linewidth=0.5)
ax.set_title('(d) Compound Exposure Index (1 km grid)', fontweight='bold')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="4%", pad=0.05)
sm = plt.cm.ScalarMappable(cmap='YlOrRd', norm=plt.Normalize(0, 1))
sm.set_array([])
cb = fig.colorbar(sm, cax=cax)
cb.set_label('CEI', fontsize=8)

plt.tight_layout(pad=0.5)
out = BASE + r'\figures\spatial_distribution_maps.png'
plt.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.02, facecolor='white')
plt.close()
print('\nSaved: {}'.format(out))
