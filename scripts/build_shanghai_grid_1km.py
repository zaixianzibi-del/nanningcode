# -*- coding: utf-8 -*-
"""
Step 1: Create 1km regular grid within Shanghai outer ring boundary.
Grid is in UTM Zone 51N (EPSG:32651) for accurate 1km spacing,
then reprojected back to WGS84 for consistency with raster data.
"""
import geopandas as gpd
import numpy as np
from shapely.geometry import box
import os

# --- Paths ---
boundary_shp = r'E:\南宁市街区尺度绿色悖论\data\boundary\上海中心城区_外环以内_merged.shp'
out_dir = r'E:\南宁市街区尺度绿色悖论\data\grid'
os.makedirs(out_dir, exist_ok=True)

# --- Load boundary ---
bnd = gpd.read_file(boundary_shp)
print(f'Boundary CRS: {bnd.crs}')
print(f'Boundary area: {bnd.to_crs("EPSG:32651").area.sum()/1e6:.1f} km2')

# --- Project to UTM 51N for metric grid ---
bnd_utm = bnd.to_crs('EPSG:32651')
xmin, ymin, xmax, ymax = bnd_utm.total_bounds
print(f'UTM bounds: x=[{xmin:.0f}, {xmax:.0f}], y=[{ymin:.0f}, {ymax:.0f}]')

# --- Generate 1km grid cells ---
cell_size = 1000  # meters
# Snap to round km
xmin_snap = np.floor(xmin / cell_size) * cell_size
ymin_snap = np.floor(ymin / cell_size) * cell_size
xmax_snap = np.ceil(xmax / cell_size) * cell_size
ymax_snap = np.ceil(ymax / cell_size) * cell_size

grid_cells = []
grid_id = 0
x = xmin_snap
while x < xmax_snap:
    y = ymin_snap
    while y < ymax_snap:
        cell = box(x, y, x + cell_size, y + cell_size)
        grid_cells.append({'grid_id': grid_id, 'geometry': cell})
        grid_id += 1
        y += cell_size
    x += cell_size

grid = gpd.GeoDataFrame(grid_cells, crs='EPSG:32651')
print(f'Total grid cells (bounding box): {len(grid)}')

# --- Keep only cells that intersect the boundary ---
grid = grid[grid.intersects(bnd_utm.unary_union)].copy()
grid = grid.reset_index(drop=True)
grid['grid_id'] = range(len(grid))

# --- Add centroid coordinates (in WGS84) ---
grid_wgs = grid.to_crs('EPSG:4326')
grid_wgs['lon'] = grid_wgs.geometry.centroid.x
grid_wgs['lat'] = grid_wgs.geometry.centroid.y

# --- Add area (fraction inside boundary) ---
grid_utm_clipped = gpd.overlay(grid, gpd.GeoDataFrame(geometry=[bnd_utm.unary_union], crs='EPSG:32651'))
area_inside = grid_utm_clipped.set_index('grid_id').geometry.area / (cell_size ** 2)
grid_wgs['frac_inside'] = grid_wgs['grid_id'].map(area_inside).fillna(0)

print(f'Grid cells intersecting boundary: {len(grid_wgs)}')
print(f'  Full cells (>95% inside): {(grid_wgs["frac_inside"] > 0.95).sum()}')
print(f'  Partial cells: {((grid_wgs["frac_inside"] > 0) & (grid_wgs["frac_inside"] <= 0.95)).sum()}')

# --- Save as shapefile (WGS84) ---
out_shp = os.path.join(out_dir, 'shanghai_grid_1km.shp')
grid_wgs.to_file(out_shp)
print(f'\nSaved: {out_shp}')
print(f'Columns: {list(grid_wgs.columns)}')
print(f'Sample:\n{grid_wgs[["grid_id", "lon", "lat", "frac_inside"]].head()}')

# --- Also save UTM version for spatial operations ---
out_shp_utm = os.path.join(out_dir, 'shanghai_grid_1km_utm.shp')
grid['lon'] = grid_wgs['lon'].values
grid['lat'] = grid_wgs['lat'].values
grid['frac_inside'] = grid_wgs['frac_inside'].values
grid.to_file(out_shp_utm)
print(f'Saved UTM version: {out_shp_utm}')
