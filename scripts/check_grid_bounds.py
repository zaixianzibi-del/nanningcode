# -*- coding: utf-8 -*-
import geopandas as gpd

BASE = r'E:\南宁市街区尺度绿色悖论'
grid_shp = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')

print("Grid shapefile info:")
print("  Total grids:", len(grid_shp))
print("  Bounds:", grid_shp.total_bounds)
print("  CRS:", grid_shp.crs)
print("\nFirst few rows:")
print(grid_shp.head())
