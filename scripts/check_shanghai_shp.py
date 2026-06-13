# -*- coding: utf-8 -*-
import geopandas as gpd
import os

boundary_dir = r'E:\南宁市街区尺度绿色悖论\data\boundary'

# Check 上海.shp
sh_path = os.path.join(boundary_dir, '上海.shp')
sh = gpd.read_file(sh_path)
print('=== 上海.shp ===')
print(f'CRS: {sh.crs}')
print(f'Rows: {len(sh)}')
print(f'Columns: {list(sh.columns)}')
print(sh.drop(columns='geometry').to_string())
print(f'Total area (km2): {sh.to_crs(epsg=32651).area.sum()/1e6:.1f}')
print()

# Check 上海主城区.shp
sh2_path = os.path.join(boundary_dir, '上海主城区.shp')
sh2 = gpd.read_file(sh2_path)
print('=== 上海主城区.shp ===')
print(f'CRS: {sh2.crs}')
print(f'Rows: {len(sh2)}')
print(f'Columns: {list(sh2.columns)}')
print(sh2.drop(columns='geometry').to_string())
print(f'Total area (km2): {sh2.to_crs(epsg=32651).area.sum()/1e6:.1f}')
print()

# Check 主城区.shp
sh3_path = os.path.join(boundary_dir, '主城区.shp')
sh3 = gpd.read_file(sh3_path)
print('=== 主城区.shp ===')
print(f'CRS: {sh3.crs}')
print(f'Rows: {len(sh3)}')
print(f'Columns: {list(sh3.columns)}')
print(sh3.drop(columns='geometry').to_string())
print(f'Total area (km2): {sh3.to_crs(epsg=32651).area.sum()/1e6:.1f}')
