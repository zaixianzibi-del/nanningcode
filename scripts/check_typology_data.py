# -*- coding: utf-8 -*-
import pandas as pd
import geopandas as gpd

BASE = r'E:\南宁市街区尺度绿色悖论'

# Load typology
typology = pd.read_csv(f'{BASE}/data/panel/nanning_grid_typology.csv')
print("Typology data:")
print("  Shape:", typology.shape)
print("  Columns:", typology.columns.tolist())
print("  Unique typologies:", typology['typology'].unique())
print("  Value counts:")
print(typology['typology'].value_counts())

# Load grid
grid_shp = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')
print("\nGrid shapefile:")
print("  Shape:", grid_shp.shape)
print("  Columns:", grid_shp.columns.tolist())

# Merge
merged = grid_shp.merge(typology, on='grid_id', how='left')
print("\nMerged data:")
print("  Shape:", merged.shape)
print("  Missing typology:", merged['typology'].isna().sum())
print("  Sample:")
print(merged[['grid_id', 'typology']].head(10))
