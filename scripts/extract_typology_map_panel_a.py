# -*- coding: utf-8 -*-
"""
Extract panel (a) from nanning_block_typology.png - Block Typology Classification map
Generate as a standalone figure
"""
import pandas as pd
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 9
matplotlib.rcParams['axes.titlesize'] = 11
matplotlib.rcParams['axes.labelsize'] = 10
matplotlib.rcParams['xtick.labelsize'] = 9
matplotlib.rcParams['ytick.labelsize'] = 9
matplotlib.rcParams['legend.fontsize'] = 9

# ===========================================================
# Load data
# ===========================================================
BASE = r'E:\南宁市街区尺度绿色悖论'
OUT = r'E:\南宁市街区尺度绿色悖论\data\figures'

# Load typology classification
typology = pd.read_csv(f'{BASE}/data/panel/nanning_grid_typology.csv')

# Load grid shapefile
grid_shp = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')

# Merge
grid_shp = grid_shp.merge(typology, on='grid_id', how='left')

# ===========================================================
# Create figure (a) - Block Typology Map
# ===========================================================
fig, ax = plt.subplots(figsize=(7.08, 6.5))

# Define colors for 4 typologies (numeric codes)
type_colors = {
    1: ('#2ca02c', 'Open Ventilated'),      # Green
    2: ('#1f77b4', 'Ventilated Dense'),     # Blue
    3: ('#ff7f0e', 'Blocked Sparse'),       # Orange
    4: ('#d62728', 'Compact Urban')         # Red
}

# Plot each typology using matplotlib patches
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection

for typology_id, (color, label) in type_colors.items():
    subset = grid_shp[grid_shp['typology'] == typology_id]
    
    for idx, row in subset.iterrows():
        if row.geometry.geom_type == 'Polygon':
            x, y = row.geometry.exterior.xy
            ax.fill(x, y, color=color, alpha=0.85, edgecolor='none')
        elif row.geometry.geom_type == 'MultiPolygon':
            for part in row.geometry.geoms:
                x, y = part.exterior.xy
                ax.fill(x, y, color=color, alpha=0.85, edgecolor='none')

# Create dummy patches for legend
from matplotlib.patches import Patch
legend_patches = [Patch(facecolor=color, label=label, alpha=0.85) 
                  for color, label in type_colors.values()]

# Styling
ax.set_aspect('equal')
ax.set_xlabel('Longitude', fontsize=10, fontweight='bold')
ax.set_ylabel('Latitude', fontsize=10, fontweight='bold')
ax.legend(handles=legend_patches, fontsize=9, loc='upper right', framealpha=0, title='Typology', title_fontsize=9)
ax.tick_params(labelsize=9)
ax.grid(alpha=0.2, linestyle=':', linewidth=0.5)

# Set proper axis limits based on shapefile bounds
bounds = grid_shp.total_bounds
ax.set_xlim(bounds[0], bounds[2])
ax.set_ylim(bounds[1], bounds[3])

plt.tight_layout()
fig.savefig(f'{OUT}/nanning_block_typology_panel_a.png', dpi=300, bbox_inches='tight')
fig.savefig(f'{OUT}/nanning_block_typology_panel_a.tif', dpi=300, bbox_inches='tight')
plt.close()

print('Saved: nanning_block_typology_panel_a.png')
print('Saved: nanning_block_typology_panel_a.tif')
