# -*- coding: utf-8 -*-
"""
Study Area Map for Nanning Green Paradox Research
Shows: Main urban area boundary, 1km grid, and spatial extent
"""
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# Set font for SCI journal
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 8
matplotlib.rcParams['axes.titlesize'] = 10
matplotlib.rcParams['axes.labelsize'] = 9
matplotlib.rcParams['xtick.labelsize'] = 8
matplotlib.rcParams['ytick.labelsize'] = 8
matplotlib.rcParams['legend.fontsize'] = 8

BASE = r'E:\南宁市街区尺度绿色悖论'

# ===========================================================
# 1. Load data
# ===========================================================
# Load boundary
boundary = gpd.read_file(f'{BASE}/data/boundary/主城区.shp')
print(f'Boundary CRS: {boundary.crs}')
print(f'Boundary bounds: {boundary.total_bounds}')

# Load grid
grid = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')
print(f'Grid CRS: {grid.crs}')
print(f'Grid shape: {grid.shape}')

# Load panel data to get grid IDs with data
panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
grid_ids_with_data = panel['grid_id'].unique()
print(f'Grids with data: {len(grid_ids_with_data)}')

# Filter grid to only grids with data
grid_with_data = grid[grid['grid_id'].isin(grid_ids_with_data)].copy()

# ===========================================================
# 2. Create figure
# ===========================================================
fig, ax = plt.subplots(1, 1, figsize=(3.5, 4.0), dpi=100)

# Plot base map (light gray background)
ax.set_facecolor('#f0f0f0')

# Plot all grids (light gray)
grid.plot(ax=ax, color='#e8e8e8', edgecolor='#cccccc', linewidth=0.1, alpha=0.5)

# Plot grids with data (colored by presence)
grid_with_data.plot(ax=ax, color='#4C72B0', edgecolor='#2c3e50', linewidth=0.15, alpha=0.7)

# Plot boundary
boundary.plot(ax=ax, facecolor='none', edgecolor='#d62728', linewidth=1.5, linestyle='-')

# ===========================================================
# 3. Formatting
# ===========================================================
ax.set_xlabel('Longitude (°E)', fontsize=9, fontweight='bold')
ax.set_ylabel('Latitude (°N)', fontsize=9, fontweight='bold')
ax.text(-0.15, 1.05, '(a)', transform=ax.transAxes,
        fontsize=11, fontweight='bold', verticalalignment='bottom')

# Add grid
ax.grid(True, alpha=0.2, linestyle=':', linewidth=0.5)

# Add scale bar (approximate for latitude ~22.5°N)
# 1 degree ≈ 111 km at equator, adjust for latitude
lat_center = (boundary.total_bounds[1] + boundary.total_bounds[3]) / 2
km_per_degree = 111 * np.cos(np.radians(lat_center))
scale_km = 5
scale_deg = scale_km / km_per_degree

# Add scale bar
scale_x = boundary.total_bounds[0] + (boundary.total_bounds[2] - boundary.total_bounds[0]) * 0.05
scale_y = boundary.total_bounds[1] + (boundary.total_bounds[3] - boundary.total_bounds[1]) * 0.05
ax.plot([scale_x, scale_x + scale_deg], [scale_y, scale_y], 'k-', linewidth=1.5)
ax.text(scale_x + scale_deg/2, scale_y - 0.01, f'{scale_km} km', 
        ha='center', va='top', fontsize=7)

# Add north arrow
arrow_x = boundary.total_bounds[2] - (boundary.total_bounds[2] - boundary.total_bounds[0]) * 0.1
arrow_y = boundary.total_bounds[3] - (boundary.total_bounds[3] - boundary.total_bounds[1]) * 0.1
arrow_size = (boundary.total_bounds[3] - boundary.total_bounds[1]) * 0.05
ax.arrow(arrow_x, arrow_y, 0, arrow_size, head_width=arrow_size*0.4, 
         head_length=arrow_size*0.3, fc='black', ec='black', linewidth=1)
ax.text(arrow_x, arrow_y + arrow_size + 0.01, 'N', ha='center', va='bottom', 
        fontsize=8, fontweight='bold')

# Set limits with some padding
bounds = boundary.total_bounds
padding = (bounds[2] - bounds[0]) * 0.05
ax.set_xlim(bounds[0] - padding, bounds[2] + padding)
ax.set_ylim(bounds[1] - padding, bounds[3] + padding)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#4C72B0', edgecolor='#2c3e50', label='Study Area (1 km grid)'),
    Patch(facecolor='#e8e8e8', edgecolor='#cccccc', label='Urban Extent'),
]
ax.legend(handles=legend_elements, loc='lower left', fontsize=8, framealpha=0.95)

plt.tight_layout(pad=0.5)

# Save figure
out_fig = f'{BASE}/data/figures/study_area_map'
plt.savefig(out_fig + '.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'\nFigure saved: {out_fig}.png')
