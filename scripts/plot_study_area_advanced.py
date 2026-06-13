# -*- coding: utf-8 -*-
"""
Advanced Study Area Map for Nanning Green Paradox Research
High-level SCI journal style with location indicator and detailed map
"""
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch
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
ADMIN_BASE = r'E:\全国省市县行政区划分shp数据\2024年省市县三级行政区划数据（审图号：GS（2024）0650号）\2024年省市县三级行政区划数据（审图号：GS（2024）0650号）_shp格式'

# ===========================================================
# 1. Load data
# ===========================================================
print('Loading data...')

# Load national and provincial boundaries
provinces = gpd.read_file(f'{ADMIN_BASE}/省.shp')
cities = gpd.read_file(f'{ADMIN_BASE}/市.shp')

# Load Nanning boundary
nanning_boundary = gpd.read_file(f'{BASE}/data/boundary/主城区.shp')
print(f'Nanning boundary CRS: {nanning_boundary.crs}')
print(f'Nanning boundary bounds: {nanning_boundary.total_bounds}')

# Load grid
grid = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')
print(f'Grid CRS: {grid.crs}')

# Load panel data
panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
grid_ids_with_data = panel['grid_id'].unique()
grid_with_data = grid[grid['grid_id'].isin(grid_ids_with_data)].copy()
print(f'Grids with data: {len(grid_with_data)} / {len(grid)}')

# ===========================================================
# 2. Create figure with subplots
# ===========================================================
fig = plt.figure(figsize=(7.08, 5.0))

# Create grid spec for custom layout
gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.8], wspace=0.3)
ax_location = fig.add_subplot(gs[0, 0])
ax_detail = fig.add_subplot(gs[0, 1])

# ===========================================================
# Panel (a): Location indicator map
# ===========================================================
print('Drawing location indicator map...')

# Plot China provinces (light background)
provinces.plot(ax=ax_location, color='#f5f5f5', edgecolor='#999999', linewidth=0.3)

# Highlight Guangxi
guangxi = provinces[provinces['省名'] == '广西壮族自治区']
if len(guangxi) > 0:
    guangxi.plot(ax=ax_location, color='#ffffcc', edgecolor='#ff6b6b', linewidth=1.0)

# Highlight Nanning city
nanning_city = cities[cities['市名'] == '南宁市']
if len(nanning_city) > 0:
    nanning_city.plot(ax=ax_location, color='#ff6b6b', edgecolor='#d62728', linewidth=1.5, alpha=0.7)

# Add rectangle to indicate detailed map area
nanning_bounds = nanning_boundary.total_bounds
rect = FancyBboxPatch(
    (nanning_bounds[0], nanning_bounds[1]),
    nanning_bounds[2] - nanning_bounds[0],
    nanning_bounds[3] - nanning_bounds[1],
    boxstyle="round,pad=0.01",
    linewidth=2, edgecolor='#d62728', facecolor='none', linestyle='--'
)
ax_location.add_patch(rect)

ax_location.set_xlim(100, 115)
ax_location.set_ylim(18, 26)
ax_location.set_xlabel('Longitude (°E)', fontsize=8, fontweight='bold')
ax_location.set_ylabel('Latitude (°N)', fontsize=8, fontweight='bold')
ax_location.text(-0.15, 1.05, '(a)', transform=ax_location.transAxes,
                 fontsize=11, fontweight='bold', verticalalignment='bottom')
ax_location.grid(True, alpha=0.2, linestyle=':', linewidth=0.5)
ax_location.set_title('Location', fontsize=9, fontweight='bold', pad=5)

# ===========================================================
# Panel (b): Detailed study area map
# ===========================================================
print('Drawing detailed study area map...')

# Set background
ax_detail.set_facecolor('#e8f4f8')

# Plot all grids (light background)
grid.plot(ax=ax_detail, color='#d0e8f2', edgecolor='#a0c8e8', linewidth=0.08, alpha=0.6)

# Plot grids with data (main study area)
grid_with_data.plot(ax=ax_detail, color='#4C72B0', edgecolor='#2c3e50', linewidth=0.15, alpha=0.8)

# Plot boundary
nanning_boundary.plot(ax=ax_detail, facecolor='none', edgecolor='#d62728', linewidth=1.8, linestyle='-')

# Add scale bar
bounds = nanning_boundary.total_bounds
lat_center = (bounds[1] + bounds[3]) / 2
km_per_degree = 111 * np.cos(np.radians(lat_center))
scale_km = 5
scale_deg = scale_km / km_per_degree

scale_x = bounds[0] + (bounds[2] - bounds[0]) * 0.08
scale_y = bounds[1] + (bounds[3] - bounds[1]) * 0.08
ax_detail.plot([scale_x, scale_x + scale_deg], [scale_y, scale_y], 'k-', linewidth=2)
ax_detail.plot([scale_x, scale_x], [scale_y - 0.005, scale_y + 0.005], 'k-', linewidth=1.5)
ax_detail.plot([scale_x + scale_deg, scale_x + scale_deg], [scale_y - 0.005, scale_y + 0.005], 'k-', linewidth=1.5)
ax_detail.text(scale_x + scale_deg/2, scale_y - 0.015, f'{scale_km} km', 
               ha='center', va='top', fontsize=7, fontweight='bold')

# Add north arrow
arrow_x = bounds[2] - (bounds[2] - bounds[0]) * 0.12
arrow_y = bounds[3] - (bounds[3] - bounds[1]) * 0.12
arrow_size = (bounds[3] - bounds[1]) * 0.04
ax_detail.arrow(arrow_x, arrow_y, 0, arrow_size, head_width=arrow_size*0.5, 
                head_length=arrow_size*0.35, fc='black', ec='black', linewidth=1.5, zorder=10)
ax_detail.text(arrow_x, arrow_y + arrow_size + 0.015, 'N', ha='center', va='bottom', 
               fontsize=9, fontweight='bold')

# Formatting
ax_detail.set_xlabel('Longitude (°E)', fontsize=8, fontweight='bold')
ax_detail.set_ylabel('Latitude (°N)', fontsize=8, fontweight='bold')
ax_detail.text(-0.08, 1.05, '(b)', transform=ax_detail.transAxes,
               fontsize=11, fontweight='bold', verticalalignment='bottom')
ax_detail.grid(True, alpha=0.2, linestyle=':', linewidth=0.5)
ax_detail.set_title('Study Area', fontsize=9, fontweight='bold', pad=5)

# Set limits with padding
padding = (bounds[2] - bounds[0]) * 0.05
ax_detail.set_xlim(bounds[0] - padding, bounds[2] + padding)
ax_detail.set_ylim(bounds[1] - padding, bounds[3] + padding)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#4C72B0', edgecolor='#2c3e50', label='Study Area (1 km grid)'),
    Patch(facecolor='#d0e8f2', edgecolor='#a0c8e8', label='Urban Extent'),
]
ax_detail.legend(handles=legend_elements, loc='lower left', fontsize=7, 
                 framealpha=0.95, edgecolor='black', fancybox=False)

# ===========================================================
# 3. Save figure
# ===========================================================
plt.tight_layout()
out_fig = f'{BASE}/data/figures/study_area_map_advanced'
plt.savefig(out_fig + '.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f'\nFigure saved: {out_fig}.png')
print('Done!')
