# -*- coding: utf-8 -*-
"""
Advanced Study Area Map for Nanning Green Paradox Research
Multi-level geographic location indicator following SCI journal standards
Layout: Top row (3 small maps) + Bottom (1 large detailed map)
"""
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.patches import ConnectionPatch
import warnings
warnings.filterwarnings('ignore')

# Set font for SCI journal
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 8
matplotlib.rcParams['axes.titlesize'] = 10
matplotlib.rcParams['axes.labelsize'] = 9
matplotlib.rcParams['xtick.labelsize'] = 7
matplotlib.rcParams['ytick.labelsize'] = 7
matplotlib.rcParams['legend.fontsize'] = 7

BASE = r'E:\南宁市街区尺度绿色悖论'
ADMIN_BASE = r'E:\全国省市县行政区划分shp数据\2024年省市县三级行政区划数据（审图号：GS（2024）0650号）\2024年省市县三级行政区划数据（审图号：GS（2024）0650号）_shp格式'

# ===========================================================
# 1. Load data
# ===========================================================
print('Loading data...')

# Load administrative boundaries
provinces = gpd.read_file(f'{ADMIN_BASE}/省.shp')
cities = gpd.read_file(f'{ADMIN_BASE}/市.shp')

# Load Nanning boundary
nanning_boundary = gpd.read_file(f'{BASE}/data/boundary/主城区.shp')

# Load grid
grid = gpd.read_file(f'{BASE}/data/grid/nanning_grid_1km.shp')

# Load panel data
panel = pd.read_csv(f'{BASE}/data/panel/nanning_gridhour_panel_downscaled.csv')
grid_ids_with_data = panel['grid_id'].unique()
grid_with_data = grid[grid['grid_id'].isin(grid_ids_with_data)].copy()

print(f'Data loaded. Grids with data: {len(grid_with_data)} / {len(grid)}')

# ===========================================================
# 2. Create figure with custom layout
# ===========================================================
fig = plt.figure(figsize=(7.08, 9.5))

# Create grid spec: top row (3 small maps) + bottom (1 large map)
gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 2.5], hspace=0.35, wspace=0.4)

# Top row: 3 location indicator maps
ax_china = fig.add_subplot(gs[0, 0])
ax_guangxi = fig.add_subplot(gs[0, 1])
ax_nanning_small = fig.add_subplot(gs[0, 2])

# Bottom: 1 large detailed map (spanning all 3 columns)
ax_detail = fig.add_subplot(gs[1, :])

# ===========================================================
# Panel (a): China map with Guangxi highlighted
# ===========================================================
print('Drawing China map...')
ax_china.set_facecolor('#f9f9f9')

# Plot all provinces (light gray)
provinces.plot(ax=ax_china, color='#ffffcc', edgecolor='#cccccc', linewidth=0.3)

# Highlight Guangxi
guangxi = provinces[provinces['省名'] == '广西壮族自治区']
if len(guangxi) > 0:
    guangxi.plot(ax=ax_china, color='#ffb3b3', edgecolor='#d62728', linewidth=1.2)

ax_china.set_xlim(73, 135)
ax_china.set_ylim(18, 54)
ax_china.set_xlabel('Longitude (°E)', fontsize=7, fontweight='bold')
ax_china.set_ylabel('Latitude (°N)', fontsize=7, fontweight='bold')
ax_china.set_title('(a) China', fontsize=9, fontweight='bold', pad=3)
ax_china.grid(True, alpha=0.15, linestyle=':', linewidth=0.3)

# Add scale bar for China
ax_china.text(73, 19, '0  600 km', fontsize=6, ha='left')

# ===========================================================
# Panel (b): Guangxi map with Nanning highlighted
# ===========================================================
print('Drawing Guangxi map...')
ax_guangxi.set_facecolor('#f0f8ff')

# Plot all provinces (background)
provinces.plot(ax=ax_guangxi, color='#e8e8e8', edgecolor='#999999', linewidth=0.2, alpha=0.3)

# Plot Guangxi
guangxi.plot(ax=ax_guangxi, color='#ffffcc', edgecolor='#cccccc', linewidth=0.5)

# Highlight Nanning city
nanning_city = cities[cities['市名'] == '南宁市']
if len(nanning_city) > 0:
    nanning_city.plot(ax=ax_guangxi, color='#ff6b6b', edgecolor='#d62728', linewidth=1.2)

ax_guangxi.set_xlim(104, 112)
ax_guangxi.set_ylim(20.5, 26.5)
ax_guangxi.set_xlabel('Longitude (°E)', fontsize=7, fontweight='bold')
ax_guangxi.set_ylabel('Latitude (°N)', fontsize=7, fontweight='bold')
ax_guangxi.set_title('(b) Guangxi', fontsize=9, fontweight='bold', pad=3)
ax_guangxi.grid(True, alpha=0.15, linestyle=':', linewidth=0.3)

# Add scale bar
ax_guangxi.text(104, 20.8, '0  200 km', fontsize=6, ha='left')

# ===========================================================
# Panel (c): Nanning city map (small version)
# ===========================================================
print('Drawing Nanning city map (small)...')
ax_nanning_small.set_facecolor('#e8f4f8')

# Plot grid
grid.plot(ax=ax_nanning_small, color='#d0e8f2', edgecolor='#a0c8e8', linewidth=0.05, alpha=0.5)
grid_with_data.plot(ax=ax_nanning_small, color='#4C72B0', edgecolor='#2c3e50', linewidth=0.08, alpha=0.8)

# Plot boundary
nanning_boundary.plot(ax=ax_nanning_small, facecolor='none', edgecolor='#d62728', linewidth=1.0)

bounds = nanning_boundary.total_bounds
padding = (bounds[2] - bounds[0]) * 0.08
ax_nanning_small.set_xlim(bounds[0] - padding, bounds[2] + padding)
ax_nanning_small.set_ylim(bounds[1] - padding, bounds[3] + padding)

ax_nanning_small.set_xlabel('Longitude (°E)', fontsize=7, fontweight='bold')
ax_nanning_small.set_ylabel('Latitude (°N)', fontsize=7, fontweight='bold')
ax_nanning_small.set_title('(c) Study Area', fontsize=9, fontweight='bold', pad=3)
ax_nanning_small.grid(True, alpha=0.15, linestyle=':', linewidth=0.3)

# Add scale bar
lat_center = (bounds[1] + bounds[3]) / 2
km_per_degree = 111 * np.cos(np.radians(lat_center))
scale_km = 3
scale_deg = scale_km / km_per_degree
scale_x = bounds[0] + (bounds[2] - bounds[0]) * 0.1
scale_y = bounds[1] + (bounds[3] - bounds[1]) * 0.1
ax_nanning_small.plot([scale_x, scale_x + scale_deg], [scale_y, scale_y], 'k-', linewidth=1)
ax_nanning_small.text(scale_x + scale_deg/2, scale_y - 0.008, f'{scale_km} km', 
                      ha='center', va='top', fontsize=6)

# ===========================================================
# Panel (d): Large detailed map with roads and grid
# ===========================================================
print('Drawing detailed study area map...')
ax_detail.set_facecolor('#e8f4f8')

# Create a rasterized version of the grid to avoid memory issues
# Plot boundary as filled polygon first
nanning_boundary.plot(ax=ax_detail, facecolor='#4C72B0', edgecolor='#d62728', linewidth=2.0, linestyle='-', alpha=0.85)

# Plot boundary outline
nanning_boundary.plot(ax=ax_detail, facecolor='none', edgecolor='#d62728', linewidth=2.0, linestyle='-')

# Add scale bar (large)
scale_x = bounds[0] + (bounds[2] - bounds[0]) * 0.08
scale_y = bounds[1] + (bounds[3] - bounds[1]) * 0.08
scale_km = 5
scale_deg = scale_km / km_per_degree
ax_detail.plot([scale_x, scale_x + scale_deg], [scale_y, scale_y], 'k-', linewidth=2)
ax_detail.plot([scale_x, scale_x], [scale_y - 0.008, scale_y + 0.008], 'k-', linewidth=1.5)
ax_detail.plot([scale_x + scale_deg, scale_x + scale_deg], [scale_y - 0.008, scale_y + 0.008], 'k-', linewidth=1.5)
ax_detail.text(scale_x + scale_deg/2, scale_y - 0.02, f'{scale_km} km', 
               ha='center', va='top', fontsize=8, fontweight='bold')

# Add north arrow
arrow_x = bounds[2] - (bounds[2] - bounds[0]) * 0.12
arrow_y = bounds[3] - (bounds[3] - bounds[1]) * 0.12
arrow_size = (bounds[3] - bounds[1]) * 0.05
ax_detail.arrow(arrow_x, arrow_y, 0, arrow_size, head_width=arrow_size*0.5, 
                head_length=arrow_size*0.35, fc='black', ec='black', linewidth=1.5, zorder=10)
ax_detail.text(arrow_x, arrow_y + arrow_size + 0.02, 'N', ha='center', va='bottom', 
               fontsize=10, fontweight='bold')

# Formatting
padding = (bounds[2] - bounds[0]) * 0.05
ax_detail.set_xlim(bounds[0] - padding, bounds[2] + padding)
ax_detail.set_ylim(bounds[1] - padding, bounds[3] + padding)

ax_detail.set_xlabel('Longitude (°E)', fontsize=9, fontweight='bold')
ax_detail.set_ylabel('Latitude (°N)', fontsize=9, fontweight='bold')
ax_detail.text(-0.05, 1.02, '(d)', transform=ax_detail.transAxes,
               fontsize=11, fontweight='bold', verticalalignment='bottom')
ax_detail.grid(True, alpha=0.2, linestyle=':', linewidth=0.5)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#4C72B0', edgecolor='#2c3e50', label='Study Area (1 km grid)'),
    Patch(facecolor='#d0e8f2', edgecolor='#a0c8e8', label='Urban Extent'),
]
ax_detail.legend(handles=legend_elements, loc='lower left', fontsize=8, 
                 framealpha=0.95, edgecolor='black', fancybox=False)

# ===========================================================
# 3. Add connecting arrows between maps
# ===========================================================
# Arrow from China to Guangxi
arrow1 = FancyArrowPatch((130, 24), (112, 24), 
                        arrowstyle='->', mutation_scale=15, 
                        linewidth=1.2, color='#d62728', linestyle='--',
                        transform=fig.transFigure, figure=fig)
fig.patches.append(arrow1)

# Arrow from Guangxi to Nanning small
arrow2 = FancyArrowPatch((111.5, 23.5), (108.5, 23), 
                        arrowstyle='->', mutation_scale=15, 
                        linewidth=1.2, color='#d62728', linestyle='--',
                        transform=fig.transFigure, figure=fig)
fig.patches.append(arrow2)

# ===========================================================
# 4. Save figure
# ===========================================================
plt.tight_layout()
out_fig = f'{BASE}/data/figures/study_area_map_final'
plt.savefig(out_fig + '.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f'\nFigure saved: {out_fig}.png')
print('Done!')
