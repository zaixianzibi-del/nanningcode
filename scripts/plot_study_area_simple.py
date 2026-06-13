# -*- coding: utf-8 -*-
"""
Simple Study Area Map - Geographic Location Indicator
Top: 3 small maps (China, Guangxi, Nanning)
Bottom: 1 large map (Nanning detail)
"""
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.patches import FancyArrowPatch
import warnings
warnings.filterwarnings('ignore')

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

print('Loading data...')
provinces = gpd.read_file(f'{ADMIN_BASE}/省.shp')
cities = gpd.read_file(f'{ADMIN_BASE}/市.shp')
nanning_boundary = gpd.read_file(f'{BASE}/data/boundary/主城区.shp')

print('Creating figure...')
fig = plt.figure(figsize=(7.08, 5.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.3], hspace=0.3, wspace=0.25)

# ===========================================================
# Top row: 3 small maps
# ===========================================================

# (a) China
ax_a = fig.add_subplot(gs[0, 0])
provinces.plot(ax=ax_a, color='#ffffcc', edgecolor='#999999', linewidth=0.4)
guangxi = provinces[provinces['省名'] == '广西壮族自治区']
guangxi.plot(ax=ax_a, color='#ffb3b3', edgecolor='#d62728', linewidth=1.0)
ax_a.set_xlim(73, 135)
ax_a.set_ylim(18, 54)
ax_a.set_xlabel('Longitude (°E)', fontsize=7, fontweight='bold')
ax_a.set_ylabel('Latitude (°N)', fontsize=7, fontweight='bold')
ax_a.set_title('(a) China', fontsize=9, fontweight='bold', pad=3)
ax_a.grid(True, alpha=0.15, linestyle=':', linewidth=0.3)
ax_a.tick_params(labelsize=6)

# (b) Guangxi
ax_b = fig.add_subplot(gs[1, 0])
provinces.plot(ax=ax_b, color='#e8e8e8', edgecolor='#999999', linewidth=0.2, alpha=0.3)
guangxi.plot(ax=ax_b, color='#ffffcc', edgecolor='#cccccc', linewidth=0.5)
nanning_city = cities[cities['市名'] == '南宁市']
nanning_city.plot(ax=ax_b, color='#ff6b6b', edgecolor='#d62728', linewidth=1.0)
ax_b.set_xlim(104, 112)
ax_b.set_ylim(20.5, 26.5)
ax_b.set_xlabel('Longitude (°E)', fontsize=7, fontweight='bold')
ax_b.set_ylabel('Latitude (°N)', fontsize=7, fontweight='bold')
ax_b.set_title('(b) Guangxi', fontsize=9, fontweight='bold', pad=3)
ax_b.grid(True, alpha=0.15, linestyle=':', linewidth=0.3)
ax_b.tick_params(labelsize=6)

# (c) Nanning (small)
ax_c = fig.add_subplot(gs[2, 0])
ax_c.set_facecolor('#e8f4f8')
nanning_boundary.plot(ax=ax_c, facecolor='#4C72B0', edgecolor='#d62728', linewidth=1.0, alpha=0.8)
bounds = nanning_boundary.total_bounds
padding = (bounds[2] - bounds[0]) * 0.1
ax_c.set_xlim(bounds[0] - padding, bounds[2] + padding)
ax_c.set_ylim(bounds[1] - padding, bounds[3] + padding)
ax_c.set_xlabel('Longitude (°E)', fontsize=7, fontweight='bold')
ax_c.set_ylabel('Latitude (°N)', fontsize=7, fontweight='bold')
ax_c.set_title('(c) Study Area', fontsize=9, fontweight='bold', pad=3)
ax_c.grid(True, alpha=0.15, linestyle=':', linewidth=0.3)
ax_c.tick_params(labelsize=6)

# ===========================================================
# Right: Large map (spanning all rows)
# ===========================================================
ax_d = fig.add_subplot(gs[:, 1])
ax_d.set_facecolor('#e8f4f8')

# Plot Nanning boundary
nanning_boundary.plot(ax=ax_d, facecolor='#4C72B0', edgecolor='#d62728', linewidth=2.0, alpha=0.85)
nanning_boundary.plot(ax=ax_d, facecolor='none', edgecolor='#d62728', linewidth=2.0)

# Add scale bar
lat_center = (bounds[1] + bounds[3]) / 2
km_per_degree = 111 * np.cos(np.radians(lat_center))
scale_km = 5
scale_deg = scale_km / km_per_degree
scale_x = bounds[0] + (bounds[2] - bounds[0]) * 0.08
scale_y = bounds[1] + (bounds[3] - bounds[1]) * 0.08
ax_d.plot([scale_x, scale_x + scale_deg], [scale_y, scale_y], 'k-', linewidth=2)
ax_d.plot([scale_x, scale_x], [scale_y - 0.008, scale_y + 0.008], 'k-', linewidth=1.5)
ax_d.plot([scale_x + scale_deg, scale_x + scale_deg], [scale_y - 0.008, scale_y + 0.008], 'k-', linewidth=1.5)
ax_d.text(scale_x + scale_deg/2, scale_y - 0.02, f'{scale_km} km', ha='center', va='top', fontsize=8, fontweight='bold')

# Add north arrow
arrow_x = bounds[2] - (bounds[2] - bounds[0]) * 0.12
arrow_y = bounds[3] - (bounds[3] - bounds[1]) * 0.12
arrow_size = (bounds[3] - bounds[1]) * 0.05
ax_d.arrow(arrow_x, arrow_y, 0, arrow_size, head_width=arrow_size*0.5, head_length=arrow_size*0.35, 
           fc='black', ec='black', linewidth=1.5, zorder=10)
ax_d.text(arrow_x, arrow_y + arrow_size + 0.02, 'N', ha='center', va='bottom', fontsize=10, fontweight='bold')

padding = (bounds[2] - bounds[0]) * 0.05
ax_d.set_xlim(bounds[0] - padding, bounds[2] + padding)
ax_d.set_ylim(bounds[1] - padding, bounds[3] + padding)
ax_d.set_xlabel('Longitude (°E)', fontsize=9, fontweight='bold')
ax_d.set_ylabel('Latitude (°N)', fontsize=9, fontweight='bold')
ax_d.text(-0.05, 1.02, '(d)', transform=ax_d.transAxes, fontsize=11, fontweight='bold', verticalalignment='bottom')
ax_d.grid(True, alpha=0.2, linestyle=':', linewidth=0.5)
ax_d.tick_params(labelsize=8)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#4C72B0', edgecolor='#d62728', label='Study Area')]
ax_d.legend(handles=legend_elements, loc='lower left', fontsize=8, framealpha=0.95, edgecolor='black', fancybox=False)

print('Saving figure...')
out_fig = f'{BASE}/data/figures/study_area_map'
plt.savefig(out_fig + '.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Done! Saved: {out_fig}.png')
