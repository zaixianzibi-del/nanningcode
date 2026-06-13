# -*- coding: utf-8 -*-
"""
Study Area Map - Simplified version
Left: Location indicator (China + Guangxi)
Right: Detailed Nanning map
"""
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 8

BASE = r'E:\南宁市街区尺度绿色悖论'
ADMIN_BASE = r'E:\全国省市县行政区划分shp数据\2024年省市县三级行政区划数据（审图号：GS（2024）0650号）\2024年省市县三级行政区划数据（审图号：GS（2024）0650号）_shp格式'

print('Loading provinces...')
provinces = gpd.read_file(f'{ADMIN_BASE}/省.shp')
print('Loading cities...')
cities = gpd.read_file(f'{ADMIN_BASE}/市.shp')
print('Loading Nanning boundary...')
nanning_boundary = gpd.read_file(f'{BASE}/data/boundary/主城区.shp')

print('Creating figure...')
fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(7.08, 4.5))

# ===========================================================
# LEFT: Location indicator
# ===========================================================
# Create inset axes for China map
ax_china = plt.axes([0.08, 0.55, 0.25, 0.35], fig=fig)
provinces.plot(ax=ax_china, color='#f5f5f5', edgecolor='#999999', linewidth=0.3)
guangxi = provinces[provinces['省名'] == '广西壮族自治区']
guangxi.plot(ax=ax_china, color='#ffb3b3', edgecolor='#d62728', linewidth=0.8)
ax_china.set_xlim(73, 135)
ax_china.set_ylim(18, 54)
ax_china.set_xticks([])
ax_china.set_yticks([])
ax_china.text(0.05, 0.95, '(a)', transform=ax_china.transAxes, fontsize=10, fontweight='bold', va='top')
ax_china.arrow(130, 50, 0, 2, head_width=1, head_length=0.5, fc='black', ec='black', linewidth=0.8)
ax_china.text(130, 52.5, 'N', ha='center', fontsize=7, fontweight='bold')

# Create inset axes for Guangxi map
ax_guangxi = plt.axes([0.08, 0.08, 0.25, 0.35], fig=fig)
provinces.plot(ax=ax_guangxi, color='#e8e8e8', edgecolor='#999999', linewidth=0.2, alpha=0.3)
guangxi.plot(ax=ax_guangxi, color='#f5f5f5', edgecolor='#cccccc', linewidth=0.4)
nanning_city = cities[cities['市名'] == '南宁市']
nanning_city.plot(ax=ax_guangxi, color='#ffb3b3', edgecolor='#d62728', linewidth=0.8)
ax_guangxi.set_xlim(104, 112)
ax_guangxi.set_ylim(20.5, 26.5)
ax_guangxi.set_xticks([])
ax_guangxi.set_yticks([])
ax_guangxi.text(0.05, 0.95, '(b)', transform=ax_guangxi.transAxes, fontsize=10, fontweight='bold', va='top')
ax_guangxi.arrow(111.5, 26, 0, 0.3, head_width=0.2, head_length=0.08, fc='black', ec='black', linewidth=0.8)
ax_guangxi.text(111.5, 26.4, 'N', ha='center', fontsize=7, fontweight='bold')

# ===========================================================
# RIGHT: Detailed Nanning map
# ===========================================================
ax_right.set_facecolor('#f5f5f5')

# Plot surrounding areas
guangxi.plot(ax=ax_right, color='#e8e8e8', edgecolor='#cccccc', linewidth=0.3, alpha=0.5)

# Plot Nanning boundary
nanning_boundary.plot(ax=ax_right, facecolor='#ffb3b3', edgecolor='#d62728', linewidth=2.0, alpha=0.8)
nanning_boundary.plot(ax=ax_right, facecolor='none', edgecolor='#d62728', linewidth=2.0)

bounds = nanning_boundary.total_bounds
padding = 0.1
ax_right.set_xlim(bounds[0] - padding, bounds[2] + padding)
ax_right.set_ylim(bounds[1] - padding, bounds[3] + padding)

ax_right.set_xlabel('Longitude (°E)', fontsize=8, fontweight='bold')
ax_right.set_ylabel('Latitude (°N)', fontsize=8, fontweight='bold')
ax_right.text(-0.08, 1.02, '(c)', transform=ax_right.transAxes, fontsize=10, fontweight='bold', va='bottom')
ax_right.grid(True, alpha=0.2, linestyle=':', linewidth=0.3)
ax_right.tick_params(labelsize=7)

# Add north arrow
arrow_x = bounds[2] - 0.08
arrow_y = bounds[3] - 0.08
arrow_size = 0.15
ax_right.arrow(arrow_x, arrow_y, 0, arrow_size, head_width=0.08, head_length=0.06, 
               fc='black', ec='black', linewidth=1, zorder=10)
ax_right.text(arrow_x, arrow_y + arrow_size + 0.05, 'N', ha='center', va='bottom', fontsize=8, fontweight='bold')

# Add scale bar
scale_x = bounds[0] + 0.1
scale_y = bounds[1] + 0.05
scale_km = 25
lat_center = (bounds[1] + bounds[3]) / 2
km_per_degree = 111 * np.cos(np.radians(lat_center))
scale_deg = scale_km / km_per_degree
ax_right.plot([scale_x, scale_x + scale_deg], [scale_y, scale_y], 'k-', linewidth=1.5)
ax_right.plot([scale_x, scale_x], [scale_y - 0.02, scale_y + 0.02], 'k-', linewidth=1)
ax_right.plot([scale_x + scale_deg, scale_x + scale_deg], [scale_y - 0.02, scale_y + 0.02], 'k-', linewidth=1)
ax_right.text(scale_x + scale_deg/2, scale_y - 0.05, f'{scale_km} km', ha='center', fontsize=7, fontweight='bold')

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#ffb3b3', edgecolor='#d62728', label='Study Area'),
    Patch(facecolor='#e8e8e8', edgecolor='#cccccc', label='Surrounding areas'),
]
ax_right.legend(handles=legend_elements, loc='lower left', fontsize=7, framealpha=0.95, edgecolor='black', fancybox=False)

plt.tight_layout()
print('Saving figure...')
out_fig = f'{BASE}/data/figures/study_area_map'
plt.savefig(out_fig + '.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Done! Saved: {out_fig}.png')
