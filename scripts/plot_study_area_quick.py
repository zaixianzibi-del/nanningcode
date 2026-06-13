# -*- coding: utf-8 -*-
"""
Quick Study Area Map - No external admin data
Just use Nanning boundary
"""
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

print('Loading Nanning boundary...')
nanning_boundary = gpd.read_file(f'{BASE}/data/boundary/主城区.shp')

print('Creating figure...')
fig, ax = plt.subplots(1, 1, figsize=(5.0, 5.0))
ax.set_facecolor('#e8f4f8')

# Plot Nanning boundary
nanning_boundary.plot(ax=ax, facecolor='#4C72B0', edgecolor='#d62728', linewidth=2.0, alpha=0.85)
nanning_boundary.plot(ax=ax, facecolor='none', edgecolor='#d62728', linewidth=2.0)

bounds = nanning_boundary.total_bounds
padding = 0.1
ax.set_xlim(bounds[0] - padding, bounds[2] + padding)
ax.set_ylim(bounds[1] - padding, bounds[3] + padding)

ax.set_xlabel('Longitude (°E)', fontsize=9, fontweight='bold')
ax.set_ylabel('Latitude (°N)', fontsize=9, fontweight='bold')
ax.text(-0.08, 1.02, '(a)', transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom')
ax.grid(True, alpha=0.2, linestyle=':', linewidth=0.3)
ax.tick_params(labelsize=8)

# Add north arrow
arrow_x = bounds[2] - 0.08
arrow_y = bounds[3] - 0.08
arrow_size = 0.15
ax.arrow(arrow_x, arrow_y, 0, arrow_size, head_width=0.08, head_length=0.06, 
         fc='black', ec='black', linewidth=1, zorder=10)
ax.text(arrow_x, arrow_y + arrow_size + 0.05, 'N', ha='center', va='bottom', fontsize=9, fontweight='bold')

# Add scale bar
scale_x = bounds[0] + 0.1
scale_y = bounds[1] + 0.05
scale_km = 5
lat_center = (bounds[1] + bounds[3]) / 2
km_per_degree = 111 * np.cos(np.radians(lat_center))
scale_deg = scale_km / km_per_degree
ax.plot([scale_x, scale_x + scale_deg], [scale_y, scale_y], 'k-', linewidth=1.5)
ax.plot([scale_x, scale_x], [scale_y - 0.02, scale_y + 0.02], 'k-', linewidth=1)
ax.plot([scale_x + scale_deg, scale_x + scale_deg], [scale_y - 0.02, scale_y + 0.02], 'k-', linewidth=1)
ax.text(scale_x + scale_deg/2, scale_y - 0.05, f'{scale_km} km', ha='center', fontsize=8, fontweight='bold')

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#4C72B0', edgecolor='#d62728', label='Study Area')]
ax.legend(handles=legend_elements, loc='lower left', fontsize=8, framealpha=0.95, edgecolor='black', fancybox=False)

plt.tight_layout()
print('Saving figure...')
out_fig = f'{BASE}/data/figures/study_area_map'
plt.savefig(out_fig + '.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Done! Saved: {out_fig}.png')
