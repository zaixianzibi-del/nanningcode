# -*- coding: utf-8 -*-
"""
Nanning Study Area Location Map - No geopandas version
Uses matplotlib and shapefile reading directly
"""
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.patches import Rectangle, Patch, Polygon
import warnings
import struct
import os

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

# Simple shapefile reader for basic geometry
def read_shapefile_bounds(shp_path):
    """Read shapefile bounds without geopandas"""
    dbf_path = shp_path.replace('.shp', '.dbf')
    shx_path = shp_path.replace('.shp', '.shx')
    
    bounds_list = []
    try:
        with open(shp_path, 'rb') as f:
            # Read header
            f.seek(100)
            while True:
                data = f.read(4)
                if len(data) < 4:
                    break
                record_num = struct.unpack('>i', data)[0]
                content_length = struct.unpack('>i', f.read(4))[0]
                shape_type = struct.unpack('<i', f.read(4))[0]
                
                if shape_type == 5:  # Polygon
                    xmin = struct.unpack('<d', f.read(8))[0]
                    ymin = struct.unpack('<d', f.read(8))[0]
                    xmax = struct.unpack('<d', f.read(8))[0]
                    ymax = struct.unpack('<d', f.read(8))[0]
                    bounds_list.append((xmin, ymin, xmax, ymax))
                    f.seek(f.tell() + (content_length - 18) * 2)
                else:
                    f.seek(f.tell() + (content_length - 2) * 2)
    except:
        pass
    
    if bounds_list:
        all_x = [b[0] for b in bounds_list] + [b[2] for b in bounds_list]
        all_y = [b[1] for b in bounds_list] + [b[3] for b in bounds_list]
        return (min(all_x), min(all_y), max(all_x), max(all_y))
    return None

print('Loading data...')

# Create figure
fig = plt.figure(figsize=(7.08, 4.8))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.35], height_ratios=[1.0, 1.0],
                      hspace=0.3, wspace=0.28)

# ===========================================================
# Panel (a): China overview (simplified - just rectangles)
# ===========================================================
ax_a = fig.add_subplot(gs[0, 0])
ax_a.set_xlim(73, 135)
ax_a.set_ylim(18, 54)

# Draw China background
ax_a.add_patch(Rectangle((73, 18), 62, 36, facecolor='#f5f5f5', edgecolor='#999999', linewidth=0.3))

# Guangxi (approximate bounds: 104-112E, 20.5-26.5N)
ax_a.add_patch(Rectangle((104, 20.5), 8, 6, facecolor='#ffb3b3', edgecolor='#d62728', linewidth=0.8))

# Study area indicator (Nanning: ~108E, 22.8N)
study_rect = Rectangle((107.5, 22.3), 1, 1, fill=False, edgecolor='#d62728', linewidth=1.2, linestyle='--')
ax_a.add_patch(study_rect)
ax_a.text(107.5, 23.5, 'Study Area', fontsize=7.5, fontweight='bold', color='#d62728')

ax_a.arrow(130, 50, 0, 2.2, head_width=1.2, head_length=0.6, fc='black', ec='black', linewidth=0.8)
ax_a.text(130, 52.7, 'N', ha='center', fontsize=7, fontweight='bold')
ax_a.grid(True, alpha=0.2, linestyle=':', linewidth=0.4)
ax_a.set_xlabel('Longitude (°E)', fontsize=7, fontweight='bold')
ax_a.set_ylabel('Latitude (°N)', fontsize=7, fontweight='bold')
ax_a.set_title('China', fontsize=9, fontweight='bold', pad=4)
ax_a.text(0.02, 1.03, '(a)', transform=ax_a.transAxes, fontsize=10, fontweight='bold')

# ===========================================================
# Panel (b): Guangxi zoom-in
# ===========================================================
ax_b = fig.add_subplot(gs[1, 0])
ax_b.set_xlim(104, 112)
ax_b.set_ylim(20.5, 26.5)

# Background (other provinces)
ax_b.add_patch(Rectangle((104, 20.5), 8, 6, facecolor='#f5f5f5', edgecolor='#cccccc', linewidth=0.4))

# Nanning city (approximate)
ax_b.add_patch(Rectangle((107.5, 22.3), 1, 1, facecolor='#ffb3b3', edgecolor='#d62728', linewidth=0.8))
ax_b.text(104.3, 21.1, 'Nanning', fontsize=7.5, fontweight='bold', color='#d62728')

# Nanning city box
nn_rect = Rectangle((107.4, 22.2), 1.2, 1.2, fill=False, edgecolor='#d62728', linewidth=1.2, linestyle='--')
ax_b.add_patch(nn_rect)

ax_b.arrow(111.5, 26, 0, 0.3, head_width=0.2, head_length=0.08, fc='black', ec='black', linewidth=0.8)
ax_b.text(111.5, 26.4, 'N', ha='center', fontsize=7, fontweight='bold')
ax_b.plot([104, 104.5], [20.6, 20.6], 'k-', linewidth=1.5)
ax_b.text(104.25, 20.5, '100 km', ha='center', fontsize=6)
ax_b.grid(True, alpha=0.2, linestyle=':', linewidth=0.4)
ax_b.set_xlabel('Longitude (°E)', fontsize=7, fontweight='bold')
ax_b.set_ylabel('Latitude (°N)', fontsize=7, fontweight='bold')
ax_b.set_title('Guangxi', fontsize=9, fontweight='bold', pad=4)
ax_b.text(0.02, 1.03, '(b)', transform=ax_b.transAxes, fontsize=10, fontweight='bold')

# ===========================================================
# Panel (c): Nanning detailed map
# ===========================================================
ax_c = fig.add_subplot(gs[:, 1])
ax_c.set_facecolor('#f5f5f5')

# Approximate Nanning bounds (107.5-108.5E, 22.3-23.3N)
bounds = (107.5, 22.3, 108.5, 23.3)

# Background (surrounding areas)
ax_c.add_patch(Rectangle((bounds[0]-0.2, bounds[1]-0.2), bounds[2]-bounds[0]+0.4, bounds[3]-bounds[1]+0.4,
                         facecolor='#e8e8e8', edgecolor='#cccccc', linewidth=0.3, alpha=0.5))

# Urban districts (approximate)
urban_districts = [
    ('Qingxiu', (107.6, 22.5), 0.2, 0.25),
    ('Xingning', (107.8, 22.6), 0.18, 0.2),
    ('Jiangnan', (107.7, 22.4), 0.15, 0.18),
    ('Xixiangtang', (107.9, 22.5), 0.2, 0.22),
    ('Yongning', (108.0, 22.4), 0.18, 0.2),
    ('Liangqing', (108.1, 22.5), 0.16, 0.18),
]

for name, (cx, cy), w, h in urban_districts:
    ax_c.add_patch(Rectangle((cx-w/2, cy-h/2), w, h, facecolor='#ffb3b3', edgecolor='#333333', linewidth=0.5, alpha=0.9))
    ax_c.text(cx, cy, name, fontsize=6.3, ha='center', va='center', fontweight='bold', color='#1f2a44')

# Rural counties (approximate)
rural_counties = [
    ('Wuming', (107.6, 23.0), 0.25, 0.2),
    ("Long'an", (107.8, 23.1), 0.2, 0.22),
    ('Mashan', (108.2, 23.0), 0.18, 0.2),
    ('Shanglin', (108.3, 22.8), 0.2, 0.22),
    ('Binyang', (108.4, 22.6), 0.22, 0.25),
    ('Hengzhou', (108.2, 22.4), 0.2, 0.2),
]

for name, (cx, cy), w, h in rural_counties:
    ax_c.add_patch(Rectangle((cx-w/2, cy-h/2), w, h, facecolor='#b3d9ff', edgecolor='#333333', linewidth=0.5, alpha=0.9))
    ax_c.text(cx, cy, name, fontsize=6.3, ha='center', va='center', fontweight='bold', color='#1f2a44')

# Study area boundary (red outline)
ax_c.add_patch(Rectangle((bounds[0], bounds[1]), bounds[2]-bounds[0], bounds[3]-bounds[1],
                         facecolor='none', edgecolor='#d62728', linewidth=2.0))

# North arrow
arrow_x = bounds[2] - 0.08
arrow_y = bounds[3] - 0.08
arrow_size = 0.15
ax_c.arrow(arrow_x, arrow_y, 0, arrow_size, head_width=0.08, head_length=0.06,
           fc='black', ec='black', linewidth=1, zorder=10)
ax_c.text(arrow_x, arrow_y + arrow_size + 0.05, 'N', ha='center', va='bottom', fontsize=8, fontweight='bold')

# Scale bar
scale_x = bounds[0] + 0.1
scale_y = bounds[1] + 0.05
scale_km = 25
lat_center = (bounds[1] + bounds[3]) / 2
km_per_degree = 111 * np.cos(np.radians(lat_center))
scale_deg = scale_km / km_per_degree
ax_c.plot([scale_x, scale_x + scale_deg], [scale_y, scale_y], 'k-', linewidth=1.5)
ax_c.plot([scale_x, scale_x], [scale_y - 0.02, scale_y + 0.02], 'k-', linewidth=1)
ax_c.plot([scale_x + scale_deg, scale_x + scale_deg], [scale_y - 0.02, scale_y + 0.02], 'k-', linewidth=1)
ax_c.text(scale_x + scale_deg / 2.0, scale_y - 0.05, '{} km'.format(scale_km),
          ha='center', fontsize=7, fontweight='bold')

# Legend
legend_elements = [
    Patch(facecolor='#ffb3b3', edgecolor='#333333', label='Urban districts'),
    Patch(facecolor='#b3d9ff', edgecolor='#333333', label='Surrounding counties'),
    Patch(facecolor='none', edgecolor='#d62728', linewidth=1.5, label='Study area boundary')
]
ax_c.legend(handles=legend_elements, loc='lower left', fontsize=7, framealpha=0.95,
            edgecolor='black', fancybox=False)

ax_c.set_xlim(bounds[0] - 0.08, bounds[2] + 0.08)
ax_c.set_ylim(bounds[1] - 0.08, bounds[3] + 0.08)
ax_c.set_xlabel('Longitude (°E)', fontsize=8, fontweight='bold')
ax_c.set_ylabel('Latitude (°N)', fontsize=8, fontweight='bold')
ax_c.grid(True, alpha=0.2, linestyle=':', linewidth=0.3)
ax_c.tick_params(labelsize=7)
ax_c.set_title('Nanning Metropolitan Area', fontsize=10, fontweight='bold', pad=6)
ax_c.text(-0.05, 1.02, '(c)', transform=ax_c.transAxes, fontsize=10, fontweight='bold')

# Save figure
print('Saving figure...')
out_fig = f'{BASE}/data/figures/study_area_map'
for ext in ('png', 'tif'):
    plt.savefig(out_fig + f'.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    print(f'Saved: {out_fig}.{ext}')

plt.close()
print('Done!')
