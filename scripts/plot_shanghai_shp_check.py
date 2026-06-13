# -*- coding: utf-8 -*-
"""
Visualize all generated Shanghai boundary shapefiles for verification.
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman']
matplotlib.rcParams['axes.unicode_minus'] = False
import os

boundary_dir = r'E:\南宁市街区尺度绿色悖论\data\boundary'
fig_dir = r'E:\南宁市街区尺度绿色悖论\data\figures'

# Load all layers
districts = gpd.read_file(os.path.join(boundary_dir, '上海主城区.shp'))
outer_ring_poly = gpd.read_file(os.path.join(boundary_dir, '上海外环以内_polygon.shp'))
central = gpd.read_file(os.path.join(boundary_dir, '上海中心城区_外环以内.shp'))
puxi7 = gpd.read_file(os.path.join(boundary_dir, '上海浦西七区.shp'))
ring_line = gpd.read_file(os.path.join(boundary_dir, '上海外环线_S20.shp'))

fig, axes = plt.subplots(1, 3, figsize=(20, 7))

# District name mapping (Chinese -> English)
name_en = {
    '黄浦区': 'Huangpu', '徐汇区': 'Xuhui', '长宁区': 'Changning',
    '静安区': "Jing'an", '普陀区': 'Putuo', '虹口区': 'Hongkou',
    '杨浦区': 'Yangpu', '浦东新区': 'Pudong', '闵行区': 'Minhang',
    '宝山区': 'Baoshan', '嘉定区': 'Jiading', '金山区': 'Jinshan',
    '松江区': 'Songjiang', '青浦区': 'Qingpu', '奉贤区': 'Fengxian',
    '崇明区': 'Chongming'
}

# ---- Panel 1: Full Shanghai with outer ring ----
ax = axes[0]
districts.plot(ax=ax, facecolor='#f5f5dc', edgecolor='gray', linewidth=0.5)
outer_ring_poly.boundary.plot(ax=ax, color='red', linewidth=2.5, linestyle='--')
ring_line.plot(ax=ax, color='darkred', linewidth=1, alpha=0.6)
for idx, row in districts.iterrows():
    c = row.geometry.centroid
    ax.annotate(name_en.get(row['县名'], row['县名']), xy=(c.x, c.y),
                fontsize=6.5, ha='center', va='center', color='#333')
ax.set_title('Shanghai 16 Districts + Outer Ring (S20)', fontsize=11, weight='bold')
ax.set_xlim(120.8, 122.1)
ax.set_ylim(30.65, 31.9)

# ---- Panel 2: Within Outer Ring ----
ax = axes[1]
central.plot(ax=ax, column='县名', cmap='Pastel1', edgecolor='black', linewidth=0.8)
outer_ring_poly.boundary.plot(ax=ax, color='red', linewidth=2, linestyle='--')
for idx, row in central.iterrows():
    c = row.geometry.centroid
    a = gpd.GeoDataFrame(geometry=[row.geometry], crs='EPSG:4326').to_crs(epsg=32651).area.iloc[0]/1e6
    ax.annotate('{}\n{:.0f} km$^2$'.format(name_en.get(row['县名'], row['县名']), a), xy=(c.x, c.y),
                fontsize=7, ha='center', va='center', weight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7, linewidth=0))
ax.set_title('Central City within Outer Ring (~670 km$^2$)', fontsize=11, weight='bold')

# ---- Panel 3: Puxi 7 Districts ----
ax = axes[2]
puxi7.plot(ax=ax, column='县名', cmap='Set3', edgecolor='black', linewidth=1)
for idx, row in puxi7.iterrows():
    c = row.geometry.centroid
    a = gpd.GeoDataFrame(geometry=[row.geometry], crs='EPSG:4326').to_crs(epsg=32651).area.iloc[0]/1e6
    ax.annotate('{}\n{:.0f} km$^2$'.format(name_en.get(row['县名'], row['县名']), a), xy=(c.x, c.y),
                fontsize=8, ha='center', va='center', weight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7, linewidth=0))
ax.set_title('Puxi 7 Districts (~288 km$^2$)', fontsize=11, weight='bold')

for ax in axes:
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_aspect('equal')

plt.tight_layout()
out_fig = os.path.join(fig_dir, 'shanghai_boundary_shp_check.png')
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
print(f"Saved: {out_fig}")
plt.close()
