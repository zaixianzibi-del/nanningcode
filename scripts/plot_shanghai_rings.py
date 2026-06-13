# -*- coding: utf-8 -*-
"""
Visualize Shanghai central urban area boundaries.
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
import os

boundary_dir = r'E:\南宁市街区尺度绿色悖论\data\boundary'
fig_dir = r'E:\南宁市街区尺度绿色悖论\data\figures'
os.makedirs(fig_dir, exist_ok=True)

# Load data
shanghai_full = gpd.read_file(os.path.join(boundary_dir, '上海.shp'))
districts = gpd.read_file(os.path.join(boundary_dir, '上海主城区.shp'))
outer_ring = gpd.read_file(os.path.join(boundary_dir, '上海外环以内_polygon.shp'))
central = gpd.read_file(os.path.join(boundary_dir, '上海中心城区_外环以内.shp'))
puxi_7 = gpd.read_file(os.path.join(boundary_dir, '上海浦西七区.shp'))
ring_line = gpd.read_file(os.path.join(boundary_dir, '上海外环线_S20.shp'))

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Left panel: All districts with outer ring overlay
ax = axes[0]
districts.plot(ax=ax, facecolor='lightyellow', edgecolor='gray', linewidth=0.5)
outer_ring.plot(ax=ax, facecolor='none', edgecolor='red', linewidth=2, linestyle='--', label='Outer Ring (S20)')
puxi_7.dissolve().plot(ax=ax, facecolor='lightblue', edgecolor='blue', linewidth=1.5, alpha=0.4, label='Puxi 7')

# Add district names
for idx, row in districts.iterrows():
    centroid = row.geometry.centroid
    ax.annotate(row['县名'], xy=(centroid.x, centroid.y), 
                fontsize=7, ha='center', va='center')

ax.set_title('上海市16区 + 外环线(S20)', fontsize=13)
ax.legend(loc='lower left', fontsize=9)
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')

# Right panel: Central city detail
ax = axes[1]
central.plot(ax=ax, column='县名', cmap='Set3', edgecolor='black', linewidth=0.8, legend=True,
             legend_kwds={'loc': 'lower left', 'fontsize': 7})
outer_ring.boundary.plot(ax=ax, color='red', linewidth=2, linestyle='--')

for idx, row in central.iterrows():
    centroid = row.geometry.centroid
    area = gpd.GeoDataFrame(geometry=[row.geometry], crs='EPSG:4326').to_crs(epsg=32651).area.iloc[0]/1e6
    ax.annotate(f"{row['县名']}\n{area:.0f}km²", xy=(centroid.x, centroid.y),
                fontsize=7, ha='center', va='center', weight='bold')

ax.set_title('上海中心城区(外环以内, ~670 km²)', fontsize=13)
ax.set_xlabel('Longitude')

plt.tight_layout()
out_fig = os.path.join(fig_dir, 'shanghai_central_area_boundaries.png')
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
print(f"Figure saved: {out_fig}")
plt.close()

# Print summary
print("\n=== 生成的 Shapefile 汇总 ===")
print(f"1. 上海浦西七区.shp          - 浦西7区(分区) ~288 km²")
print(f"2. 上海浦西七区_merged.shp    - 浦西7区(合并) ~288 km²")
print(f"3. 上海外环线_S20.shp         - S20外环高速线路")
print(f"4. 上海外环以内_polygon.shp   - 外环以内面域 ~670 km²")
print(f"5. 上海中心城区_外环以内.shp  - 外环以内(分区) ~670 km²")
print(f"6. 上海中心城区_外环以内_merged.shp - 外环以内(合并)")
