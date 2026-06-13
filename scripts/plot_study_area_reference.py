# -*- coding: utf-8 -*-
"""
Nanning Study Area Location Map
Layout mirrors reference figure: (a) China, (b) Guangxi, (c) Nanning urban core with counties.
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib import patheffects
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
counties = gpd.read_file(f'{ADMIN_BASE}/县.shp')
nanning_boundary = gpd.read_file(f'{BASE}/data/boundary/主城区.shp')

print('Creating figure...')
fig = plt.figure(figsize=(7.08, 5.0))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.35], height_ratios=[1.0, 1.0],
                      hspace=0.35, wspace=0.28)

# ===========================================================
# Panel (a): China overview
# ===========================================================
ax_a = fig.add_subplot(gs[0, 0])
ax_a.set_facecolor('#f6f4eb')
# Plot all provinces first
other_provinces = provinces[provinces['省名'] != '广西壮族自治区']
other_provinces.plot(ax=ax_a, color='#efede5', edgecolor='#c2bfb6', linewidth=0.35)
# Then plot Guangxi on top with color
guangxi = provinces[provinces['省名'] == '广西壮族自治区']
guangxi.plot(ax=ax_a, color='#f7c1b5', edgecolor='#b9413b', linewidth=1.1, zorder=10)
ax_a.set_xlim(73, 135)
ax_a.set_ylim(18, 54)
ax_a.set_xticks([80, 100, 120])
ax_a.set_xticklabels(['80°E', '100°E', '120°E'], fontsize=6)
ax_a.set_yticks([20, 30, 40, 50])
ax_a.set_yticklabels(['20°N', '30°N', '40°N', '50°N'], fontsize=6)
ax_a.grid(True, alpha=0.12, linestyle=':', linewidth=0.35)
ax_a.set_xlabel('Longitude (°E)', fontsize=7, fontweight='bold')
ax_a.set_ylabel('Latitude (°N)', fontsize=7, fontweight='bold')
ax_a.set_title('China', fontsize=9, fontweight='bold', pad=4)
ax_a.text(0.02, 1.05, '(a)', transform=ax_a.transAxes, fontsize=10, fontweight='bold')

# ===========================================================
# Panel (b): Guangxi zoom-in
# ===========================================================
ax_b = fig.add_subplot(gs[1, 0])
ax_b.set_facecolor('#f2f6fb')
provinces.plot(ax=ax_b, color='#e6eaef', edgecolor='#b9c0c8', linewidth=0.25, alpha=0.45)
guangxi.plot(ax=ax_b, color='#f8f4f0', edgecolor='#c0b6ad', linewidth=0.5)
nanning_city = cities[cities['市名'] == '南宁市']
nanning_city.plot(ax=ax_b, color='#f6b2a8', edgecolor='#c24a45', linewidth=0.9)
ax_b.set_xlim(104, 112)
ax_b.set_ylim(20.5, 26.5)
ax_b.set_xticks([104, 106, 108, 110, 112])
ax_b.set_xticklabels(['104°E', '106°E', '108°E', '110°E', '112°E'], fontsize=6)
ax_b.set_yticks([21, 23, 25])
ax_b.set_yticklabels(['21°N', '23°N', '25°N'], fontsize=6)
ax_b.text(104.5, 21.2, 'Nanning', fontsize=8, fontweight='bold', color='#d62728')

ax_b.grid(True, alpha=0.12, linestyle=':', linewidth=0.35)
ax_b.set_xlabel('Longitude (°E)', fontsize=7, fontweight='bold')
ax_b.set_ylabel('Latitude (°N)', fontsize=7, fontweight='bold')
ax_b.set_title('Guangxi', fontsize=9, fontweight='bold', pad=4)
ax_b.text(0.02, 1.05, '(b)', transform=ax_b.transAxes, fontsize=10, fontweight='bold')

# ===========================================================
# RIGHT PANEL: Detailed Nanning core area map (c)
# ===========================================================
ax_c = fig.add_subplot(gs[:, 1])
ax_c.set_facecolor('#f3f7fb')

# Get Nanning counties/districts for context
nanning_counties = counties[counties['市名'] == '南宁市']
print(f'Nanning districts/counties: {len(nanning_counties)}')

# English names mapping
name_en = {
    '青秀区': 'Qingxiu',
    '兴宁区': 'Xingning',
    '江南区': 'Jiangnan',
    '西乡塘区': 'Xixiangtang',
    '邕宁区': 'Yongning',
    '良庆区': 'Liangqing',
    '武鸣区': 'Wuming',
    '隆安县': "Long'an",
    '马山县': 'Mashan',
    '上林县': 'Shanglin',
    '宾阳县': 'Binyang',
    '横州市': 'Hengzhou',
    '横县': 'Hengxian'
}

# Separate urban districts and surrounding counties
urban_names = ['青秀区', '兴宁区', '江南区', '西乡塘区', '邕宁区', '良庆区']
urban_districts = nanning_counties[nanning_counties['县名'].isin(urban_names)]
surrounding_counties = nanning_counties[~nanning_counties['县名'].isin(urban_names)]

# Plot all counties first with light background
nanning_counties.plot(ax=ax_c, color='#eef4f8', edgecolor='#c3cfda', linewidth=0.35, alpha=0.45)

# Plot surrounding counties (cool blue)
surrounding_counties.plot(ax=ax_c, color='#c7dff3', edgecolor='#94b6d8', linewidth=0.55, alpha=0.85)

# Plot urban districts (warm coral)
urban_districts.plot(ax=ax_c, color='#f7c9bf', edgecolor='#c5564f', linewidth=0.75, alpha=0.88)

# Plot study area boundary (red outline only)
nanning_boundary.plot(ax=ax_c, facecolor='none', edgecolor='#b33539', linewidth=2.2, zorder=15)

# Add district/county labels with better visibility
for idx, row in nanning_counties.iterrows():
    rep_point = row.geometry.representative_point()
    zh_name = row['县名']
    label = name_en.get(zh_name, zh_name)
    txt = ax_c.text(rep_point.x, rep_point.y, label, fontsize=6.8, ha='center', va='center',
                    fontweight='bold', color='#1b1b1b', zorder=8)
    txt.set_path_effects([
        patheffects.Stroke(linewidth=1.6, foreground='white', alpha=0.85),
        patheffects.Normal()
    ])

bounds = nanning_boundary.total_bounds
ax_c.set_xlim(bounds[0] - 0.08, bounds[2] + 0.08)
ax_c.set_ylim(bounds[1] - 0.08, bounds[3] + 0.08)

ax_c.set_xlabel('Longitude (°E)', fontsize=8, fontweight='bold')
ax_c.set_ylabel('Latitude (°N)', fontsize=8, fontweight='bold')
ax_c.grid(True, alpha=0.2, linestyle=':', linewidth=0.3)
ax_c.tick_params(labelsize=7)

# Legend - positioned at top right
legend_elements = [
    plt.Line2D([0], [0], color='#b33539', linewidth=2.2, label='Study area boundary'),
    Patch(facecolor='#f7c9bf', edgecolor='#c5564f', label='Urban districts'),
    Patch(facecolor='#c7dff3', edgecolor='#94b6d8', label='Counties'),
    Patch(facecolor='#eef4f8', edgecolor='#c3cfda', label='Surrounding areas'),
]
ax_c.legend(handles=legend_elements, loc='upper right', fontsize=6.5, framealpha=0.92,
            edgecolor='#bdbdbd', fancybox=True, bbox_to_anchor=(0.97, 0.7), labelspacing=0.6, title='Map layers',
            title_fontsize=7.2)

# Panel label and title
ax_c.text(-0.06, 1.05, '(c)', transform=ax_c.transAxes, fontsize=10, fontweight='bold', va='top')
ax_c.set_title('Nanning Metropolitan Area', fontsize=10, fontweight='bold', pad=8)

print('Saving figure...')
out_fig = f'{BASE}/data/figures/study_area_map'
for ext in ('png', 'tif'):
    plt.savefig(out_fig + f'.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Done! Saved: {out_fig}.png and .tif')
